"""Job orchestration: load, calibrate, align, stack, enhance, save."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .align import Alignment, estimate_alignment, identity_alignment
from .calibration import (
    CalibrationError,
    MasterMeta,
    apply_calibration,
    build_master_bias,
    build_master_dark,
    build_master_flat,
    column_defect_map,
    cosmetic_correct,
    dark_scale as dark_scale_for,
    hot_pixel_map,
    master_meta,
    read_meta,
)
from .config import APP_NAME, DevelopSettings, StackSettings
from .develop import (
    auto_stretch_params,
    fit_background,
    prepare_develop_linear,
    preset_settings,
    render_develop,
)
from .enhance import apply_enhancements
from .export import encode_image_files, save_image, video_available
from .imageops import (
    hot_pixel_clean,
    luma,
    preview_encode,
    preview_from_linear,
    resize,
    resize_to_max,
    to_float,
)
from .localnorm import fit_corrections
from .mask import SkyMask
from .output import format_extension, save_result
from .wcs import Wcs, homography as wcs_homography
from .quality import screen_detections, summarize as summarize_quality
from .rawio import ImageLoadError, decode_image
from .segmentation import auto_sky_alpha
from .stack import align_only_export, build_ground_plate, stack_images
from .stars import detect_stars, star_fwhm
from .trails import (
    estimate_gap_length, fill_gaps, remove_streaks, remove_streaks_auto,
)

ProgressFn = Callable[[float, str], None]
LogFn = Callable[[str], None]
CancelFn = Callable[[], bool]
PreviewFn = Callable[[np.ndarray], None]


class PipelineError(RuntimeError):
    pass


class CancelledError(RuntimeError):
    pass


@dataclass
class StackJob:
    star_paths: list[str]
    base_index: int = -1
    dark_paths: list[str] = field(default_factory=list)
    flat_paths: list[str] = field(default_factory=list)
    bias_paths: list[str] = field(default_factory=list)
    output_path: str = ""
    settings: StackSettings = field(default_factory=StackSettings)
    mask: SkyMask = field(default_factory=SkyMask)
    preview: bool = False
    preview_max_dim: int = 1500
    keep_image: bool = False
    streak_mask: np.ndarray | None = None
    # Time-lapse frames are finished through Develop so the sequence and the
    # still stack share one look.  Other jobs ignore this.
    develop: DevelopSettings | None = None


@dataclass
class StackResult:
    preview: np.ndarray
    image: np.ndarray | None = None
    valid: np.ndarray | None = None
    sky_alpha: np.ndarray | None = None
    stats: dict = field(default_factory=dict)
    output_paths: list[str] = field(default_factory=list)
    # The stack before HDR / auto-brightness / star boost.  Develop starts
    # here: those enhancements are a display-ready finish, and stretching
    # their output again in Develop amplifies the sky noise.  ``image`` keeps
    # them so the stack workspace and a direct Stack & Save look finished.
    linear_image: np.ndarray | None = None
    # Plate solution of the output grid (the reference frame's, in the pixel
    # coordinates of ``image``); written into a FITS export so a stack can be
    # opened in an astrometry-aware tool.
    wcs: object | None = None


@dataclass
class LoadedSet:
    arrays: list
    tempdir: str | None = None
    memmap: bool = False
    still_input: bool = False
    mixed_input: bool = False
    source_kind: str = "raw"
    paths: list[str] = field(default_factory=list)
    failed_paths: list[str] = field(default_factory=list)
    wcs: list = field(default_factory=list)
    noise: list[float] = field(default_factory=list)

    def cleanup(self):
        if self.memmap:
            for a in self.arrays:
                mm = getattr(a, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
        self.arrays.clear()
        if self.tempdir:
            shutil.rmtree(self.tempdir, ignore_errors=True)
            self.tempdir = None


def _decode_workers(preview: bool) -> int:
    """Threads used for decoding.

    A preview still decodes every frame at full sensor size and only then
    resizes it, so one in-flight frame costs roughly 0.9 GB in either path.
    Six preview workers pushed a 65-frame review to 5.2 GB before the stack
    itself had started; four keeps it near 4.4 GB and still overlaps file I/O
    with the decode.
    """
    cpus = os.cpu_count() or 4
    return max(2, min(4, cpus))


def _check(cancel: CancelFn | None):
    if cancel is not None and cancel():
        raise CancelledError("Cancelled.")


def _physical_memory() -> int:
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        return 8 * 1024 ** 3


def _sky_sample(arr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Luma samples from the sky, subsampled to a few hundred pixels a side."""
    step = max(1, max(arr.shape[:2]) // 600)
    small = to_float(arr[::step, ::step])
    a = alpha[::step, ::step] > 0.5
    vals = luma(small)
    sample = vals[a] if np.any(a) else vals.ravel()
    return sample


def _median_sky(arr: np.ndarray, alpha: np.ndarray) -> float:
    sample = _sky_sample(arr, alpha)
    if sample.size == 0:
        return 0.0
    return float(np.median(sample))


def _sky_median_sigma(arr: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
    """Sky median plus a robust per-frame noise estimate from row differences.

    The sigma comes from *row differences*, not from the spread of the sky
    itself: on a still or a frame with a gradient, that spread is dominated by
    the scene and barely moves when the sensor noise doubles.  Neighbouring
    pixels share the gradient and the stars are a small minority, so the
    median absolute difference overestimates the noise by almost nothing.
    """
    sample = _sky_sample(arr, alpha)
    if sample.size == 0:
        return 0.0, 0.0
    med = float(np.median(sample))

    step = max(1, max(arr.shape[:2]) // 600)
    rows = to_float(arr[::step])
    lum = luma(rows)
    del rows
    d = np.abs(np.diff(lum, axis=1))
    del lum
    a = alpha[::step] > 0.5
    keep = a[:, 1:] & a[:, :-1]
    vals = d[keep] if np.any(keep) else d.ravel()
    if vals.size < 64:
        return med, 0.0
    # For Gaussian noise the difference has sigma*sqrt(2); the 1.4826 turns
    # the median absolute value into a standard deviation.
    sigma = 1.4826 * float(np.median(vals)) / np.sqrt(2.0)
    return med, sigma


def _frame_weights(noise: list[float], idx: list[int],
                   fwhm: list[float | None] | None = None) -> list[float] | None:
    """Inverse-variance weights, optionally sharpened by star size.

    ``1/σ²`` is the minimum-variance mean for independent frames.  The raw
    weights are clamped to a 16:1 range, so a frame four times noisier than
    the cleanest still contributes, but cannot dominate the sum.  Values are
    then divided by the median frame's weight, which makes 1.0 the typical
    frame and leaves the log read as a multiplier.

    ``fwhm`` (one entry per frame, ``None`` where unmeasurable) adds a
    ``(median_fwhm / fwhm)²`` factor: a soft or slightly trailed frame is
    still integrated, but it no longer spreads its own PSF over the sharp
    frames.  The shape factor is clamped to 4:1 before it is combined, so one
    odd measurement cannot take over.
    """
    if not noise or len(idx) < 2:
        return None
    sig = np.array(
        [noise[i] if 0 <= i < len(noise) else 0.0 for i in idx], np.float64
    )
    finite = np.isfinite(sig) & (sig > 1e-9)
    if int(finite.sum()) < 2:
        return None
    fill = float(np.median(sig[finite]))
    sig = np.where(finite, sig, fill)
    w = 1.0 / (sig * sig)

    if fwhm:
        shape = np.array(
            [fwhm[i] if 0 <= i < len(fwhm) and fwhm[i] else np.nan
             for i in idx], np.float64
        )
        good = np.isfinite(shape) & (shape > 0.0)
        if int(good.sum()) >= 2:
            shape = np.where(good, shape, float(np.median(shape[good])))
            ratio = float(np.median(shape)) / shape
            w = w * np.clip(ratio * ratio, 0.25, 4.0)

    top = float(w.max())
    if not np.isfinite(top) or top <= 0.0:
        return None
    np.clip(w, top / 16.0, top, out=w)
    w /= float(np.median(w))
    if float(w.max() - w.min()) < 0.01:
        return None
    return [float(v) for v in w]


def _match_master(master: np.ndarray | None, shape: tuple[int, int],
                  preview: bool) -> np.ndarray | None:
    if master is None:
        return None
    if master.shape[:2] == shape:
        return master
    if preview:
        return resize(master, shape[1], shape[0])
    raise PipelineError(
        "Calibration frames do not match the star images' resolution. "
        "Use dark/flat frames from the same camera and resolution."
    )


def _scale_array(arr: np.ndarray, gain: float):
    if abs(gain - 1.0) < 1e-4:
        return
    step = 512
    for y0 in range(0, arr.shape[0], step):
        block = arr[y0:y0 + step].astype(np.float32)
        block *= gain
        arr[y0:y0 + step] = np.clip(block + 0.5, 0, 65535).astype(np.uint16)


def _decode_frames(paths: list[str], workers: int, cancel: CancelFn, **kwargs):
    """Yield ``(path, array, info_or_error)`` in order, decoding ahead.

    A frame that cannot be decoded is yielded as ``(path, None, exception)``
    instead of killing the generator, so one corrupt file no longer aborts the
    whole stack.
    """
    from concurrent.futures import ThreadPoolExecutor

    def _one(path: str):
        try:
            arr, info = decode_image(path, **kwargs)
            return path, arr, info
        except Exception as exc:  # reported and skipped by the caller
            return path, None, exc

    workers = max(1, min(int(workers), len(paths) or 1))
    if workers == 1:
        for path in paths:
            _check(cancel)
            yield _one(path)
        return

    it = iter(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: list = []
        for _ in range(workers):
            path = next(it, None)
            if path is None:
                break
            pending.append(pool.submit(_one, path))
        while pending:
            future = pending.pop(0)
            yield future.result()
            path = next(it, None)
            if path is not None:
                pending.append(pool.submit(_one, path))


def _load_arrays(
    job: StackJob,
    settings: StackSettings,
    progress: ProgressFn,
    log: LogFn,
    cancel: CancelFn,
    timings: dict | None = None,
):
    preview = job.preview
    max_dim = job.preview_max_dim if preview else None
    half = True if preview else False

    dark = flat = bias = None
    dark_meta = MasterMeta()
    if job.bias_paths:
        progress(0.005, "Building master bias…")
        bias = build_master_bias(job.bias_paths, cancel=cancel,
                                 max_dim=max_dim, half_size=half)
        log(f"Master bias built from {len(job.bias_paths)} frames.")
    if job.dark_paths:
        progress(0.01, "Building master dark…")
        dark = build_master_dark(job.dark_paths, progress=lambda f, m: progress(0.01 + 0.045 * f, m),
                                 cancel=cancel, max_dim=max_dim, half_size=half)
        dark_meta = master_meta(job.dark_paths)
        log(f"Master dark built from {len(job.dark_paths)} frames "
            f"({dark_meta.describe()}).")
        if not job.bias_paths:
            log(
                "No bias frames: the dark is subtracted unscaled, because a "
                "scale factor would also multiply the dark's bias pedestal."
            )
    if job.flat_paths:
        progress(0.06, "Building master flat…")
        flat = build_master_flat(
            job.flat_paths, homogenize=settings.homogenize_flats,
            progress=lambda f, m: progress(0.06 + 0.045 * f, m),
            cancel=cancel, max_dim=max_dim, half_size=half,
            subtract=bias)
        log(f"Master flat built from {len(job.flat_paths)} frames.")

    n = len(job.star_paths)
    first = True
    h = w = 0
    memmap = False
    tempdir = None
    arrays: list[np.ndarray] = []
    medians: list[float] = []
    noises: list[float] = []
    loaded_paths: list[str] = []
    failed_paths: list[str] = []
    frame_wcs: list = []
    alpha = None
    scale_cache: dict[tuple[float | None, float | None], float] = {}
    defects = None
    lines = None

    total_bytes_est = 0
    saw_raw = False
    saw_still = False
    saw_linear = False
    weight_frames = bool(getattr(settings, "frame_weight", False))
    decode_started = time.perf_counter()
    try:
        frames = _decode_frames(
            job.star_paths,
            _decode_workers(preview),
            cancel,
            half_size=half,
            max_dim=max_dim,
        )
        for index, path in enumerate(job.star_paths):
            _check(cancel)
            try:
                _path, arr, info = next(frames)
            except StopIteration:
                break
            if arr is None:
                failed_paths.append(path)
                log(
                    f"Skipped {os.path.basename(path)}: "
                    f"{info or 'could not be decoded'}"
                )
                continue
            if info.get("is_raw"):
                saw_raw = True
            elif info.get("linear", False):
                # Linear TIFF and FITS masters need the RAW-style tone map;
                # only already-developed stills must skip it.
                saw_linear = True
            else:
                saw_still = True

            if first:
                h, w = arr.shape[:2]
                alpha = job.mask.alpha(h, w)
                total_bytes_est = h * w * 3 * 2 * n
                working_bytes = _stack_working_bytes(w, h, settings)
                memmap = (not preview) and _stack_needs_memmap(
                    n, w, h, settings, _physical_memory())
                if memmap:
                    tempdir = tempfile.mkdtemp(prefix="mws_cache_")
                    log(
                        f"Images are large ({total_bytes_est / 1e9:.1f} GB "
                        f"plus about {working_bytes / 1e9:.1f} GB of working "
                        "planes); using a temporary disk cache to keep memory "
                        "low."
                    )
                first = False
            elif arr.shape[:2] != (h, w):
                if preview:
                    arr = resize(arr, w, h)
                else:
                    raise PipelineError(
                        "Star images have different resolutions. All frames must come "
                        f"from the same camera.\n\n{os.path.basename(path)} is "
                        f"{arr.shape[1]}x{arr.shape[0]}, expected {w}x{h}."
                    )

            # A plate solution is only useful if it describes the array the
            # star detector sees.  The decoder (and, in a preview, the
            # different-size resize above) may already have shrunk the frame,
            # so scale the header solution by the final array / header pixel
            # ratio.  ``arr`` is final at this point.
            solution = None
            header = info.get("fits_header") if isinstance(info, dict) else None
            if header and getattr(settings, "wcs_align", True):
                solution = Wcs.from_header(header)
                if solution is not None:
                    try:
                        hdr_w = float(header.get("NAXIS1") or 0)
                        hdr_h = float(header.get("NAXIS2") or 0)
                    except (TypeError, ValueError):
                        hdr_w = hdr_h = 0.0
                    if hdr_w > 0 and hdr_h > 0:
                        fx = arr.shape[1] / hdr_w
                        fy = arr.shape[0] / hdr_h
                        if abs(fx - 1.0) > 1e-6 or abs(fy - 1.0) > 1e-6:
                            solution = solution.scaled(fx, fy)
            frame_wcs.append(solution)

            dark_m = _match_master(dark, (h, w), preview)
            flat_m = _match_master(flat, (h, w), preview)
            bias_m = _match_master(bias, (h, w), preview)
            if dark_m is not None or flat_m is not None or bias_m is not None:
                scale = 1.0
                if dark_m is not None and bias_m is not None:
                    # A dark can only be scaled once its bias pedestal has been
                    # removed; with no bias master the safe scale is 1.0.
                    # Cache per (exposure, temperature) so a mixed-exposure
                    # sequence gets the right scale for every frame.
                    light_meta = read_meta(path)
                    key = (light_meta.exposure, light_meta.temperature)
                    if key in scale_cache:
                        scale = scale_cache[key]
                    else:
                        scale = dark_scale_for(light_meta, dark_meta)
                        scale_cache[key] = scale
                        if abs(scale - 1.0) > 1e-3:
                            log(
                                f"Scaling the dark by {scale:.3f} "
                                f"({light_meta.describe()} light vs "
                                f"{dark_meta.describe()} dark)."
                            )
                arr = apply_calibration(
                    arr, dark_m, flat_m,
                    dark_scale=scale if dark_m is not None else 1.0,
                    bias=bias_m)
                if dark_m is not None and defects is None:
                    defects = hot_pixel_map(dark_m)
                    if defects.size and defects.any():
                        log(f"Found {int(np.count_nonzero(defects))} hot pixels "
                            "in the master dark; repairing them.")
                    lines = column_defect_map(dark_m)
                    n_cols = int(np.count_nonzero(lines.all(axis=0)))
                    n_rows = int(np.count_nonzero(lines.all(axis=1)))
                    if n_cols or n_rows:
                        log(f"Repairing {n_cols} hot column(s) and "
                            f"{n_rows} hot row(s) from the master dark.")
                if (defects is not None and defects.size) or (
                        lines is not None and lines.any()):
                    arr = cosmetic_correct(arr, defects, lines=lines)
            if settings.reduce_dynamic_noise:
                arr = hot_pixel_clean(arr)

            if weight_frames:
                med, sig = _sky_median_sigma(arr, alpha)
                medians.append(med)
                noises.append(sig)
            else:
                medians.append(_median_sky(arr, alpha))
                noises.append(0.0)
            loaded_paths.append(path)
            if memmap:
                mm = np.memmap(
                    os.path.join(tempdir, f"frame_{len(arrays):04d}.dat"),
                    dtype=np.uint16, mode="w+", shape=(h, w, 3),
                )
                mm[:] = arr
                mm.flush()
                arrays.append(mm)
            else:
                arrays.append(arr)
            progress(0.10 + 0.22 * (index + 1) / n,
                     f"Loading frame {index + 1}/{n} · {os.path.basename(path)}")

        if not arrays:
            detail = ""
            if failed_paths:
                detail = (
                    f"\n\n{len(failed_paths)} file(s) could not be read: "
                    + ", ".join(os.path.basename(p) for p in failed_paths[:5])
                )
            raise PipelineError("No star images were loaded." + detail)

        if settings.unify_exposure and len(arrays) > 1:
            base_idx = _base_index_for(job, loaded_paths)
            base_idx = min(base_idx, len(medians) - 1)
            base_med = medians[base_idx] if medians[base_idx] > 1e-7 else 1.0
            adjusted = 0
            for i, arr in enumerate(arrays):
                if i == base_idx or medians[i] <= 1e-7:
                    continue
                gain = float(np.clip(base_med / medians[i], 0.3, 4.0))
                if abs(gain - 1.0) > 0.02:
                    _scale_array(arr, gain)
                    # The frame's noise was measured before this gain, and
                    # scaling multiplies the noise by the same factor.
                    if i < len(noises):
                        noises[i] *= gain
                    adjusted += 1
            if adjusted:
                log(f"Unified exposure on {adjusted} frames (background matched to base).")

        if timings is not None:
            timings["decode"] = time.perf_counter() - decode_started

        still_input = bool(saw_still and not saw_raw and not saw_linear)
        if still_input:
            source_kind = "still"
        elif saw_raw and not saw_linear and not saw_still:
            source_kind = "raw"
        elif saw_linear and not saw_raw and not saw_still:
            source_kind = "linear"
        else:
            source_kind = "mixed"
        return LoadedSet(
            arrays=arrays, tempdir=tempdir, memmap=memmap,
            still_input=still_input,
            mixed_input=bool(sum((saw_raw, saw_still, saw_linear)) > 1),
            source_kind=source_kind,
            paths=loaded_paths,
            failed_paths=failed_paths,
            wcs=frame_wcs,
            noise=noises,
        ), alpha
    except BaseException:
        # Never strand the multi-gigabyte frame cache: a cancelled or
        # failed load must remove it here, not only in run_job.
        if tempdir:
            shutil.rmtree(tempdir, ignore_errors=True)
        raise


def _base_index_for(job: "StackJob", paths: list[str]) -> int:
    """Map ``job.base_index`` onto a loaded-frame index.

    ``base_index`` counts the files the user added, but failed frames are
    dropped before aligning.  Resolving the original path keeps the chosen
    reference frame even when an earlier file could not be read.
    """
    requested = int(getattr(job, "base_index", -1))
    star_paths = list(job.star_paths)
    if 0 <= requested < len(star_paths):
        wanted = star_paths[requested]
        if wanted in paths:
            return paths.index(wanted)
    return len(paths) // 2


def _detection_alpha(alpha: np.ndarray | None) -> np.ndarray | None:
    """Erode the sky mask so foreground edges are not mistaken for stars."""
    if alpha is None or np.all(alpha > 0.999):
        return alpha
    try:
        import cv2
        kernel = np.ones((7, 7), np.uint8)
        eroded = cv2.erode(alpha.astype(np.float32), kernel, iterations=1)
        return np.clip(eroded, 0.0, 1.0)
    except Exception:
        return alpha


def _align_mode(settings: StackSettings) -> str:
    """Map the user-facing alignment model onto ``estimate_alignment`` modes."""
    model = getattr(settings, "align_model", "") or ""
    if model in ("", "similarity"):
        return "off"
    return model


def _detect_all(
    arrays: list[np.ndarray],
    alpha: np.ndarray | None,
    max_stars: int,
    max_dim: int,
    progress: ProgressFn,
    cancel: CancelFn,
) -> list[np.ndarray]:
    """Detect stars in every frame, a few frames at a time.

    Detection is mostly array work on small (2 MP) images, so threads overlap
    the cached-frame reads with the peak search and centroid fit.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n = len(arrays)
    detections: list[np.ndarray] = [np.zeros((0, 4), np.float32) for _ in range(n)]
    fwhm: list[float | None] = [None] * n
    workers = max(1, min(6, os.cpu_count() or 4, n))
    if workers == 1:
        for i in range(n):
            _check(cancel)
            try:
                detections[i] = detect_stars(
                    arrays[i], alpha, max_stars=max_stars, max_dim=max_dim,
                    with_shape=True,
                )
            except Exception:
                detections[i] = np.zeros((0, 4), np.float32)
            fwhm[i] = star_fwhm(detections[i])
            progress(0.36 + 0.10 * (i + 1) / n, f"Finding stars {i + 1}/{n}")
        return detections, fwhm

    pool = ThreadPoolExecutor(max_workers=workers)
    futures = {
        pool.submit(
            detect_stars, arrays[i], alpha,
            max_stars=max_stars, max_dim=max_dim, with_shape=True,
        ): i
        for i in range(n)
    }
    abandoned = False
    try:
        done = 0
        for future in as_completed(futures):
            i = futures[future]
            try:
                detections[i] = future.result()
            except Exception:
                # One unreadable or degenerate frame must not discard the
                # whole sequence; it stays empty and is skipped as unaligned.
                detections[i] = np.zeros((0, 4), np.float32)
            fwhm[i] = star_fwhm(detections[i])
            done += 1
            if cancel is not None and cancel():
                # Queued work is dropped; the few frames already in flight
                # finish on their own threads.  Do not block the caller (and
                # therefore the Cancel button) joining them.
                for f in futures:
                    f.cancel()
                abandoned = True
                pool.shutdown(wait=False, cancel_futures=True)
                raise CancelledError("Cancelled.")
            progress(0.36 + 0.10 * done / n, f"Finding stars {done}/{n}")
    finally:
        if not abandoned:
            pool.shutdown(wait=True)
    return detections, fwhm


def _align_one(payload):
    """Align one frame.  Module-level so a process pool can pickle it."""
    base_stars, stars, shape, src_shape, mode, seed = payload
    try:
        return estimate_alignment(
            base_stars, stars, shape, src_shape, mode=mode, seed_H=seed
        )
    except Exception as exc:  # keep going, report the frame
        return Alignment(success=False, note=str(exc))


def _align_parallel(
    pending: list[int],
    detections: list[np.ndarray],
    base_stars: np.ndarray,
    shape: tuple[int, int],
    arrays: list[np.ndarray],
    mode: str,
    cancel: CancelFn,
    progress: ProgressFn,
    n: int,
    done: int,
    seeds: dict[int, np.ndarray] | None = None,
) -> dict[int, Alignment]:
    """Align frames in worker processes; return ``{}`` if that is not possible.

    ``estimate_alignment`` is small-array numpy work dominated by Python
    overhead, so threads scale badly (measured 1.21x on 4 threads); the payload
    is only the star lists, which makes a process pool cheap.  Any failure to
    start or pickle falls back to the serial loop in the caller.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    workers = max(1, min(4, os.cpu_count() or 1, len(pending)))
    out: dict[int, Alignment] = {}
    if workers < 2:
        return out
    seeds = seeds or {}
    payloads = {
        i: (base_stars, detections[i], shape, arrays[i].shape[:2], mode,
            seeds.get(i))
        for i in pending
    }
    try:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as pool:
            futures = {pool.submit(_align_one, payloads[i]): i for i in pending}
            for future in as_completed(futures):
                i = futures[future]
                out[i] = future.result()
                done += 1
                if cancel is not None and cancel():
                    for f in futures:
                        f.cancel()
                    raise CancelledError("Cancelled.")
                progress(
                    0.46 + 0.10 * done / max(1, n),
                    f"Aligning frame {done}/{n}",
                )
    except CancelledError:
        raise
    except Exception as exc:  # pragma: no cover - platform dependent
        progress(
            0.46,
            f"Aligning the remaining frames serially ({exc.__class__.__name__})",
        )
        return out
    return out


def _align_arrays(
    arrays: list[np.ndarray],
    alpha: np.ndarray,
    base: int,
    settings: StackSettings,
    preview: bool,
    progress: ProgressFn,
    log: LogFn,
    cancel: CancelFn,
    timings: dict | None = None,
    wcs_list: list | None = None,
):
    n = len(arrays)
    max_dim = 1200 if preview else int(getattr(settings, "max_detect_dim", 2000))
    max_stars = 400 if preview else 600
    transforms: list[Alignment | None] = [None] * n

    if settings.mode == "trails" and not settings.trail_align:
        transforms = [identity_alignment() for _ in range(n)]
        return transforms, list(range(n)), [], [], [], base, [None] * n

    h, w = arrays[0].shape[:2]
    spots_alpha = _detection_alpha(alpha)

    progress(0.36, "Finding stars…")
    detect_started = time.perf_counter()
    detections, fwhm = _detect_all(
        arrays, spots_alpha, max_stars, max_dim, progress, cancel
    )
    if timings is not None:
        timings["detect"] = time.perf_counter() - detect_started
    align_started = time.perf_counter()

    # Always score the frames: screening can be off while the report still
    # wants to say which frames were thin or dim.
    screened, quality = screen_detections(detections, base)
    usable = screened if getattr(settings, "quality_screen", True) else list(range(n))
    if getattr(settings, "quality_screen", True):
        info = summarize_quality(quality)
        if info["skipped"]:
            log(
                f"Skipped {info['skipped']} of {n} frames: "
                + "; ".join(info["skipped_reasons"][:3])
            )
        if info["warned"]:
            log(f"Kept {info['warned']} marginal frames (thin cloud or haze).")

    # The reference must itself be a usable frame.  If screening rejected the
    # middle frame, fall back to the frame with the most detections.
    if base not in usable or len(detections[base]) < 6:
        if not usable:
            raise PipelineError(
                "No frames passed the quality check.\n\n"
                "Every frame had too few stars or its stars were too dim. Turn "
                "off frame screening in Align + sky, or check that these are "
                "night-sky frames."
            )
        counts = {i: len(detections[i]) for i in usable}
        new_base = max(usable, key=lambda i: counts[i])
        if new_base != base:
            log(
                f"Frame {base + 1} was not the best reference; "
                f"using frame {new_base + 1} instead."
            )
        base = new_base

    base_stars = detections[base]
    log(f"Detected {len(base_stars)} stars in the base image.")
    if len(base_stars) < 6:
        raise PipelineError(
            "Not enough stars were detected in the base image.\n\n"
            "Tips:\n"
            "• Use longer exposures / higher ISO so stars are clearly visible.\n"
            "• If the frame has lots of landscape, set a Sky region mask so the "
            "foreground is ignored.\n"
            "• Make sure the base image is a star frame, not a dark/flat."
        )

    mode = _align_mode(settings)
    ok: list[int] = [base]
    failed: list[int] = [i for i in range(n) if i not in usable]
    transforms[base] = identity_alignment()
    done = len(failed)

    # ---- plate-solution seeds ------------------------------------------------
    seeds: dict[int, np.ndarray] = {}
    if wcs_list and base < len(wcs_list) and wcs_list[base] is not None:
        for i in usable:
            if i == base or i >= len(wcs_list) or wcs_list[i] is None:
                continue
            H = wcs_homography(wcs_list[base], wcs_list[i], (h, w))
            if H is not None:
                seeds[i] = H
        if seeds:
            log(
                f"Using the FITS plate solution to seed {len(seeds)} of "
                f"{len(usable) - 1} frame alignments."
            )

    pending = [i for i in usable if i != base]
    aligned: dict[int, Alignment] = {}
    if len(pending) > 2:
        aligned = _align_parallel(
            pending, detections, base_stars, (h, w), arrays, mode,
            cancel, progress, n, done, seeds=seeds,
        )
        done += len(aligned)

    rms_limit = float("inf") if preview else 6.0
    for i in pending:
        _check(cancel)
        al = aligned.get(i)
        if al is None:
            al = _align_one(
                (base_stars, detections[i], (h, w), arrays[i].shape[:2], mode,
                 seeds.get(i))
            )
            done += 1
            progress(0.46 + 0.10 * done / max(1, n),
                     f"Aligning frame {done}/{n}")
        if al.success and al.inliers >= 6 and al.rms <= rms_limit:
            transforms[i] = al
            ok.append(i)
            log(f"Frame {i + 1}: {al.summary()}")
        else:
            transforms[i] = al      # keep the reason for the frame report
            failed.append(i)
            reason = al.note or "too few matched stars"
            if al.success and al.rms > rms_limit:
                reason = f"alignment residual {al.rms:.1f} px is too high"
            log(f"Frame {i + 1}: could not align ({reason}) — skipped.")

    # ---- recover failures from a neighbouring frame -------------------------
    # A long fixed-tripod sequence moves only a fraction of a degree between
    # neighbours, so the previous good transform is an excellent seed even
    # when a single frame's own star pattern is too sparse for triangle voting.
    if failed and ok:
        recovered: list[int] = []
        for i in sorted(failed):
            if i not in usable:
                continue
            j = min(ok, key=lambda k: (abs(k - i), k))
            seed = transforms[j].H if transforms[j] is not None else None
            if seed is None:
                continue
            al = _align_one(
                (base_stars, detections[i], (h, w), arrays[i].shape[:2], mode,
                 seed)
            )
            if al.success and al.inliers >= 6 and al.rms <= rms_limit:
                transforms[i] = al
                ok.append(i)
                recovered.append(i)
                log(f"Frame {i + 1}: recovered using frame {j + 1} "
                    f"({al.summary()})")
        if recovered:
            failed = [i for i in failed if i not in recovered]
            log(f"Recovered {len(recovered)} frame(s) from neighbouring frames.")

    ok = sorted(set(ok))
    if not ok:
        raise PipelineError(
            "No frames could be aligned.\n\n"
            "Try a larger Sky region, or switch Distortion to Complex if the "
            "lens is very wide."
        )
    if failed:
        log(
            f"{len(failed)} of {n} frames were skipped (quality or alignment). "
            "A larger sky mask usually helps."
        )
    if timings is not None:
        timings["align"] = time.perf_counter() - align_started
    return transforms, ok, failed, base_stars, quality, base, fwhm


def _map_progress(progress: ProgressFn, base: float, span: float) -> ProgressFn:
    def fn(frac: float, msg: str):
        progress(base + span * max(0.0, min(1.0, frac)), msg)
    return fn


def _frame_report(
    quality: list,
    transforms: list,
    ok_idx: list[int],
    failed_idx: list[int],
    names: list[str],
    noises: list[float] | None = None,
    weights: list[float] | None = None,
) -> list[dict]:
    """One row per loaded frame for the UI's frame report."""
    used = set(ok_idx)
    failed = set(failed_idx)
    scores = {q.index: q for q in quality} if quality else {}
    # ``weights`` is aligned with ``ok_idx``; map it back onto frame indices.
    by_frame = {
        int(idx): float(w)
        for idx, w in zip(ok_idx, weights or [])
    }
    rows: list[dict] = []
    for i, name in enumerate(names):
        score = scores.get(i)
        al = transforms[i] if i < len(transforms) else None
        if i in used:
            status = "used"
        elif i in failed:
            status = "skipped"
        else:
            status = "not used"
        reason = ""
        if status != "used":
            if score is not None and score.reason:
                reason = score.reason
            if al is not None:
                if not al.success:
                    reason = reason or al.note
                elif al.rms:
                    reason = reason or f"residual {al.rms:.1f} px"
        rows.append({
            "index": i,
            "name": name,
            "stars": int(score.stars) if score is not None else 0,
            "brightness": round(float(score.ratio), 3) if score is not None else 0.0,
            "noise": round(float(noises[i]), 8) if noises and i < len(noises) else 0.0,
            "weight": round(by_frame.get(i, 0.0), 4),
            "status": status,
            "rms": round(float(al.rms), 2) if al is not None else 0.0,
            "model": al.kind if al is not None and al.success else "",
            "reason": reason,
        })
    return rows


def _preview(image: np.ndarray, still_input: bool) -> np.ndarray:
    """Render the display preview that matches what export will write.

    Already-developed stills were stored linear (the sRGB curve was removed on
    decode), so the whole display transform is the sRGB encode.  A measured
    stretch here would make the preview brighter than the saved file.
    """
    if still_input:
        return preview_encode(image, max_dim=1400)
    return preview_from_linear(image, max_dim=1400, stretch=True)


def _display_preview(image: np.ndarray, max_dim: int = 1400) -> np.ndarray:
    """Resize an already display-referred image for the canvas."""
    small, _ = resize_to_max(image, max_dim, area=True)
    if small.ndim == 2:
        small = np.repeat(small[..., None], 3, axis=2)
    return np.clip(small * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _sky_level(img: np.ndarray, alpha: np.ndarray | None) -> float | None:
    """Robust median luminance of the sky, for time-lapse deflicker."""
    if alpha is None:
        return None
    mask = np.asarray(alpha) > 0.5
    if not np.any(mask):
        return None
    values = luma(img)[mask]
    if values.size == 0:
        return None
    step = max(1, values.size // 250_000)
    values = values[::step]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(np.median(values))


def _match_sky_level(
    img: np.ndarray, alpha: np.ndarray | None, reference: float | None,
) -> np.ndarray:
    """Scale the sky so every step sits on the reference level.

    A fixed background model and a fixed stretch already make the mapping
    identical, but the stack's own residual level moves by a fraction of a
    percent from window to window.  This small, sky-only gain removes that
    without touching the foreground plate, which is what keeps a locked
    landscape from pulsing.
    """
    if reference is None or alpha is None or reference <= 1e-7:
        return img
    level = _sky_level(img, alpha)
    if level is None or level <= 1e-7:
        return img
    gain = float(np.clip(reference / level, 0.9, 1.1))
    if abs(gain - 1.0) < 1e-4:
        return img
    return (img * (1.0 + (gain - 1.0) * alpha[..., None])).astype(np.float32)


def _derive_timelapse_path(path: str, index: int, settings: StackSettings) -> str:
    root, _ = os.path.splitext(path)
    ext = format_extension(settings.output_format)
    return f"{root}_{index:04d}{ext}"


def _timelapse_manifest_path(path: str) -> str:
    root, _ = os.path.splitext(path)
    return root + "_timelapse.json"


_TIMELAPSE_VERSION = 3


def _source_signature(paths: list[str]) -> list[list]:
    """Identity of the input files, not only their names.

    Editing a frame in place keeps the path identical, so a path-only
    fingerprint resumed a time-lapse made from the old pixels.  Size and
    modification time catch that without hashing gigabytes of RAW data.
    """
    signature = []
    for path in paths:
        absolute = os.path.abspath(path)
        try:
            stat = os.stat(absolute)
            signature.append([absolute, int(stat.st_size),
                              int(stat.st_mtime_ns)])
        except OSError:
            signature.append([absolute, None, None])
    return signature


def _timelapse_fingerprint(
    job: StackJob, settings: StackSettings, develop: DevelopSettings,
    frames: int, groups: int,
) -> str:
    """A stable description of everything that changes a rendered frame."""
    stack = settings.to_dict()
    # Options that do not reach a rendered time-lapse frame:
    #   - the movie toggle/rate only affect the final encode;
    #   - the stack finish (auto brightness, HDR, light-pollution removal,
    #     star boost, merge pixels) is replaced by the Develop profile;
    #   - frame weighting needs a weights list that this path never passes;
    #   - colour space is always sRGB for the saved display frames.
    # Keeping them here forced a full re-render for byte-identical output.
    for key in (
        "timelapse_video", "timelapse_fps",
        "auto_brightness", "hdr", "light_pollution",
        "light_pollution_strength", "iaa",
        "enhance_stars", "enhance_strength", "merge_pixels",
        "frame_weight", "color_space",
    ):
        stack.pop(key, None)
    streak = getattr(job, "streak_mask", None)
    streak_sig = (
        hashlib.sha1(np.ascontiguousarray(streak).tobytes()).hexdigest()
        if isinstance(streak, np.ndarray) else ""
    )
    payload = {
        "version": _TIMELAPSE_VERSION,
        "lights": [os.path.abspath(p) for p in job.star_paths],
        "darks": [os.path.abspath(p) for p in job.dark_paths],
        "flats": [os.path.abspath(p) for p in job.flat_paths],
        "bias": [os.path.abspath(p) for p in job.bias_paths],
        "source": [
            _source_signature(job.star_paths),
            _source_signature(job.dark_paths),
            _source_signature(job.flat_paths),
            _source_signature(job.bias_paths),
        ],
        "base": int(job.base_index),
        "mask": job.mask.to_dict() if job.mask is not None else {},
        "streak": streak_sig,
        "stack": stack,
        "develop": develop.to_dict(),
        "frames": int(frames),
        "groups": int(groups),
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _load_timelapse_manifest(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def _write_timelapse_manifest(path: str, data: dict) -> None:
    """Write the manifest atomically.

    Uses the shared :func:`atomic_write` helper (``mkstemp`` + ``os.replace``)
    instead of a predictable ``.tmp`` name, so a crash mid-write cannot leave
    a half-written manifest and a second writer cannot race this one.
    """
    from .fileio import atomic_write

    text = json.dumps(data, indent=2, default=str)
    try:
        with atomic_write(path) as tmp:
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
    except OSError:
        # The rendered frames are still valid; a lost manifest only means the
        # next run starts over.  Do not abort an hour of work over it.
        pass


def _timelapse_inset(
    transforms: list[Alignment], ok_idx: list[int], frames: int,
    groups: int, width: int, height: int,
) -> int:
    """Pixels to trim so every moving-sky step covers the same rectangle.

    Each window is re-referenced onto its own centre frame.  The tiny rotation
    between window centres leaves a different sliver of black at the corners,
    which would flicker in a movie; trimming the worst-case corner shift once
    gives every step an identical, fully-covered frame.
    """
    if groups <= 0 or frames <= 0:
        return 0
    points = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0],
         [0.0, height - 1.0], [width - 1.0, height - 1.0]],
        np.float64,
    )
    worst = 0.0
    for g in range(groups):
        centre = g + frames // 2
        reference = transforms[ok_idx[centre]]
        for index in range(g, min(g + frames, len(ok_idx))):
            relative = transforms[ok_idx[index]].relative_to(reference)
            mapped = relative.map_points(points)
            if not np.all(np.isfinite(mapped)):
                continue
            worst = max(worst, float(np.max(np.abs(mapped - points))))
    if worst < 0.5:
        return 0
    return max(1, int(np.ceil(worst)) + 2)


def _timelapse_develop_settings(
    job: StackJob, settings: StackSettings,
) -> DevelopSettings:
    develop = job.develop
    if develop is None or develop.is_neutral():
        develop = preset_settings(
            "Milky Way" if settings.mode == "milky" else "Deep Sky")
    return develop


def _crop_timelapse(
    image: np.ndarray, inset: int,
) -> np.ndarray:
    if inset <= 0:
        return image
    h, w = image.shape[:2]
    inset = min(inset, max(0, min(h, w) // 4))
    if inset <= 0:
        return image
    return image[inset:h - inset, inset:w - inset]


def _save_result(out: np.ndarray, path: str, settings, still: bool,
                 wcs=None) -> str:
    """Write one result, turning filesystem errors into a readable message."""
    try:
        return save_result(out, path, settings, still=still, wcs=wcs)
    except PipelineError:
        raise
    except Exception as exc:
        raise PipelineError(
            f"Could not write {os.path.basename(path) or path}:\n{exc}"
        ) from exc


def _align_only_dir(path: str) -> str:
    if not path:
        raise PipelineError("Choose an output folder for Align only mode.")
    if os.path.isdir(path) or path.endswith(os.sep):
        return path
    root, _ = os.path.splitext(path)
    return root + "_aligned"


def _stack_working_bytes(width: int, height: int,
                         settings: StackSettings) -> int:
    """Approximate peak bytes of the integration's own working planes.

    Kept next to the loader decision as well as :func:`estimate_stack` so a
    large stack cannot be estimated as 8 GB and then loaded as 14 GB.  The
    figures mirror the allocations in :mod:`stack`: float32 RGB planes for
    group sums, band buffers and the output.
    """
    pixels = max(1, int(width)) * max(1, int(height))
    if settings.mode == "trails":
        return pixels * 3 * 4 * 3
    method = settings.method
    if method in ("select", "freeze"):
        groups = 5 if pixels * 3 * 4 * 9 > 3.5e9 else 7
        return pixels * 3 * 4 * (groups + 6)
    if method == "align_only":
        return pixels * 3 * 4 * 2
    return pixels * 3 * 4 * 4


def _stack_needs_memmap(frames: int, width: int, height: int,
                        settings: StackSettings, ram_bytes: int) -> bool:
    """Whether resident frames plus working planes exceed the RAM budget.

    The old test compared only the decoded frames with 40 % of RAM, so a
    60 MP select stack could pass while the integration's own group planes
    added several more gigabytes.  Both terms use the same estimator the UI
    warns with.
    """
    frame_bytes = max(1, int(frames)) * max(1, int(width)) \
        * max(1, int(height)) * 3 * 2
    total = frame_bytes + _stack_working_bytes(width, height, settings)
    return total > int(max(1, int(ram_bytes)) * 0.72)


def estimate_stack(frames: int, width: int, height: int,
                   settings: StackSettings) -> tuple[float, float]:
    """Rough peak memory (GB) and wall-clock time (seconds) for a stack.

    These are deliberately approximate: the point is to warn the user before a
    ten-minute, multi-gigabyte commitment, not to predict the last second.  The
    peak follows the working sets allocated by :mod:`stack` (a handful of
    float32 RGB frame-sized arrays) plus the decoded uint16 input frames.
    """
    n = max(1, int(frames))
    pixels = max(1, int(width)) * max(1, int(height))
    frame_bytes = pixels * 3 * 2 * n
    working = _stack_working_bytes(width, height, settings)

    if settings.mode == "trails":
        seconds = 12.0 + n * (0.8 + 0.6 * pixels / 26e6)
    else:
        method = settings.method
        slower = method in ("select", "freeze")
        seconds = 20.0 + n * (1.1 + 2.0 * pixels / 26e6)
        if slower:
            seconds *= 1.35

    return (frame_bytes + working) / 1e9, seconds


def run_job(
    job: StackJob,
    progress: ProgressFn | None = None,
    log: LogFn | None = None,
    cancel: CancelFn | None = None,
    on_preview: PreviewFn | None = None,
) -> StackResult:
    progress = progress or (lambda f, m: None)
    log = log or (lambda m: None)
    cancel = cancel or (lambda: False)
    settings = job.settings
    problems = settings.validate()
    if problems:
        raise PipelineError("These settings cannot be used:\n\n" + "\n".join(problems))

    if not job.star_paths:
        raise PipelineError("Add at least one star image.")

    n_total = len(job.star_paths)
    started = time.time()

    loaded: LoadedSet | None = None
    timings: dict[str, float] = {}
    try:
        progress(0.0, "Preparing…")
        loaded, alpha = _load_arrays(job, settings, progress, log, cancel,
                                     timings=timings)
        arrays = loaded.arrays
        h, w = arrays[0].shape[:2]
        # A skipped frame would shift the reference index; resolve the chosen
        # file by path instead of trusting its position in the loaded list.
        base = _base_index_for(job, loaded.paths or job.star_paths)

        # Already-developed stills (JPEG/PNG) carry their own tone curve; the
        # RAW-only tone mapping would double-process them and wash them out.
        # A mixed set is treated the same way, with a warning, because there is
        # no per-pixel record of which half was already developed.
        still_input = loaded.still_input
        if loaded.mixed_input:
            log(
                "Mixed linear (RAW/FITS) and already-developed frames: tone "
                "mapping is skipped so the stills are not processed twice."
            )
        tone_settings = settings
        if (still_input or loaded.mixed_input) and (
            settings.hdr or settings.auto_brightness
        ):
            tone_settings = dataclasses.replace(
                settings, hdr=False, auto_brightness=False)
            log("Tone mapping skipped for already-developed still frames.")

        def _emit_live(small_linear: np.ndarray):
            """Turn a small linear running mean into a display preview."""
            if on_preview is None or job.preview:
                return
            try:
                on_preview(_preview(small_linear, still_input))
            except Exception as exc:  # a preview must not stop the stack
                log(f"Live preview skipped: {exc}")

        # -------------------------------------------------------- segmentation
        segment_started = time.perf_counter()
        need_ground = (settings.method == "freeze"
                       and settings.mode in ("stars", "milky"))
        if settings.auto_segment and job.mask.is_all() and (
            settings.mode == "trails" or need_ground
        ):
            progress(0.32, "Separating sky and foreground…")
            alpha = auto_sky_alpha(
                arrays, job.mask,
                progress=_map_progress(progress, 0.32, 0.03),
                cancel=cancel,
            )
            if np.all(alpha > 0.999):
                log("No foreground found; treating the whole frame as sky.")
            else:
                log("Sky and foreground separated automatically.")

        timings["segment"] = time.perf_counter() - segment_started

        # ------------------------------------------ automatic transient trails
        if settings.auto_streaks:
            progress(0.34, "Finding satellite trails…")
            changed, _trail_masks = remove_streaks_auto(
                arrays, roi=alpha,
                progress=_map_progress(progress, 0.34, 0.01),
                cancel=cancel,
            )
            if changed:
                log(
                    "Removed satellite or aircraft trails from "
                    f"{changed} frame(s)."
                )
            else:
                log("No satellite or aircraft trails found.")

        # -------------------------------------------------- painted streak mask
        if job.streak_mask is not None:
            progress(0.35, "Removing painted streaks…")
            changed = remove_streaks(
                arrays, job.streak_mask, alpha,
                progress=_map_progress(progress, 0.35, 0.01),
                cancel=cancel,
            )
            if changed:
                log(f"Removed a painted streak from {changed} frame(s).")
            else:
                log("The painted streak region did not need correction.")

        progress(0.36, "Preparing alignment…")
        transforms, ok_idx, failed_idx, _base_stars, quality, base, fwhm = _align_arrays(
            arrays, alpha, base, settings, job.preview, progress, log, cancel,
            timings=timings, wcs_list=getattr(loaded, "wcs", None),
        )

        # ------------------------------------- local sky-background matching
        corrections = None
        if (getattr(settings, "local_norm", False)
                and settings.mode in ("stars", "milky")
                and settings.method != "align_only"
                and not settings.timelapse):
            progress(0.56, "Normalising sky backgrounds…")
            norm_started = time.perf_counter()
            corrections = fit_corrections(
                arrays, transforms, alpha, base, indices=ok_idx,
                progress=_map_progress(progress, 0.56, 0.02),
                cancel=cancel,
            )
            fitted = [corrections[i] for i in ok_idx
                      if corrections[i] is not None]
            if fitted:
                spans = [100.0 * c.span for c in fitted]
                log(
                    f"Normalised the sky background on {len(fitted)} of "
                    f"{len(ok_idx)} aligned frames "
                    f"(correction {min(spans):.1f}-{max(spans):.1f}% of "
                    "full scale)."
                )
            else:
                log(
                    "Could not measure a sky background for the aligned "
                    "frames; the stack was left uncorrected."
                )
                corrections = None
            timings["normalize"] = time.perf_counter() - norm_started

        names = [os.path.basename(p) for p in (loaded.paths or job.star_paths)]
        failed_names = [
            os.path.basename(p) for p in getattr(loaded, "failed_paths", [])
        ] + [names[i] for i in failed_idx if i < len(names)]

        stack_settings = settings
        if job.preview and settings.method == "align_only":
            stack_settings = dataclasses.replace(settings, method="select")

        # Inverse-variance weights for the integration mean.  Only the
        # alignment-checked frames take part; trails blend instead and the
        # time-lapse path integrates its own short subsets.
        frame_weights = None
        if (getattr(settings, "frame_weight", False)
                and settings.mode in ("stars", "milky")
                and settings.method in ("select", "freeze", "accumulate")):
            frame_weights = _frame_weights(
                getattr(loaded, "noise", []), ok_idx, fwhm)
            if frame_weights is not None:
                log(
                    "Weighted the integration by sky noise and star size "
                    f"({min(frame_weights):.2f}-{max(frame_weights):.2f}×)."
                )
            else:
                log("Sky noise and star size are uniform; frame weighting "
                    "changed nothing.")

        # ---------------------------------------------------------- align only
        if settings.method == "align_only" and not job.preview:
            out_dir = _align_only_dir(job.output_path)
            progress(0.56, "Warping and exporting aligned frames…")
            paths = align_only_export(
                [arrays[i] for i in ok_idx],
                [transforms[i] for i in ok_idx],
                out_dir,
                [names[i] for i in ok_idx],
                progress=_map_progress(progress, 0.56, 0.36),
                cancel=cancel,
            )
            log(f"Wrote {len(paths)} aligned linear TIFF frames to {out_dir}")
            prev = _preview(to_float(arrays[base]), still_input)
            stats = {
                "frames_total": n_total,
                "frames_used": len(ok_idx),
                "failed": failed_names,
                "base": names[base],
                "output_dir": out_dir,
                "elapsed": time.time() - started,
                "align_only": True,
                "preview": job.preview,
            }
            return StackResult(preview=prev, image=None, sky_alpha=alpha,
                               stats=stats, output_paths=paths)

        # ------------------------------------------------------------- stacking
        n_used = len(ok_idx)
        # Stacking receives only the aligned frames, so the reference index has
        # to be remapped into that subset before it can select the ground.
        base_local = ok_idx.index(base) if base in ok_idx else None
        method = stack_settings.method
        if settings.mode in ("stars", "milky") \
                and method in ("select", "freeze") and n_used < 4:
            log(
                f"{method} needs 4 or more aligned images ({n_used} available); "
                "using accumulation instead."
            )
            stack_settings = dataclasses.replace(stack_settings, method="accumulate")

        progress(0.56, "Stacking…")
        stack_started = time.perf_counter()
        linear_image = None
        timelapse_display = False
        output_wcs = None
        try:
            if settings.timelapse and not job.preview \
                    and settings.mode in ("stars", "milky") \
                    and settings.method != "align_only":
                frames = int(max(2, settings.timelapse_frames))
                if n_used < frames:
                    raise PipelineError(
                        f"Time-lapse needs at least {frames} aligned frames; "
                        f"only {n_used} are available."
                    )
                if not job.output_path:
                    raise PipelineError("Choose an output file for the time-lapse.")
                groups = n_used - frames + 1
                moving = str(settings.timelapse_sky) != "fixed"
                inset = (_timelapse_inset(
                    transforms, ok_idx, frames, groups, w, h) if moving else 0)
                if inset:
                    log(
                        f"Trimmed {inset}px from the edge so every moving-sky "
                        "step covers the same frame."
                    )

                develop_settings = _timelapse_develop_settings(job, settings)
                # Fit the sky background once, on the reference frame.  Fitting
                # it inside every window lets the low-order surface wander by a
                # fraction of a percent and the whole sequence pumps; one fixed
                # surface keeps the pedestal still while still removing the
                # lens vignetting and light-pollution gradient.
                background_model = None
                if develop_settings.background:
                    progress(0.55, "Measuring the sky background…")
                    background_model = fit_background(
                        to_float(arrays[base]), alpha)
                    if background_model is None:
                        log(
                            "Could not fit one shared sky background; each "
                            "step will be fitted separately, so the sequence "
                            "may pulse slightly."
                        )
                # One stretch for the whole sequence, measured on the prepared
                # reference frame.  Re-measuring per window makes the slope of
                # the mapping change with the stack's noise, which is visible
                # as sky pumping and, worse, makes a locked foreground change
                # brightness from step to step.
                progress(0.55, "Measuring the develop profile…")
                base_ready, base_alpha = prepare_develop_linear(
                    to_float(arrays[base]), develop_settings, alpha,
                    background_model)
                reference_sky = _sky_level(base_ready, base_alpha)
                shared_stretch = (
                    auto_stretch_params(base_ready, None, base_alpha)
                    if develop_settings.auto_stretch else None)
                fingerprint = _timelapse_fingerprint(
                    job, settings, develop_settings, frames, groups)
                manifest_path = _timelapse_manifest_path(job.output_path)
                manifest = _load_timelapse_manifest(manifest_path)

                def _as_int(value, default: int) -> int:
                    try:
                        return int(value)
                    except (TypeError, ValueError, OverflowError):
                        return default

                resume = (
                    manifest.get("fingerprint") == fingerprint
                    and _as_int(manifest.get("version"), 0)
                    == _TIMELAPSE_VERSION
                    and _as_int(manifest.get("inset"), -1) == int(inset)
                )
                if manifest.get("fingerprint") and not resume:
                    log(
                        "The saved time-lapse was made with different "
                        "settings, inputs or an older version; rendering it "
                        "again."
                    )
                # Only files this export recorded may ever be removed as stale.
                previous_outputs = [
                    name for name in ((manifest.get("outputs") or [])
                                      if isinstance(manifest.get("outputs"), list)
                                      else [])
                    if isinstance(name, str) and os.path.basename(name) == name
                ]
                completed: set[int] = set()
                if resume:
                    try:
                        completed = {
                            int(v) for v in manifest.get("completed", [])
                            if 1 <= int(v) <= groups
                        }
                    except (TypeError, ValueError, OverflowError):
                        completed = set()
                    if completed:
                        log(
                            f"Resuming the time-lapse: {len(completed)} of "
                            f"{groups} frames are already saved."
                        )
                if not resume:
                    manifest = {}

                ground_plate = None
                if (stack_settings.method in ("freeze", "select")
                        and alpha is not None
                        and float(alpha.min()) < 0.999):
                    progress(0.56, "Preparing a fixed foreground plate…")
                    ground_plate = build_ground_plate(
                        arrays, centre=base, count=3,
                        progress=_map_progress(progress, 0.56, 0.02),
                        cancel=cancel,
                    )

                out_paths: list[str] = []
                last_out = None
                last_linear = None
                last_valid = None
                develop_seconds = 0.0
                rendered_any = False
                for g in range(groups):
                    _check(cancel)
                    path = _derive_timelapse_path(
                        job.output_path, g + 1, settings)
                    complete = (
                        (g + 1) in completed and os.path.isfile(path)
                        and os.path.getsize(path) > 0)
                    # Re-render the final frame on an otherwise complete resume
                    # so the job still returns a preview and a develop source.
                    if complete and not (last_out is None and g == groups - 1):
                        out_paths.append(path)
                        continue

                    subset = ok_idx[g:g + frames]
                    sub_arrays = [arrays[i] for i in subset]
                    if moving:
                        reference = transforms[ok_idx[g + frames // 2]]
                        sub_T = [
                            transforms[i].relative_to(reference)
                            for i in subset
                        ]
                    else:
                        sub_T = [transforms[i] for i in subset]
                    out, valid, _st = stack_images(
                        sub_arrays, sub_T, stack_settings, alpha,
                        progress=_map_progress(
                            progress, 0.56 + 0.26 * g / groups, 0.26 / groups),
                        cancel=cancel, log=None,
                        ground_index=None,
                        ground_plate=ground_plate,
                    )
                    out = _crop_timelapse(out, inset)
                    valid = _crop_timelapse(valid, inset)
                    window_alpha = (
                        _crop_timelapse(alpha, inset)
                        if alpha is not None else None)

                    # Run the linear half of Develop once, so the stretch is
                    # measured on exactly the pixels it will be applied to.
                    linear_ready, _ = prepare_develop_linear(
                        out, develop_settings, window_alpha, background_model)
                    linear_ready = _match_sky_level(
                        linear_ready, window_alpha, reference_sky)

                    stretch = shared_stretch

                    develop_started = time.perf_counter()
                    display = render_develop(
                        linear_ready, develop_settings,
                        sky_alpha=(window_alpha
                                   if develop_settings.segmentation else None),
                        valid=valid,
                        max_dim=None,
                        stretch_params=stretch,
                        preprocessed=True,
                    )
                    develop_seconds += time.perf_counter() - develop_started
                    try:
                        save_image(
                            display, path,
                            fmt=settings.output_format,
                            quality=int(settings.jpeg_quality),
                            color_space="srgb",
                            metadata=f"{APP_NAME} time-lapse {g + 1}/{groups}",
                        )
                    except Exception as exc:
                        raise PipelineError(
                            "Could not write time-lapse frame "
                            f"{g + 1} of {groups} ({os.path.basename(path)}):\n"
                            f"{exc}"
                        ) from exc
                    rendered_any = True
                    out_paths.append(path)
                    last_out = display
                    last_linear = out
                    last_valid = valid
                    completed.add(g + 1)
                    manifest.update({
                        "version": _TIMELAPSE_VERSION,
                        "fingerprint": fingerprint,
                        "frames": frames,
                        "groups": groups,
                        "sky": settings.timelapse_sky,
                        "inset": int(inset),
                        "fps": int(settings.timelapse_fps),
                        "completed": sorted(completed),
                        "outputs": [os.path.basename(p) for p in out_paths],
                        "video": manifest.get("video", ""),
                    })
                    _write_timelapse_manifest(manifest_path, manifest)
                    log(
                        f"Time-lapse frame {g + 1}/{groups} → "
                        f"{os.path.basename(path)}"
                    )

                # Remove frames an earlier, longer run wrote into this folder so
                # the movie never mixes two sequences.  Only names recorded in
                # that run's manifest are touched: a user's own stack_0004.tif
                # in the same folder must survive.
                keep = {os.path.basename(p) for p in out_paths}
                out_folder = os.path.dirname(os.path.abspath(job.output_path))
                for name in previous_outputs:
                    if name in keep:
                        continue
                    stale = os.path.join(out_folder, name)
                    if not os.path.isfile(stale):
                        continue
                    try:
                        os.unlink(stale)
                    except OSError:
                        continue

                video_path = ""
                if settings.timelapse_video:
                    root, _ = os.path.splitext(job.output_path)
                    video_path = root + ".mp4"
                    video_fresh = (
                        not rendered_any and resume
                        and os.path.isfile(video_path)
                        and int(manifest.get("fps", 0))
                        == int(settings.timelapse_fps))
                    if not video_available():
                        log("ffmpeg was not found; frames were saved without a movie.")
                        video_path = ""
                    elif not video_fresh:
                        progress(0.90, "Encoding the time-lapse movie…")
                        try:
                            video_path = encode_image_files(
                                out_paths, video_path,
                                fps=int(settings.timelapse_fps),
                                codec="h264",
                                resolution="original",
                                quality=95,
                                progress=_map_progress(progress, 0.90, 0.06),
                                cancel=cancel,
                            )
                            log(f"Saved the time-lapse movie {video_path}")
                        except InterruptedError:
                            raise
                        except Exception as exc:  # a movie is a convenience
                            video_path = ""
                            log(f"The movie could not be encoded: {exc}")
                    manifest["video"] = video_path
                    _write_timelapse_manifest(manifest_path, manifest)

                if last_out is None:
                    raise PipelineError(
                        "The time-lapse finished but no frame could be read.")
                image = last_out
                linear_image = last_linear
                timelapse_display = True
                if alpha is not None and inset:
                    alpha = _crop_timelapse(alpha, inset)
                valid = (last_valid if last_valid is not None
                         else np.ones(image.shape[:2], bool))
                stack_stats = {
                    "method": "timelapse",
                    "frames": frames,
                    "groups": groups,
                    "sky": settings.timelapse_sky,
                    "inset": int(inset),
                    "video": video_path,
                    "resumed": bool(resume and completed),
                }
                timings["stack"] = (
                    time.perf_counter() - stack_started - develop_seconds)
                timings["enhance"] = develop_seconds
                progress(0.96, "Time-lapse complete.")
            else:
                out, valid, stack_stats = stack_images(
                    [arrays[i] for i in ok_idx],
                    [transforms[i] for i in ok_idx],
                    stack_settings,
                    alpha,
                    progress=_map_progress(progress, 0.58, 0.24),
                    cancel=cancel,
                    log=log,
                    weights=frame_weights,
                    ground_index=base_local,
                    on_preview=_emit_live,
                    corrections=(
                        [corrections[i] for i in ok_idx]
                        if corrections is not None else None),
                )
                if settings.mode == "trails" and settings.gap_fill:
                    gap_length = int(settings.gap_length)
                    if settings.gap_auto:
                        progress(0.82, "Measuring the gap between stars…")
                        # One frame of star motion: enough to close the gap a
                        # dropped frame leaves, and deliberately short of the
                        # spacing between neighbouring trails, which is what a
                        # longer bridge would start filling (a grey veil of
                        # thin filaments is very visible in dense fields).
                        gap_length = estimate_gap_length(
                            [arrays[i] for i in ok_idx[: min(4, len(ok_idx))]],
                            alpha,
                        )
                        stats_gap = gap_length
                    else:
                        stats_gap = gap_length
                    progress(0.83, "Filling gaps between star positions…")
                    out, trail_mask = fill_gaps(
                        out, alpha,
                        gap_length,
                        float(settings.gap_sensitivity),
                        float(settings.gap_amount),
                        auto=False,
                        progress=_map_progress(progress, 0.82, 0.02),
                        cancel=cancel,
                    )
                    stack_stats["gap_length"] = int(stats_gap)
                    stack_stats["gap_pixels"] = int(np.count_nonzero(trail_mask))
                    log(f"Filled trail gaps {gap_length}px wide.")
                timings["stack"] = time.perf_counter() - stack_started
                # Keep a private copy: the enhancement stage is allowed to
                # work in place, and Develop must always see the untouched
                # linear stack.
                linear_image = out.copy()
                progress(0.84, "Enhancing…")
                enhance_started = time.perf_counter()
                out = apply_enhancements(out, valid, alpha, tone_settings, log=log)
                timings["enhance"] = time.perf_counter() - enhance_started
                image = out
                out_paths = []
                # The output grid is the reference frame's grid, so the
                # reference plate solution describes the stack (previews are
                # excluded: the preview path never writes a file).
                if not job.preview:
                    wcs_list = getattr(loaded, "wcs", None) or []
                    if base < len(wcs_list):
                        output_wcs = wcs_list[base]
                    if job.output_path:
                        # FITS is the interchange master, so it must stay
                        # scene-linear: writing the auto-brightened, HDR,
                        # star-boosted display copy would clip every highlight
                        # before a downstream tool stretched it.  The raster
                        # formats keep the finished look.
                        save_data = out
                        if (str(getattr(settings, "output_format", "")).lower()
                                == "fits" and linear_image is not None):
                            save_data = linear_image
                        path = _save_result(
                            save_data, job.output_path, settings, still_input,
                            wcs=output_wcs)
                        out_paths = [path]
                        log(f"Saved {path}")
                    elif not job.keep_image:
                        raise PipelineError(
                            "Choose an output file before stacking.")
        except InterruptedError as exc:
            raise CancelledError(str(exc)) from exc

        preview = (_display_preview(image) if timelapse_display
                   else _preview(image, still_input))
        sky_alpha = alpha
        if sky_alpha is not None and sky_alpha.shape[:2] != image.shape[:2]:
            sky_alpha = resize(sky_alpha, image.shape[1], image.shape[0])
        stats = {
            "frames_total": n_total,
            "frames_used": n_used,
            "failed": failed_names,
            "base": names[base],
            "stack": stack_stats,
            "output_paths": out_paths,
            "elapsed": time.time() - started,
            "preview": job.preview,
            "source": loaded.source_kind,
            "align_model": getattr(settings, "align_model", ""),
            "wcs_frames": sum(
                1 for w in (getattr(loaded, "wcs", None) or []) if w is not None
            ),
            "quality": summarize_quality(quality) if quality else {},
            "frames": _frame_report(
                quality, transforms, ok_idx, failed_idx,
                [os.path.basename(p) for p in (loaded.paths or job.star_paths)],
                noises=getattr(loaded, "noise", None),
                weights=frame_weights,
            ),
        }
        total = time.time() - started
        stats["timings"] = dict(timings, total=total)
        if log is not None:
            parts = [
                f"{name} {timings[key]:.0f} s"
                for name, key in (
                    ("load", "decode"), ("segment", "segment"),
                    ("detect", "detect"), ("align", "align"),
                    ("stack", "stack"), ("develop", "enhance"),
                )
                if key in timings
            ]
            log(f"Timing: {' · '.join(parts)} · total {total:.0f} s")
        progress(1.0, "Done.")
        return StackResult(
            preview=preview,
            image=image if job.keep_image or job.preview else None,
            valid=valid,
            sky_alpha=sky_alpha,
            stats=stats,
            output_paths=out_paths,
            linear_image=(linear_image
                          if (job.keep_image or job.preview) else None),
            wcs=output_wcs,
        )
    except CalibrationError as exc:
        raise PipelineError(str(exc)) from exc
    except ImageLoadError as exc:
        raise PipelineError(str(exc)) from exc
    except InterruptedError as exc:
        # Every cancellation path in this package raises InterruptedError, so
        # classify by type.  The old message sniffing also turned unrelated
        # errors that happened to contain "cancel" into a silent cancellation.
        raise CancelledError(str(exc)) from exc
    except KeyboardInterrupt as exc:
        raise CancelledError("Cancelled.") from exc
    finally:
        if loaded is not None:
            loaded.cleanup()
