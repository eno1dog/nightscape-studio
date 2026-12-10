"""Job orchestration: load, calibrate, align, stack, enhance, save."""

from __future__ import annotations

import dataclasses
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
    apply_calibration,
    build_master_dark,
    build_master_flat,
)
from .config import StackSettings
from .enhance import apply_enhancements
from .imageops import (
    hot_pixel_clean,
    luma,
    preview_from_linear,
    resize,
    to_float,
)
from .mask import SkyMask
from .output import format_extension, save_result
from .quality import screen_detections, summarize as summarize_quality
from .rawio import ImageLoadError, decode_image
from .segmentation import auto_sky_alpha
from .stack import align_only_export, stack_images
from .stars import detect_stars
from .trails import estimate_gap_length, fill_gaps, remove_streaks

ProgressFn = Callable[[float, str], None]
LogFn = Callable[[str], None]
CancelFn = Callable[[], bool]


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
    output_path: str = ""
    settings: StackSettings = field(default_factory=StackSettings)
    mask: SkyMask = field(default_factory=SkyMask)
    preview: bool = False
    preview_max_dim: int = 1500
    keep_image: bool = False
    streak_mask: np.ndarray | None = None


@dataclass
class StackResult:
    preview: np.ndarray
    image: np.ndarray | None = None
    valid: np.ndarray | None = None
    sky_alpha: np.ndarray | None = None
    stats: dict = field(default_factory=dict)
    output_paths: list[str] = field(default_factory=list)


@dataclass
class LoadedSet:
    arrays: list
    tempdir: str | None = None
    memmap: bool = False
    still_input: bool = False

    def cleanup(self):
        if self.memmap:
            for a in self.arrays:
                try:
                    del a
                except Exception:
                    pass
        self.arrays.clear()
        if self.tempdir:
            shutil.rmtree(self.tempdir, ignore_errors=True)
            self.tempdir = None


def _decode_workers(preview: bool) -> int:
    """Threads used for decoding.

    Every in-flight full-resolution frame costs roughly 0.9 GB while it is
    decoded, normalised to RGB and sRGB-decoded, so the full-resolution path
    stays at four; previews are small enough to use more.
    """
    cpus = os.cpu_count() or 4
    if preview:
        return max(2, min(6, cpus))
    return max(2, min(4, cpus))


def _check(cancel: CancelFn | None):
    if cancel is not None and cancel():
        raise CancelledError("Cancelled.")


def _physical_memory() -> int:
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        return 8 * 1024 ** 3


def _median_sky(arr: np.ndarray, alpha: np.ndarray) -> float:
    step = max(1, max(arr.shape[:2]) // 600)
    small = to_float(arr[::step, ::step])
    a = alpha[::step, ::step] > 0.5
    vals = luma(small)
    sample = vals[a] if np.any(a) else vals.ravel()
    if sample.size == 0:
        return 0.0
    return float(np.median(sample))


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
    """Yield decoded frames in order, decoding ahead on a thread pool.

    ``cv2.imdecode`` and most numpy array work release the GIL, so a handful
    of threads overlaps file I/O with the JPEG decode and the sRGB lookup.
    Only ``workers`` frames are in flight at once, which keeps the peak
    footprint to a few hundred MB per thread instead of the whole sequence.
    """
    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(int(workers), len(paths) or 1))
    if workers == 1:
        for path in paths:
            _check(cancel)
            yield decode_image(path, **kwargs)
        return

    it = iter(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: list = []
        for _ in range(workers):
            path = next(it, None)
            if path is None:
                break
            pending.append(pool.submit(decode_image, path, **kwargs))
        while pending:
            future = pending.pop(0)
            yield future.result()
            path = next(it, None)
            if path is not None:
                pending.append(pool.submit(decode_image, path, **kwargs))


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

    dark = flat = None
    if job.dark_paths:
        progress(0.01, "Building master dark…")
        dark = build_master_dark(job.dark_paths, progress=lambda f, m: progress(0.01 + 0.045 * f, m),
                                 cancel=cancel, max_dim=max_dim, half_size=half)
        log(f"Master dark built from {len(job.dark_paths)} frames.")
    if job.flat_paths:
        progress(0.06, "Building master flat…")
        flat = build_master_flat(job.flat_paths, homogenize=settings.homogenize_flats,
                                 progress=lambda f, m: progress(0.06 + 0.045 * f, m),
                                 cancel=cancel, max_dim=max_dim, half_size=half)
        log(f"Master flat built from {len(job.flat_paths)} frames.")

    n = len(job.star_paths)
    first = True
    h = w = 0
    memmap = False
    tempdir = None
    arrays: list[np.ndarray] = []
    medians: list[float] = []
    alpha = None

    total_bytes_est = 0
    still_input = True
    decode_started = time.perf_counter()
    try:
        frames = _decode_frames(
            job.star_paths,
            _decode_workers(preview),
            cancel,
            half_size=half,
            max_dim=max_dim,
        )
        for i, path in enumerate(job.star_paths):
            _check(cancel)
            try:
                arr, info = next(frames)
            except StopIteration:
                break
            except ImageLoadError:
                raise
            except CancelledError:
                raise
            except Exception as exc:
                raise PipelineError(f"Could not load {os.path.basename(path)}:\n{exc}") from exc
            if info.get("is_raw"):
                still_input = False

            if first:
                h, w = arr.shape[:2]
                alpha = job.mask.alpha(h, w)
                total_bytes_est = h * w * 3 * 2 * n
                budget = int(_physical_memory() * 0.40)
                memmap = (not preview) and total_bytes_est > budget
                if memmap:
                    tempdir = tempfile.mkdtemp(prefix="mws_cache_")
                    log(
                        f"Images are large ({total_bytes_est / 1e9:.1f} GB total); "
                        "using a temporary disk cache to keep memory low."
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

            dark_m = _match_master(dark, (h, w), preview)
            flat_m = _match_master(flat, (h, w), preview)
            if dark_m is not None or flat_m is not None:
                arr = apply_calibration(arr, dark_m, flat_m)
            if settings.reduce_dynamic_noise:
                arr = hot_pixel_clean(arr)

            medians.append(_median_sky(arr, alpha))
            if memmap:
                mm = np.memmap(
                    os.path.join(tempdir, f"frame_{i:04d}.dat"),
                    dtype=np.uint16, mode="w+", shape=(h, w, 3),
                )
                mm[:] = arr
                mm.flush()
                arrays.append(mm)
            else:
                arrays.append(arr)
            progress(0.10 + 0.22 * (i + 1) / n,
                     f"Loading frame {i + 1}/{n} · {os.path.basename(path)}")

        if not arrays:
            raise PipelineError("No star images were loaded.")

        if settings.unify_exposure and len(arrays) > 1:
            base_idx = job.base_index if 0 <= job.base_index < len(arrays) else len(arrays) // 2
            base_med = medians[base_idx] if medians[base_idx] > 1e-7 else 1.0
            adjusted = 0
            for i, arr in enumerate(arrays):
                if i == base_idx or medians[i] <= 1e-7:
                    continue
                gain = float(np.clip(base_med / medians[i], 0.3, 4.0))
                if abs(gain - 1.0) > 0.02:
                    _scale_array(arr, gain)
                    adjusted += 1
            if adjusted:
                log(f"Unified exposure on {adjusted} frames (background matched to base).")

        if timings is not None:
            timings["decode"] = time.perf_counter() - decode_started

        return LoadedSet(
            arrays=arrays, tempdir=tempdir, memmap=memmap, still_input=still_input
        ), alpha
    except BaseException:
        # Never strand the multi-gigabyte frame cache: a cancelled or
        # failed load must remove it here, not only in run_job.
        if tempdir:
            shutil.rmtree(tempdir, ignore_errors=True)
        raise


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
    detections: list[np.ndarray] = [np.zeros((0, 3), np.float32) for _ in range(n)]
    workers = max(1, min(6, os.cpu_count() or 4, n))
    if workers == 1:
        for i in range(n):
            _check(cancel)
            detections[i] = detect_stars(
                arrays[i], alpha, max_stars=max_stars, max_dim=max_dim
            )
            progress(0.36 + 0.10 * (i + 1) / n, f"Finding stars {i + 1}/{n}")
        return detections

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                detect_stars, arrays[i], alpha,
                max_stars=max_stars, max_dim=max_dim,
            ): i
            for i in range(n)
        }
        done = 0
        for future in as_completed(futures):
            i = futures[future]
            detections[i] = future.result()
            done += 1
            if cancel is not None and cancel():
                for f in futures:
                    f.cancel()
                raise CancelledError("Cancelled.")
            progress(0.36 + 0.10 * done / n, f"Finding stars {done}/{n}")
    return detections


def _align_one(payload):
    """Align one frame.  Module-level so a process pool can pickle it."""
    base_stars, stars, shape, src_shape, mode = payload
    try:
        return estimate_alignment(
            base_stars, stars, shape, src_shape, mode=mode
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
    payloads = {
        i: (base_stars, detections[i], shape, arrays[i].shape[:2], mode)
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
        progress(0.46, f"Aligning serially ({exc.__class__.__name__})")
        return {}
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
):
    n = len(arrays)
    max_dim = 1200 if preview else int(getattr(settings, "max_detect_dim", 2000))
    max_stars = 400 if preview else 600
    transforms: list[Alignment | None] = [None] * n

    if settings.mode == "trails" and not settings.trail_align:
        transforms = [identity_alignment() for _ in range(n)]
        return transforms, list(range(n)), [], [], [], base

    h, w = arrays[0].shape[:2]
    spots_alpha = _detection_alpha(alpha)

    progress(0.36, "Finding stars…")
    detect_started = time.perf_counter()
    detections = _detect_all(
        arrays, spots_alpha, max_stars, max_dim, progress, cancel
    )
    if timings is not None:
        timings["detect"] = time.perf_counter() - detect_started
    align_started = time.perf_counter()

    quality: list = []
    usable = list(range(n))
    if getattr(settings, "quality_screen", True):
        usable, quality = screen_detections(detections, base)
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

    pending = [i for i in usable if i != base]
    aligned: dict[int, Alignment] = {}
    if len(pending) > 2:
        aligned = _align_parallel(
            pending, detections, base_stars, (h, w), arrays, mode,
            cancel, progress, n, done,
        )
        done += len(aligned)

    for i in pending:
        _check(cancel)
        al = aligned.get(i)
        if al is None:
            al = _align_one(
                (base_stars, detections[i], (h, w), arrays[i].shape[:2], mode)
            )
        if al.success and al.inliers >= 6 and (preview or al.rms <= 6.0):
            transforms[i] = al
            ok.append(i)
            log(f"Frame {i + 1}: {al.summary()}")
        else:
            failed.append(i)
            reason = al.note or "too few matched stars"
            if al.success and al.rms > 6.0:
                reason = f"alignment residual {al.rms:.1f} px is too high"
            log(f"Frame {i + 1}: could not align ({reason}) — skipped.")
        done += 1
        progress(0.46 + 0.10 * done / max(1, n), f"Aligning frame {done}/{n}")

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
    return transforms, ok, failed, base_stars, quality, base


def _map_progress(progress: ProgressFn, base: float, span: float) -> ProgressFn:
    def fn(frac: float, msg: str):
        progress(base + span * max(0.0, min(1.0, frac)), msg)
    return fn


def _preview(image: np.ndarray, still_input: bool) -> np.ndarray:
    """Render a display preview, using the measured still-frame stretch."""
    try:
        return preview_from_linear(
            image, max_dim=1400, stretch=True, still=still_input
        )
    except TypeError:  # older imageops without the still flag
        return preview_from_linear(
            image, max_dim=1400, stretch=not still_input
        )


def _derive_timelapse_path(path: str, index: int, settings: StackSettings) -> str:
    root, _ = os.path.splitext(path)
    ext = format_extension(settings.output_format)
    return f"{root}_{index:04d}{ext}"


def _align_only_dir(path: str) -> str:
    if not path:
        raise PipelineError("Choose an output folder for Align only mode.")
    if os.path.isdir(path) or path.endswith(os.sep):
        return path
    root, _ = os.path.splitext(path)
    return root + "_aligned"


def run_job(
    job: StackJob,
    progress: ProgressFn | None = None,
    log: LogFn | None = None,
    cancel: CancelFn | None = None,
) -> StackResult:
    progress = progress or (lambda f, m: None)
    log = log or (lambda m: None)
    cancel = cancel or (lambda: False)
    settings = job.settings
    settings.validate()

    if not job.star_paths:
        raise PipelineError("Add at least one star image.")

    n_total = len(job.star_paths)
    base = job.base_index if 0 <= job.base_index < n_total else n_total // 2
    started = time.time()

    loaded: LoadedSet | None = None
    timings: dict[str, float] = {}
    try:
        progress(0.0, "Preparing…")
        loaded, alpha = _load_arrays(job, settings, progress, log, cancel,
                                     timings=timings)
        arrays = loaded.arrays
        h, w = arrays[0].shape[:2]

        # Already-developed stills (JPEG/PNG) carry their own tone curve; the
        # RAW-only tone mapping would double-process them and wash them out.
        still_input = loaded.still_input
        tone_settings = settings
        if still_input and (settings.hdr or settings.auto_brightness):
            tone_settings = dataclasses.replace(
                settings, hdr=False, auto_brightness=False)
            log("Tone mapping skipped for already-developed still frames.")

        # -------------------------------------------------------- segmentation
        segment_started = time.perf_counter()
        need_ground = settings.method == "freeze" and settings.mode == "stars"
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
                log("Sky and foreground could not be separated automatically.")
            else:
                log("Sky and foreground separated automatically.")

        timings["segment"] = time.perf_counter() - segment_started

        # -------------------------------------------------- painted streak mask
        if job.streak_mask is not None:
            progress(0.34, "Removing painted streaks…")
            changed = remove_streaks(
                arrays, job.streak_mask, alpha,
                progress=_map_progress(progress, 0.34, 0.02),
                cancel=cancel,
            )
            if changed:
                log(f"Removed a painted streak from {changed} frame(s).")
            else:
                log("The painted streak region did not need correction.")

        progress(0.36, "Preparing alignment…")
        transforms, ok_idx, failed_idx, _base_stars, quality, base = _align_arrays(
            arrays, alpha, base, settings, job.preview, progress, log, cancel,
            timings=timings,
        )

        names = [os.path.basename(p) for p in job.star_paths]
        failed_names = [names[i] for i in failed_idx if i < len(names)]

        stack_settings = settings
        if job.preview and settings.method == "align_only":
            stack_settings = dataclasses.replace(settings, method="select")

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
        method = stack_settings.method
        if settings.mode == "stars" and method in ("select", "freeze") and n_used < 4:
            log(
                f"{method} needs 4 or more aligned images ({n_used} available); "
                "using accumulation instead."
            )
            stack_settings = dataclasses.replace(stack_settings, method="accumulate")

        progress(0.56, "Stacking…")
        stack_started = time.perf_counter()
        try:
            if settings.timelapse and not job.preview and settings.mode == "stars" \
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
                out_paths = []
                last_out = None
                for g in range(groups):
                    _check(cancel)
                    subset = ok_idx[g:g + frames]
                    sub_arrays = [arrays[i] for i in subset]
                    sub_T = [transforms[i] for i in subset]
                    out, valid, _st = stack_images(
                        sub_arrays, sub_T, stack_settings, alpha,
                        progress=_map_progress(
                            progress, 0.56 + 0.26 * g / groups, 0.26 / groups),
                        cancel=cancel, log=None,
                    )
                    out = apply_enhancements(out, valid, alpha, tone_settings, log=None)
                    path = _derive_timelapse_path(job.output_path, g + 1, settings)
                    save_result(out, path, settings, still=still_input)
                    out_paths.append(path)
                    last_out = out
                    log(f"Time-lapse frame {g + 1}/{groups} → {os.path.basename(path)}")
                image = last_out
                valid = np.ones(image.shape[:2], bool)
                stack_stats = {"method": "timelapse", "frames": frames,
                               "groups": groups}
                progress(0.84, "Time-lapse complete.")
            else:
                out, valid, stack_stats = stack_images(
                    [arrays[i] for i in ok_idx],
                    [transforms[i] for i in ok_idx],
                    stack_settings,
                    alpha,
                    progress=_map_progress(progress, 0.56, 0.26),
                    cancel=cancel,
                    log=log,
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
                        progress=_map_progress(progress, 0.82, 0.02),
                        cancel=cancel,
                    )
                    stack_stats["gap_length"] = int(stats_gap)
                    stack_stats["gap_pixels"] = int(np.count_nonzero(trail_mask))
                    log(f"Filled trail gaps {gap_length}px wide.")
                timings["stack"] = time.perf_counter() - stack_started
                progress(0.84, "Enhancing…")
                enhance_started = time.perf_counter()
                out = apply_enhancements(out, valid, alpha, tone_settings, log=log)
                timings["enhance"] = time.perf_counter() - enhance_started
                image = out
                out_paths = []
                if not job.preview:
                    if job.output_path:
                        path = save_result(
                            out, job.output_path, settings, still=still_input)
                        out_paths = [path]
                        log(f"Saved {path}")
                    elif not job.keep_image:
                        raise PipelineError(
                            "Choose an output file, then press Stack & Save.")
        except InterruptedError as exc:
            raise CancelledError(str(exc)) from exc

        preview = _preview(image, still_input)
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
            "source": "still" if still_input else "raw",
            "align_model": getattr(settings, "align_model", ""),
            "quality": summarize_quality(quality) if quality else {},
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
        )
    except CalibrationError as exc:
        if "cancel" in str(exc).lower():
            raise CancelledError(str(exc)) from exc
        raise PipelineError(str(exc)) from exc
    except ImageLoadError as exc:
        raise PipelineError(str(exc)) from exc
    finally:
        if loaded is not None:
            loaded.cleanup()
