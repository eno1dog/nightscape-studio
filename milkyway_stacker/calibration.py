"""Dark-frame and flat-field calibration for deep-sky and nightscape stacks.

The masters are built with a two-pass kappa-sigma clip instead of a plain mean:
a cosmic ray or a satellite track in one dark frame otherwise becomes a bright
pixel in the master and is subtracted from *every* light.  The second feature is
dark scaling: a dark taken at a different exposure (and, if the metadata exists,
a different sensor temperature) is scaled before subtraction, which is the
difference between a usable dark library and one dark per session.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from .imageops import gaussian_blur, luma, to_float
from .rawio import decode_image, read_exif

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


class CalibrationError(RuntimeError):
    pass


# Dark current roughly doubles every 6 degrees Celsius on a typical CMOS sensor.
DARK_DOUBLING_C = 6.0


@dataclass
class FrameMeta:
    """The exposure metadata a dark frame can be matched on."""

    path: str = ""
    exposure: float | None = None
    temperature: float | None = None
    iso: float | None = None
    camera: str = ""

    def describe(self) -> str:
        bits = []
        if self.exposure is not None:
            bits.append(f"{self.exposure:g}s")
        if self.temperature is not None:
            bits.append(f"{self.temperature:g}°C")
        if self.iso is not None:
            bits.append(f"ISO {self.iso:g}")
        return ", ".join(bits) if bits else "no exposure metadata"


@dataclass
class MasterMeta:
    exposure: float | None = None
    temperature: float | None = None
    count: int = 0

    def describe(self) -> str:
        bits = [f"{self.count} frames"]
        if self.exposure is not None:
            bits.append(f"{self.exposure:g}s")
        if self.temperature is not None:
            bits.append(f"{self.temperature:g}°C")
        return ", ".join(bits)


def _median(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(clean)) if clean else None


def read_meta(path: str) -> FrameMeta:
    """Best-effort exposure metadata; never raises."""
    meta = FrameMeta(path=path)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".fit", ".fits", ".fts"):
        try:
            from .fitsio import read_header

            header = read_header(path)
            exptime = header.get("EXPTIME")
            temp = header.get("CCD-TEMP")
            gain = header.get("GAIN")
            meta.exposure = float(exptime) if exptime is not None else None
            meta.temperature = float(temp) if temp is not None else None
            meta.iso = float(gain) if gain is not None else None
            meta.camera = str(header.get("INSTRUME", "") or "")
            return meta
        except Exception:
            return meta
    try:
        info = read_exif(path)
    except Exception:
        info = {}
    exposure = info.get("exposure")
    meta.exposure = float(exposure) if exposure else None
    iso = info.get("iso")
    meta.iso = float(iso) if iso else None
    meta.camera = str(info.get("camera", "") or "")
    temperature = info.get("temperature")
    if temperature is not None:
        try:
            meta.temperature = float(temperature)
        except Exception:
            pass
    return meta


def _iter_frames(paths, max_dim, half_size, cancel, label, progress,
                 lo, hi):
    for i, path in enumerate(paths):
        if cancel is not None and cancel():
            # Use the same builtin cancellation signal as the sequence, trails
            # and export code; the pipeline maps it to CancelledError at the
            # boundary, so no caller has to match on message text.
            raise InterruptedError("Cancelled.")
        arr, _info = decode_image(path, half_size=half_size, max_dim=max_dim)
        yield path, to_float(arr).astype(np.float32)
        if progress is not None:
            progress(lo + (hi - lo) * (i + 1) / len(paths),
                     f"Reading {label} {i + 1}/{len(paths)}")


def _combine(paths: list[str], progress=None, cancel=None,
             label: str = "calibration frames",
             max_dim: int | None = None, half_size: bool = False,
             clip_sigma: float = 3.0) -> np.ndarray:
    """Kappa-sigma clipped mean of the frames (plain mean when too few)."""
    if not paths:
        raise CalibrationError(f"No {label} were provided.")
    expected: tuple[int, ...] | None = None
    total = np.zeros((0,), np.float32)
    # Clipping needs the second moment; the trimmed centre additionally needs
    # the per-pixel min and max.  A one- or two-frame master can be clipped by
    # nothing, so do not allocate three full-size float32 frames for nothing.
    # Three frames are handled as a per-pixel median (sum - min - max), which
    # rejects one bad frame without needing the second moment.
    count = len(paths)
    need_trim = count >= 3
    need_clip = count >= 4
    squares = np.zeros((0,), np.float32) if need_clip else None
    lo = np.zeros((0,), np.float32) if need_trim else None
    hi = np.zeros((0,), np.float32) if need_trim else None
    n = 0
    # A global noise scale measured from frame-to-frame differences.  A single
    # cosmic ray inflates the *per-pixel* sigma enough to hide itself (0.5 in
    # one of seven frames gives sigma~0.18, so 3 sigma no longer rejects it),
    # while the difference between frames is blind to fixed pattern and only
    # sees noise.
    prev_sample = None
    diff_sum = 0.0
    diff_n = 0
    for path, x in _iter_frames(paths, max_dim, half_size, cancel, label,
                                progress, 0.0, 0.5):
        if expected is None:
            expected = x.shape
            total = np.zeros_like(x)
            if need_clip:
                squares = np.zeros_like(x)
            if need_trim:
                lo = np.full_like(x, np.inf)
                hi = np.full_like(x, -np.inf)
        if x.shape != expected:
            raise CalibrationError(
                "Calibration frames must have the same resolution as the star "
                f"images.\n\n{x.shape[1]}x{x.shape[0]} vs "
                f"{expected[1]}x{expected[0]}\n{os.path.basename(path)}"
            )
        total += x
        if squares is not None:
            squares += x * x
        if lo is not None:
            np.minimum(lo, x, out=lo)
            np.maximum(hi, x, out=hi)
        sample = x[::7, ::7]
        if prev_sample is not None and sample.shape == prev_sample.shape:
            diff_sum += float(np.sum(np.abs(sample - prev_sample)))
            diff_n += sample.size
        prev_sample = sample
        n += 1
    if n == 0:
        raise CalibrationError(f"No usable {label}.")
    if n == 3 and lo is not None and hi is not None:
        # Median of three = sum - min - max.  A single cosmic ray, satellite
        # trail or dead frame is rejected exactly, while the four-frame path
        # above keeps its existing kappa-sigma behaviour.
        median3 = total
        median3 -= lo
        median3 -= hi
        return median3.astype(np.float32)
    mean = total / float(n)
    if not need_clip or n < 3 or clip_sigma <= 0.0:
        return mean

    # Clip around a *trimmed* mean: one cosmic ray moves the plain mean far
    # enough that no good sample falls inside the threshold any more, and the
    # pixel then clips to nothing.  Dropping the per-pixel minimum and maximum
    # removes that single outlier (and the matching dark frame at the other
    # end) before the clip centre is computed.
    if n >= 4:
        trim_n = float(n - 2)
        # Reuse the accumulators in place: at full resolution each stray
        # temporary is another ~700 MB frame.
        robust_sum = total
        robust_sum -= lo
        robust_sum -= hi
        robust_sq = squares
        np.multiply(lo, lo, out=lo)
        robust_sq -= lo
        np.multiply(hi, hi, out=hi)
        robust_sq -= hi
    else:
        trim_n = float(n)
        robust_sum = total
        robust_sq = squares
    centre = robust_sum
    centre /= trim_n
    variance = robust_sq
    variance /= trim_n
    variance -= centre * centre
    np.maximum(variance, 0.0, out=variance)
    sigma = np.sqrt(variance, out=variance)
    if diff_n > 0:
        # mean |N(0, 2s^2)| = 0.798 * sqrt(2) * s
        noise = (diff_sum / diff_n) / (0.7979 * math.sqrt(2.0))
        if np.isfinite(noise) and noise > 0.0:
            sigma = np.minimum(sigma, 4.0 * noise)
    sigma = np.maximum(sigma, 1e-7)
    keep_count = np.zeros_like(mean)
    keep_sum = np.zeros_like(mean)
    for _path, x in _iter_frames(paths, max_dim, half_size, cancel, label,
                                progress, 0.5, 1.0):
        keep = np.abs(x - centre) <= float(clip_sigma) * sigma
        keep_sum += np.where(keep, x, 0.0)
        keep_count += keep
    clipped = keep_sum / np.maximum(keep_count, 1.0)
    # Where clipping rejected almost everything (a moving star, or two cosmic
    # rays in one pixel), fall back to the robust centre rather than a value
    # built from one sample.
    sparse = keep_count < 2
    if sparse.any():
        clipped[sparse] = centre[sparse]
    return clipped.astype(np.float32)


def build_master_dark(paths: list[str], progress=None, cancel=None,
                      max_dim: int | None = None, half_size: bool = False,
                      clip_sigma: float = 3.0) -> np.ndarray | None:
    """Sigma-clipped master dark (float32, linear 0..1)."""
    if not paths:
        return None
    return _combine(paths, progress=progress, cancel=cancel,
                    label="dark frames", max_dim=max_dim, half_size=half_size,
                    clip_sigma=clip_sigma)


def build_master_bias(paths: list[str], progress=None, cancel=None,
                      max_dim: int | None = None,
                      half_size: bool = False) -> np.ndarray | None:
    """Sigma-clipped master bias (float32, linear 0..1)."""
    if not paths:
        return None
    return _combine(paths, progress=progress, cancel=cancel,
                    label="bias frames", max_dim=max_dim, half_size=half_size)


def build_master_flat(
    paths: list[str],
    homogenize: bool = True,
    progress=None,
    cancel=None,
    max_dim: int | None = None,
    half_size: bool = False,
    subtract: np.ndarray | None = None,
) -> np.ndarray | None:
    """Average and normalise flat frames into a master flat (float32).

    ``subtract`` (a master bias or dark) is removed from every flat before it
    is normalised; without it the bias pedestal dominates the median and the
    flat under-corrects the vignetting.  Each channel is divided by its own
    median so the flat never tints the stack.
    """
    if not paths:
        return None
    flat = _combine(paths, progress=progress, cancel=cancel,
                    label="flat frames", max_dim=max_dim, half_size=half_size)
    if subtract is not None:
        if subtract.shape != flat.shape:
            raise CalibrationError(
                "Bias frames do not match the flat frames' resolution.")
        flat = np.maximum(flat - subtract, 1e-6)
    flat = np.clip(flat, 1e-6, None)
    if homogenize:
        # Twilight and phone-screen flats carry their own illumination
        # gradient.  Averaging the frame with its mirrors cancels the odd part
        # of that gradient; the real vignetting (even in both axes) survives.
        # In-place mirror average: one extra full frame, not four.  The
        # strided views are read where they are, so no copies are made.
        acc = flat.copy()
        acc += flat[:, ::-1, :]
        acc += flat[::-1, :, :]
        acc += flat[::-1, ::-1, :]
        acc *= 0.25
        flat = acc
        sigma = max(1.0, min(flat.shape[:2]) * 0.0015)
        flat = gaussian_blur(flat, sigma)
    for c in range(flat.shape[2]):
        med = float(np.median(flat[..., c]))
        if med <= 1e-8:
            raise CalibrationError("A flat frame appears to be completely black.")
        flat[..., c] /= med
    return flat.astype(np.float32)


def master_meta(paths: list[str], limit: int = 8) -> MasterMeta:
    """Median exposure/temperature of a calibration set (sampled)."""
    if not paths:
        return MasterMeta()
    step = max(1, len(paths) // max(1, int(limit)))
    sample = paths[::step][: max(1, int(limit))]
    metas = [read_meta(path) for path in sample]
    return MasterMeta(
        exposure=_median([m.exposure for m in metas]),
        temperature=_median([m.temperature for m in metas]),
        count=len(paths),
    )


def dark_scale(light: FrameMeta, dark: MasterMeta,
               tolerance: tuple[float, float] = (0.2, 5.0)) -> float:
    """Exposure (and temperature) scale for a dark taken on another night.

    Returns 1.0 when either exposure is unknown or the ratio is outside
    ``tolerance``; the caller logs the decision, this function never guesses
    from a single number.
    """
    scale = 1.0
    if (light.exposure and dark.exposure
            and light.exposure > 0 and dark.exposure > 0):
        ratio = float(light.exposure) / float(dark.exposure)
        if tolerance[0] <= ratio <= tolerance[1]:
            scale = ratio
    if (light.temperature is not None and dark.temperature is not None
            and abs(float(light.temperature) - float(dark.temperature)) <= 15.0):
        scale *= float(2.0 ** ((float(light.temperature)
                                - float(dark.temperature)) / DARK_DOUBLING_C))
    return float(np.clip(scale, 0.05, 20.0))


def column_defect_map(dark: np.ndarray, k: float = 6.0,
                      min_fraction: float = 0.6,
                      max_lines: float = 0.05) -> np.ndarray:
    """Boolean map of whole columns and rows that are stuck high in a dark.

    A hot column is a readout defect: every pixel in it carries extra charge,
    which a per-pixel ``hot_pixel_map`` misses because the excess is modest.
    The line is found from the *median* of its pixels (robust to a bright star
    or a cosmic ray) and confirmed by the fraction of pixels above a global
    threshold.  ``max_lines`` refuses to "repair" a solution where a large
    fraction of lines look hot, which is a gradient or a broken master, not a
    defect.
    """
    if dark is None or not getattr(dark, "size", 0):
        return np.zeros((0, 0), bool)
    light = luma(np.asarray(dark, np.float32))
    if light.ndim != 2 or min(light.shape) < 8:
        return np.zeros(light.shape[:2], bool)

    sample = light.reshape(-1)
    stride = max(1, sample.size // 200_000)
    sample = sample[::stride]
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med))) * 1.4826
    if not np.isfinite(mad) or mad <= 0.0:
        mad = float(np.std(sample))
    if not np.isfinite(mad) or mad <= 0.0:
        mad = 1e-6
    pixel_threshold = med + float(k) * mad

    mask = np.zeros(light.shape[:2], bool)

    def _flag(profile: np.ndarray, axis: int) -> np.ndarray | None:
        base = float(np.median(profile))
        spread = float(np.median(np.abs(profile - base))) * 1.4826
        if not np.isfinite(spread) or spread <= 0.0:
            spread = float(np.std(profile))
        if not np.isfinite(spread) or spread <= 0.0:
            return None
        candidates = np.flatnonzero(profile > base + float(k) * spread)
        if candidates.size == 0 or candidates.size > max_lines * profile.size:
            return None
        kept = []
        for index in candidates:
            line = light[:, index] if axis == 0 else light[index, :]
            if float(np.mean(line > pixel_threshold)) >= min_fraction:
                kept.append(int(index))
        return np.asarray(kept, np.int64) if kept else None

    # A line is judged on its median against the other lines' spread, then
    # confirmed by the fraction of its pixels above the global threshold.
    cols = _flag(np.median(light, axis=0), 0)
    rows = _flag(np.median(light, axis=1), 1)
    if cols is not None:
        mask[:, cols] = True
    if rows is not None:
        mask[rows, :] = True
    return mask


def hot_pixel_map(dark: np.ndarray, k: float = 8.0,
                  min_value: float = 0.002) -> np.ndarray:
    """Boolean map of pixels that are hot in a master dark."""
    if dark is None or dark.size == 0:
        return np.zeros((0, 0), bool)
    light = luma(np.asarray(dark, np.float32))
    sample = light.reshape(-1)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return np.zeros(light.shape, bool)
    stride = max(1, sample.size // 300_000)
    med = float(np.median(sample[::stride]))
    mad = float(np.median(np.abs(sample[::stride] - med))) * 1.4826
    if not np.isfinite(mad) or mad <= 0.0:
        mad = float(np.std(sample[::stride]))
    if not np.isfinite(mad) or mad <= 0.0:
        mad = 1e-6
    threshold = max(float(min_value), med + float(k) * mad)
    return light > threshold


def _fill_lines(x: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Interpolate flagged full-height columns / full-width rows.

    A 3x3 median is the right repair for an isolated hot pixel, but on a
    one-pixel-wide line three of the nine samples are themselves defective.
    Whole lines are therefore rebuilt from the average of their nearest clean
    neighbours, which is exact for a readout offset.
    """
    if lines is None or not lines.any():
        return x
    h, w = lines.shape[:2]
    cols = np.flatnonzero(lines.all(axis=0))
    rows = np.flatnonzero(lines.all(axis=1))
    stray = int(np.count_nonzero(lines)) - int(cols.size) * h \
        - int(rows.size) * w + int(cols.size) * int(rows.size)
    if stray > 0:  # not a pure line mask; leave it to the median
        return x
    valid_cols = np.flatnonzero(~np.isin(np.arange(w), cols))
    valid_rows = np.flatnonzero(~np.isin(np.arange(h), rows))
    if cols.size:
        if valid_cols.size == 0:
            return x
        for c in cols:
            left = valid_cols[valid_cols < c]
            right = valid_cols[valid_cols > c]
            if left.size and right.size:
                x[:, c] = 0.5 * (x[:, left[-1]] + x[:, right[0]])
            elif left.size:
                x[:, c] = x[:, left[-1]]
            else:
                x[:, c] = x[:, right[0]]
    if rows.size:
        if valid_rows.size == 0:
            return x
        for r in rows:
            above = valid_rows[valid_rows < r]
            below = valid_rows[valid_rows > r]
            if above.size and below.size:
                x[r, :] = 0.5 * (x[above[-1], :] + x[below[0], :])
            elif above.size:
                x[r, :] = x[above[-1], :]
            else:
                x[r, :] = x[below[0], :]
    return x


def cosmetic_correct(arr: np.ndarray, defects: np.ndarray,
                     dilate: int = 0,
                     lines: np.ndarray | None = None) -> np.ndarray:
    """Replace hot pixels with the median of their neighbours (uint16 in/out).

    ``lines`` optionally marks whole columns and rows that are defective; they
    are rebuilt by interpolation instead of the median filter.
    """
    if ((defects is None or defects.size == 0)
            and (lines is None or not lines.any())):
        return arr
    h, w = arr.shape[:2]
    if defects is not None and defects.shape[:2] != (h, w):
        defects = None
    if lines is not None and lines.shape[:2] != (h, w):
        lines = None
    if defects is None:
        defects = np.zeros((h, w), bool)
    mask = defects
    if dilate > 0:
        if cv2 is None:
            return arr
        mask = cv2.dilate(mask.astype(np.uint8),
                          np.ones((2 * int(dilate) + 1,) * 2, np.uint8),
                          iterations=1).astype(bool)
    if not mask.any() and (lines is None or not lines.any()):
        return arr
    x = to_float(arr).astype(np.float32)
    if lines is not None and lines.any():
        x = np.ascontiguousarray(_fill_lines(x, lines))
    if mask.any():
        if cv2 is not None:
            repaired = cv2.medianBlur(x, 3)
        else:  # pragma: no cover - OpenCV is a hard dependency in practice
            padded = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
            neighbours = [padded[dy:dy + h, dx:dx + w]
                          for dy in range(3) for dx in range(3)]
            repaired = np.median(np.stack(neighbours, axis=0), axis=0)
        x[mask] = repaired[mask]
    return np.clip(x * 65535.0 + 0.5, 0, 65535).astype(np.uint16)


def apply_calibration(
    arr: np.ndarray,
    dark: np.ndarray | None,
    flat: np.ndarray | None,
    dark_scale: float = 1.0,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Apply bias subtraction, scaled dark subtraction and flat division."""
    if dark is None and flat is None and bias is None:
        return arr
    x = to_float(arr).astype(np.float32)
    if bias is not None:
        if bias.shape != x.shape:
            raise CalibrationError(
                "Bias frames do not match the star image resolution."
            )
        x -= bias
    if dark is not None:
        if dark.shape != x.shape:
            raise CalibrationError(
                "Dark frames do not match the star image resolution."
            )
        # Scaling a dark also scales its bias pedestal.  That is only correct
        # when the pedestal has already been removed; without a master bias the
        # scale would over-subtract by (scale - 1) * bias, so refuse to scale.
        if bias is not None:
            scale = float(dark_scale)
            d = dark - bias
            if scale != 1.0:
                d *= scale
            x -= d
        else:
            x -= dark
    if flat is not None:
        if flat.shape != x.shape:
            raise CalibrationError(
                "Flat frames do not match the star image resolution."
            )
        x /= np.maximum(flat, 0.05)
    np.clip(x, 0.0, 1.0, out=x)
    x *= 65535.0
    x += 0.5
    np.clip(x, 0.0, 65535.0, out=x)
    return x.astype(np.uint16)