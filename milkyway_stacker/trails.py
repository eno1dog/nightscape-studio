"""Star-trail compositing, gap filling and streak removal.

The compositor follows the StarStaX idea: each frame is reduced into the
accumulator one horizontal tile at a time, so a full ``(n, tile, w, 3)``
stack is never allocated.  ``lighten`` is the classic long-exposure look and
also supports the comet (fading tail) and "keep foreground" options.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

from .align import warp_tile
from .imageops import gaussian_blur, luma, resize, resize_to_max, to_float
from .stars import detect_stars

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]
LogFn = Callable[[str], None]

_TILE_HEIGHT = 384


def _check_cancel(cancel: CancelFn | None):
    if cancel is not None and cancel():
        raise InterruptedError("Stacking cancelled.")


def _report(progress: ProgressFn | None, frac: float, msg: str):
    if progress is not None:
        progress(float(np.clip(frac, 0.0, 1.0)), msg)


def _comet_weights(n: int, tail_percent: float, fade: str) -> np.ndarray:
    """Weight per frame for the comet look (1 = full brightness)."""
    n_tail = max(1.0, float(np.clip(tail_percent, 0.0, 100.0)) / 100.0 * n)
    idx = np.arange(n, dtype=np.float32)
    if fade == "start":
        head = 0.0
    elif fade == "both":
        head = (n - 1) / 2.0
    else:  # "end" (newest frame is the head)
        head = float(n - 1)
    dist = np.abs(idx - head)
    weights = np.exp(-dist / n_tail)
    # keep a faint trace of every frame, but never let the head fade
    weights = np.maximum(weights, 0.02).astype(np.float32)
    weights[int(round(head))] = 1.0
    return weights


def _blend_value(mode: str, tile_sum: np.ndarray, tile_prod: np.ndarray,
                 tile_min: np.ndarray, tile_max: np.ndarray,
                 tile_cnt: np.ndarray, first: np.ndarray | None,
                 n: int) -> np.ndarray:
    if mode == "lighten":
        return tile_max
    if mode == "darken":
        return tile_min
    if mode == "average":
        return tile_sum / np.maximum(tile_cnt, 1.0)[..., None]
    if mode == "add":
        return np.clip(tile_sum, 0.0, 1.0)
    if mode == "multiply":
        return np.clip(tile_prod, 0.0, 1.0)
    if mode == "subtract":
        if first is None:
            return np.zeros_like(tile_sum)
        return np.clip(first, 0.0, 1.0)
    raise ValueError(f"Unknown trail blend mode: {mode}")


def stack_trails(
    arrays: list[np.ndarray],
    settings,
    sky_alpha: np.ndarray | None,
    transforms=None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    log: LogFn | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stack frames into a star trail image.

    Returns ``(float32 RGB image, valid mask, stats)``.  Frames are blended
    tile by tile, one source frame at a time.
    """
    n = len(arrays)
    if n == 0:
        raise ValueError("No images to stack.")

    h, w = arrays[0].shape[:2]
    for i, arr in enumerate(arrays):
        if arr.shape[:2] != (h, w):
            raise ValueError(
                f"Image {i + 1} has a different resolution "
                f"({arr.shape[1]}x{arr.shape[0]} vs {w}x{h})."
            )

    blend = str(getattr(settings, "trail_blend", "lighten"))
    if blend not in ("lighten", "darken", "average", "add", "multiply", "subtract"):
        raise ValueError(f"Unknown trail blend mode: {blend}")
    comet = bool(getattr(settings, "trail_comet", False)) and blend == "lighten"
    fade = str(getattr(settings, "trail_fade", "end"))
    tail = float(getattr(settings, "trail_tail", 25.0))
    align = bool(getattr(settings, "trail_align", False))

    if sky_alpha is None:
        alpha = np.ones((h, w), np.float32)
    else:
        alpha = np.asarray(sky_alpha, np.float32)
        if alpha.ndim == 3:
            alpha = alpha[..., 0]
        if alpha.shape[:2] != (h, w):
            alpha = resize(alpha, w, h)
        alpha = np.clip(alpha, 0.0, 1.0)

    uniform_sky = bool(np.all(alpha > 0.999))
    if not uniform_sky:
        sigma = max(1.0, 0.002 * min(h, w))
        alpha = np.clip(gaussian_blur(alpha, sigma), 0.0, 1.0)

    weights = _comet_weights(n, tail, fade) if comet else None
    use_plain = blend == "lighten" and comet and not uniform_sky

    th = min(_TILE_HEIGHT, h)
    ntiles = int(math.ceil(h / th))
    total = max(1, ntiles * n)
    done = 0

    out = np.zeros((h, w, 3), np.float32)
    valid = np.zeros((h, w), bool)

    for t, y0 in enumerate(range(0, h, th)):
        _check_cancel(cancel)
        hh = min(th, h - y0)
        tile_sum = np.zeros((hh, w, 3), np.float32)
        tile_prod = np.ones((hh, w, 3), np.float32)
        tile_min = np.full((hh, w, 3), np.inf, np.float32)
        tile_max = np.zeros((hh, w, 3), np.float32)
        plain = np.zeros((hh, w, 3), np.float32) if use_plain else None
        tile_cnt = np.zeros((hh, w), np.float32)
        first: np.ndarray | None = None

        for i, arr in enumerate(arrays):
            _check_cancel(cancel)
            al = None
            if align and transforms is not None and i < len(transforms):
                al = transforms[i]
            if al is not None:
                tile, ok = warp_tile(arr, al, 0, y0, w, hh)
            else:
                tile = to_float(arr[y0:y0 + hh, :, :])
                ok = np.ones((hh, w), bool)
            tile = np.clip(tile, 0.0, 1.0).astype(np.float32, copy=False)
            ok = np.asarray(ok, bool)

            if blend == "subtract":
                if first is None:
                    first = tile.copy()
                else:
                    first[ok] -= tile[ok]
            else:
                if blend == "average" or blend == "add":
                    tile_sum += np.where(ok[..., None], tile, 0.0)
                if blend == "multiply":
                    tile_prod *= np.where(ok[..., None], tile, 1.0)
                if blend == "darken":
                    tile_min = np.minimum(tile_min, np.where(ok[..., None], tile, np.inf))
                if blend == "lighten":
                    if comet:
                        weighted = tile * weights[i]
                    else:
                        weighted = tile
                    tile_max = np.maximum(tile_max, np.where(ok[..., None], weighted, 0.0))
                    if plain is not None:
                        plain = np.maximum(plain, np.where(ok[..., None], tile, 0.0))
            tile_cnt += ok
            done += 1
            _report(progress, 0.05 + 0.80 * done / total,
                    f"Building star trails · tile {t + 1}/{ntiles} · "
                    f"frame {i + 1}/{n}")

        blended = _blend_value(blend, tile_sum, tile_prod, tile_min, tile_max,
                               tile_cnt, first, n)
        if blend == "darken":
            blended = np.where(np.isfinite(blended), blended, 0.0)
        if use_plain:
            a = alpha[y0:y0 + hh, ..., None]
            blended = blended * a + plain * (1.0 - a)
        out[y0:y0 + hh] = np.clip(blended, 0.0, 1.0)
        valid[y0:y0 + hh] = tile_cnt > 0

    stats = {
        "method": "trails",
        "blend": blend,
        "frames": n,
        "comet": comet,
        "valid_fraction": float(valid.mean()) if valid.size else 0.0,
        "tile_height": int(th),
    }
    if log is not None:
        log(f"Star trails: {n} frames, blend={blend}, comet={comet}.")
    return out, valid, stats


# ---------------------------------------------------------------------------
# Gap length estimation
# ---------------------------------------------------------------------------
def _small_luma(arr: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    small, scale = resize_to_max(arr, max_dim, area=True)
    return luma(to_float(small)), float(scale)


def estimate_gap_length(
    arrays: list[np.ndarray],
    sky_alpha: np.ndarray | None,
    max_dim: int = 900,
) -> int:
    """Estimate the distance a star moves between two consecutive frames."""
    if arrays is None or len(arrays) < 2:
        return 10
    try:
        lum0, scale = _small_luma(arrays[0], max_dim)
        lum1, _ = _small_luma(arrays[1], max_dim)
        if lum0.size == 0 or lum1.size == 0:
            return 10
        mask = None
        if sky_alpha is not None:
            a = np.asarray(sky_alpha, np.float32)
            if a.ndim == 3:
                a = a[..., 0]
            if a.shape[:2] != lum0.shape[:2]:
                a = resize(a, lum0.shape[1], lum0.shape[0])
            mask = np.clip(a, 0.0, 1.0)
        # detect_stars works on RGB or 2-D grayscale
        stars0 = detect_stars(lum0, mask)
        stars1 = detect_stars(lum1)
    except Exception:
        return 10

    if len(stars0) < 2 or len(stars1) < 2 or cKDTree is None:
        return 10
    tree = cKDTree(stars1[:, :2])
    dist, idx = tree.query(stars0[:, :2], k=1)
    good = np.isfinite(dist) & (idx < len(stars1))
    if int(good.sum()) < 2:
        return 10
    disp = np.linalg.norm(stars0[good, :2] - stars1[idx[good], :2], axis=1)
    med = float(np.median(disp))
    if not np.isfinite(med):
        return 10
    scale = scale if scale > 1e-6 else 1.0
    full = med / scale
    return int(np.clip(int(round(full)), 3, 101))


# ---------------------------------------------------------------------------
# Gap filling
# ---------------------------------------------------------------------------
def _line_kernel(length: int, angle_deg: float) -> np.ndarray:
    """A binary line structuring element of the given length and angle."""
    length = max(3, int(length))
    if length % 2 == 0:
        length += 1
    kernel = np.zeros((length, length), np.uint8)
    c = length // 2
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    p1 = (int(round(c - dx * c)), int(round(c - dy * c)))
    p2 = (int(round(c + dx * c)), int(round(c + dy * c)))
    cv2.line(kernel, p1, p2, 1, 1)
    if kernel.sum() == 0:  # pragma: no cover - defensive
        kernel[c, c] = 1
    return kernel


def fill_gaps(
    img: np.ndarray,
    sky_alpha: np.ndarray,
    gap_length: int,
    sensitivity: float,
    amount: float,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Close dark gaps between successive star positions along a trail.

    Returns ``(filled_float32_image, trail_mask_uint8)``.  Only the sky region
    is touched; the foreground is copied unchanged.
    """
    x = np.asarray(img, np.float32)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=2)
    h, w = x.shape[:2]
    trail_full = np.zeros((h, w), np.uint8)

    amount = float(np.clip(amount, 0.0, 100.0))
    if amount <= 0.0 or h == 0 or w == 0:
        return x.copy(), trail_full

    alpha = np.asarray(sky_alpha, np.float32)
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    if alpha.shape[:2] != (h, w):
        alpha = resize(alpha, w, h)
    alpha = np.clip(alpha, 0.0, 1.0)
    sky = alpha > 0.25
    if not sky.any() or cv2 is None:
        return x.copy(), trail_full

    # Work in the sky bounding box (plus the kernel radius) for speed.
    ys, xs = np.nonzero(sky)
    pad = int(max(8, gap_length)) + 4
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)

    sub = np.clip(x[y0:y1, x0:x1], 0.0, 1.0)
    sub_sky = sky[y0:y1, x0:x1]
    if not sub_sky.any() or sub.shape[0] < 3 or sub.shape[1] < 3:
        return x.copy(), trail_full

    _check_cancel(cancel)
    _report(progress, 0.05, "Analysing trail gaps…")

    lum = luma(sub)
    sigma = max(1.5, float(gap_length) * 0.6)
    highpass = lum - gaussian_blur(lum, sigma)
    vals = highpass[sub_sky]
    if vals.size == 0:
        return x.copy(), trail_full

    sens = float(np.clip(sensitivity, 0.0, 100.0))
    pct = 98.0 + (99.95 - 98.0) * sens / 100.0
    threshold = max(float(np.percentile(vals, pct)), 0.001)
    trail = (highpass > threshold) & sub_sky
    trail_u8 = (trail.astype(np.uint8) * 255)
    trail_full[y0:y1, x0:x1] = trail_u8
    if not trail.any():
        return x.copy(), trail_full

    # Closing with line elements along many orientations bridges the gaps
    # between successive star positions without broadening the trail much.
    klen = int(max(3, round(float(gap_length))))
    closed_union = np.zeros_like(trail_u8)
    angles = np.linspace(0.0, 180.0, 16, endpoint=False)
    for k, angle in enumerate(angles):
        _check_cancel(cancel)
        kernel = _line_kernel(klen, float(angle))
        closed = cv2.morphologyEx(trail_u8, cv2.MORPH_CLOSE, kernel)
        closed_union = cv2.bitwise_or(closed_union, closed)
        _report(progress, 0.10 + 0.50 * (k + 1) / len(angles),
                "Finding gaps along the trails…")

    gaps = (closed_union > 0) & ~trail & sub_sky & (highpass <= threshold)
    if not gaps.any():
        _report(progress, 0.95, "No trail gaps found.")
        return x.copy(), trail_full

    _check_cancel(cancel)
    _report(progress, 0.70, "Filling trail gaps…")

    # Normalised convolution: spread the colour of nearby trail pixels into
    # the gap (an interpolation from the nearest trail pixels).
    weight = trail.astype(np.float32)
    sig_fill = max(1.0, float(gap_length) * 0.55)
    num = gaussian_blur(sub * weight[..., None], sig_fill)
    den = gaussian_blur(weight, sig_fill)
    fill = num / np.maximum(den, 1e-6)[..., None]

    gap_w = np.clip(gaussian_blur(gaps.astype(np.float32), 1.0), 0.0, 1.0)
    gap_w = gap_w * (amount / 100.0)
    gap_w = np.clip(gap_w, 0.0, 1.0)[..., None]
    filled_sub = np.clip(sub * (1.0 - gap_w) + fill * gap_w, 0.0, 1.0)

    filled = x.copy()
    filled[y0:y1, x0:x1] = filled_sub
    _report(progress, 0.90, "Trail gaps filled.")
    return filled, trail_full


# ---------------------------------------------------------------------------
# Streak removal (airplanes / satellites painted by the user)
# ---------------------------------------------------------------------------
def _temporal_indices(n: int, i: int, count: int = 9) -> list[int]:
    idx = np.unique(np.linspace(0, n - 1, count).round().astype(int))
    return [int(j) for j in idx if j != i]


def remove_streaks(
    arrays: list[np.ndarray],
    stroke_mask: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> int:
    """Remove painted airplane/satellite streaks in place.

    Uses the temporal median of the other frames so static star trails are
    preserved.  Returns the number of frames that were changed.
    """
    n = len(arrays)
    if n == 0 or stroke_mask is None:
        return 0
    h, w = arrays[0].shape[:2]

    mask = np.asarray(stroke_mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape[:2] != (h, w):
        if cv2 is None:
            return 0
        mask = cv2.resize(mask.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST)
    stroke = mask != 0
    if not stroke.any() or cv2 is None:
        return 0

    ys, xs = np.nonzero(stroke)
    pad = 8
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    stroke_c = stroke[y0:y1, x0:x1]

    changed = 0
    for i in range(n):
        _check_cancel(cancel)
        others = _temporal_indices(n, i)
        if others:
            tiles = np.stack([to_float(arrays[j][y0:y1, x0:x1]) for j in others])
            median = np.median(tiles, axis=0)
            frame = to_float(arrays[i][y0:y1, x0:x1])
            residual = luma(frame - median)
            med = float(np.median(residual))
            mad = float(np.median(np.abs(residual - med)))
            threshold = max(0.012, 4.0 * mad)
            candidate = (residual > threshold) & stroke_c

            if candidate.any():
                labels_n, labels, stats, _ = cv2.connectedComponentsWithStats(
                    candidate.astype(np.uint8), connectivity=8)
                keep = np.zeros(candidate.shape, bool)
                for lab in range(1, labels_n):
                    area = int(stats[lab, cv2.CC_STAT_AREA])
                    wdt = int(stats[lab, cv2.CC_STAT_WIDTH])
                    hgt = int(stats[lab, cv2.CC_STAT_HEIGHT])
                    if area >= 12 and max(wdt, hgt) >= 15:
                        keep |= labels == lab
                if keep.any():
                    keep = cv2.dilate(keep.astype(np.uint8),
                                      np.ones((3, 3), np.uint8),
                                      iterations=1).astype(bool)
                    keep &= stroke_c
                    if keep.any():
                        target = arrays[i][y0:y1, x0:x1]
                        if target.dtype == np.uint16:
                            values = np.clip(median * 65535.0 + 0.5,
                                             0, 65535).astype(np.uint16)
                        elif target.dtype == np.uint8:
                            values = np.clip(median * 255.0 + 0.5,
                                             0, 255).astype(np.uint8)
                        else:
                            values = median.astype(target.dtype, copy=False)
                        target[keep] = values[keep]
                        changed += 1
        _report(progress, 0.05 + 0.90 * (i + 1) / n,
                f"Removing streaks · frame {i + 1}/{n}")

    return changed
