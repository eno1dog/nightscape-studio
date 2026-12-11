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


def comet_weights(n: int, tail_percent: float, fade: str) -> np.ndarray:
    """Weight per frame for the comet look (1 = full brightness).

    Shared by the still stack and the movie export so both keep the same faint
    trace of every frame (never below 0.02) and agree on where the head is.
    """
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

    Required order of operations is segmentation -> per-frame streak removal
    -> comet weighting -> gap filling.  This blender owns only the comet
    weighting; callers must run streak removal first and ``fill_gaps`` last so
    gaps are measured on the comet-weighted result.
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
    # A caller-supplied mask must never turn the stack into NaN: treat a
    # missing mask value as full sky.
    alpha = np.nan_to_num(alpha, nan=1.0, posinf=1.0, neginf=0.0)

    uniform_sky = bool(np.all(alpha > 0.999))
    if not uniform_sky:
        sigma = max(1.0, 0.002 * min(h, w))
        alpha = np.clip(gaussian_blur(alpha, sigma), 0.0, 1.0)

    weights = comet_weights(n, tail, fade) if comet else None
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
            if tile.dtype == np.float32 and tile.base is None:
                # Freshly owned float32 (the usual uint16 -> float path):
                # clamp in place instead of allocating a second 60 MP tile.
                np.clip(tile, 0.0, 1.0, out=tile)
            else:
                tile = np.clip(tile, 0.0, 1.0).astype(np.float32, copy=False)
            ok = np.asarray(ok, bool)

            if blend == "subtract":
                if first is None:
                    first = tile.copy()
                else:
                    first[ok] -= tile[ok]
            else:
                # ``np.maximum(..., out=..., where=ok)`` leaves invalid pixels
                # untouched, which is what the old ``np.where(ok, tile, 0/1/inf)``
                # round trip achieved -- without materialising a second tile.
                if blend == "average" or blend == "add":
                    np.add(tile_sum, tile, out=tile_sum, where=ok[..., None])
                if blend == "multiply":
                    np.multiply(tile_prod, tile, out=tile_prod, where=ok[..., None])
                if blend == "darken":
                    np.minimum(tile_min, tile, out=tile_min, where=ok[..., None])
                if blend == "lighten":
                    if comet:
                        weighted = tile * weights[i]
                    else:
                        weighted = tile
                    np.maximum(tile_max, weighted, out=tile_max, where=ok[..., None])
                    if plain is not None:
                        np.maximum(plain, tile, out=plain, where=ok[..., None])
            tile_cnt += ok
            done += 1
            _report(progress, 0.05 + 0.80 * done / total,
                    f"Building star trails · tile {t + 1}/{ntiles} · "
                    f"frame {i + 1}/{n}")

        blended = _blend_value(blend, tile_sum, tile_prod, tile_min, tile_max,
                               tile_cnt, first, n)
        if blend == "darken":
            blended = np.where(np.isfinite(blended), blended, 0.0)
        if blend == "multiply":
            # ``tile_prod`` starts at the neutral 1.0, so a pixel that no frame
            # ever covered (the invalid border of a warped frame) would stay
            # white.  ``tile_cnt`` counts the frames that reached the pixel;
            # write black there like every other blend mode instead.
            blended = np.where((tile_cnt > 0)[..., None], blended, 0.0)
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
def _max_luma(arr: np.ndarray) -> np.ndarray:
    """Brightest channel per pixel (the trail signal used by StarStaX)."""
    if arr.ndim == 2:
        return arr.astype(np.float32, copy=False)
    return np.max(arr, axis=2)


def _gradients(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    smooth = gaussian_blur(lum.astype(np.float32), 2.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy


def _tensor(gx: np.ndarray, gy: np.ndarray, sigma: float
            ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Structure tensor and its orientation/coherence fields."""
    sigma = float(max(2.0, sigma))
    Jxx = gaussian_blur(gx * gx, sigma)
    Jyy = gaussian_blur(gy * gy, sigma)
    Jxy = gaussian_blur(gx * gy, sigma)
    # theta is the direction of steepest change (across the trail).
    theta = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy ** 2) / (Jxx + Jyy + 1e-6)
    return theta, np.clip(coh, 0.0, 1.0), (Jxx, Jyy, Jxy)


def _clean_trail_mask(trail: np.ndarray, min_area: int = 16) -> np.ndarray:
    """Drop isolated noise blobs but keep every real trail component."""
    labels_n, labels, stats, _ = cv2.connectedComponentsWithStats(
        trail.astype(np.uint8), connectivity=8)
    if labels_n <= 1:
        return trail
    lut = np.zeros(labels_n, bool)
    lut[1:] = stats[1:, cv2.CC_STAT_AREA] >= int(min_area)
    return lut[labels]


def _dominant_direction(theta: np.ndarray, coh: np.ndarray,
                        trail: np.ndarray) -> float:
    """Direction (mod pi) of the strongest trail structure."""
    if not trail.any():
        return 0.0
    weight = coh[trail]
    if weight.size < 8 or float(weight.sum()) <= 1e-8:
        return 0.0
    ang = 2.0 * theta[trail]
    s = float(np.sum(weight * np.sin(ang)))
    c = float(np.sum(weight * np.cos(ang)))
    if abs(s) + abs(c) < 1e-8:
        return 0.0
    return 0.5 * math.atan2(s, c) + 0.5 * math.pi


def _rotation_matrix(angle: float, h: int, w: int
                     ) -> tuple[np.ndarray, int, int]:
    """Affine map that turns ``angle`` into the +x axis of a padded canvas."""
    c, s = math.cos(angle), math.sin(angle)
    corners = np.array([[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]], np.float32)
    rot = corners @ np.array([[c, s], [-s, c]], np.float32).T
    mn = rot.min(axis=0)
    mx = rot.max(axis=0)
    rw = int(math.ceil(float(mx[0] - mn[0]))) + 3
    rh = int(math.ceil(float(mx[1] - mn[1]))) + 3
    M = np.array(
        [[c, s, -float(mn[0]) + 1.5], [-s, c, -float(mn[1]) + 1.5]],
        np.float32,
    )
    return M, rw, rh


def _rotated_mask(trail_u8: np.ndarray, angle: float
                  ) -> tuple[np.ndarray, np.ndarray, int, int]:
    h, w = trail_u8.shape[:2]
    M, rw, rh = _rotation_matrix(angle, h, w)
    warped = cv2.warpAffine(trail_u8, M, (rw, rh),
                            flags=cv2.INTER_LINEAR, borderValue=0)
    return warped >= 128, M, rw, rh


def _distance_chunks(mask: np.ndarray, gap_length: int, chunk: int = 512):
    """Yield row blocks with distance to the nearest mask pixel left/right.

    Each row of the rotated mask is one search line.  ``dl``/``dr`` are zero
    where no trail pixel was found within ``gap_length`` on that side.
    """
    rh, rw = mask.shape
    idx = np.arange(rw, dtype=np.int32)
    for y0 in range(0, rh, chunk):
        y1 = min(rh, y0 + chunk)
        b = mask[y0:y1]
        left = np.maximum.accumulate(np.where(b, idx, -1), axis=1)
        right = np.minimum.accumulate(
            np.where(b, idx, rw)[:, ::-1], axis=1)[:, ::-1]
        dl = idx - left
        dr = right - idx
        dl = np.where((dl > 0) & (dl <= gap_length), dl, 0).astype(np.int32)
        dr = np.where((dr > 0) & (dr <= gap_length), dr, 0).astype(np.int32)
        yield y0, b, dl, dr


def _inverse_map(Minv: np.ndarray, qx: np.ndarray, qy: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    ox = Minv[0, 0] * qx + Minv[0, 1] * qy + Minv[0, 2]
    oy = Minv[1, 0] * qx + Minv[1, 1] * qy + Minv[1, 2]
    return ox, oy


def _sample_bilinear(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample ``arr`` at float coordinates with clamped bilinear weights."""
    h, w = arr.shape[:2]
    x = np.clip(np.asarray(x, np.float64), 0.0, w - 1.0)
    y = np.clip(np.asarray(y, np.float64), 0.0, h - 1.0)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    if arr.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    top = arr[y0, x0] + (arr[y0, x1] - arr[y0, x0]) * fx
    bottom = arr[y1, x0] + (arr[y1, x1] - arr[y1, x0]) * fx
    return (top + (bottom - top) * fy).astype(np.float32)


def _auto_gap_length(mask: np.ndarray, fallback: int,
                     cancel: CancelFn | None = None) -> int:
    """Typical short gap along the dominant direction (5..101 px)."""
    hist = np.zeros(203, np.int64)
    for _y0, b, dl, dr in _distance_chunks(mask, 101):
        _check_cancel(cancel)
        valid = (~b) & (dl > 0) & (dr > 0)
        if valid.any():
            total = (dl + dr)[valid]
            hist += np.bincount(total.ravel(), minlength=203)
    short = hist[:26]
    total = int(short.sum())
    if total >= 4:
        cdf = np.cumsum(short)
        gap = float(np.searchsorted(cdf, 0.75 * total))
    elif int(hist.sum()) > 0:
        cdf = np.cumsum(hist)
        gap = float(np.searchsorted(cdf, 0.05 * int(hist.sum())))
    else:
        gap = float(fallback)
    return int(np.clip(round(gap), 5, 101))


def _accumulate_direction(acc: np.ndarray, accw: np.ndarray, sub: np.ndarray,
                          sky: np.ndarray, trail_u8: np.ndarray, angle: float,
                          gap_length: int, tangent: np.ndarray,
                          coh: np.ndarray, cancel: CancelFn | None,
                          hole_ratio: float = 0.25,
                          hole_floor: float = 0.004) -> None:
    """Add one direction's nearest-trail interpolation to the accumulators."""
    mask, M, _rw, _rh = _rotated_mask(trail_u8, angle)
    if not mask.any():
        return
    # Favour directions aligned with the local tangent and coherent texture.
    gate = np.clip(1.5 * coh, 0.0, 1.0) * np.abs(np.cos(angle - tangent)) ** 6
    gate = np.where(sky, gate, 0.0).astype(np.float32)
    if float(gate.max()) < 0.02:
        return
    Minv = cv2.invertAffineTransform(M)
    h, w = sub.shape[:2]
    max_gap = int(gap_length) + 6
    for y0, b, dl, dr in _distance_chunks(mask, int(gap_length)):
        _check_cancel(cancel)
        total = dl + dr
        # Both sides must hit and the hole must be a real gap, but not so wide
        # that we bridge unrelated trails.
        valid = ((~b) & (dl > 0) & (dr > 0)
                 & (total >= 3) & (total <= max_gap))
        if not valid.any():
            continue
        cy0, cx = np.nonzero(valid)
        cy = cy0 + y0
        dlv = dl[cy0, cx]
        drv = dr[cy0, cx]
        lx, ly = _inverse_map(Minv, cx - dlv, cy)
        rx, ry = _inverse_map(Minv, cx + drv, cy)
        px, py = _inverse_map(Minv, cx, cy)
        iy = np.clip(np.round(py).astype(np.int32), 0, h - 1)
        ix = np.clip(np.round(px).astype(np.int32), 0, w - 1)
        wgt = gate[iy, ix]
        keep = wgt > 0.02
        if not keep.any():
            continue
        iy, ix, wgt = iy[keep], ix[keep], wgt[keep]
        lc = _sample_bilinear(sub, lx[keep], ly[keep])
        rc = _sample_bilinear(sub, rx[keep], ry[keep])
        d1 = dlv[keep].astype(np.float32)[:, None]
        d2 = drv[keep].astype(np.float32)[:, None]
        # Both ends must belong to the same trail: a star does not change
        # colour across a two-second gap, so mismatched ends mean the search
        # reached a *neighbouring* trail and bridging there would smear a
        # bright blob between unrelated arcs.  The hole must also be darker
        # than both ends, otherwise there was no gap to fill.
        level = 0.5 * (lc + rc)
        agree = np.all(np.abs(lc - rc) <= 0.30 * level + 0.01, axis=1)
        # Bilinear at the exact mapped position: rounding to the nearest pixel
        # landed half a pixel off a one-pixel trail and sampled the gap's
        # background instead, which made the dark test fail and left gaps
        # unfilled depending on the trail's angle.
        hole = _sample_bilinear(sub, px[keep], py[keep])
        # A real dash is a hole in a trail: it is *much* darker than both ends.
        # A gap that is only slightly darker is the lit sky between two
        # neighbouring arcs, and bridging there draws a veil of thin filaments
        # across the field (very visible near the celestial pole, where the
        # arcs crowd together).
        dark = np.all(
            hole <= np.minimum(lc, rc) * hole_ratio + hole_floor, axis=1)
        same = agree & dark
        if not same.any():
            continue
        iy, ix, wgt = iy[same], ix[same], wgt[same]
        lc, rc = lc[same], rc[same]
        d1, d2 = d1[same], d2[same]
        # Linear interpolation from the left/right trail pixels.
        color = (d2 * lc + d1 * rc) / np.maximum(d1 + d2, 1e-6)
        flat = iy * w + ix
        np.add.at(acc.reshape(-1, 3), flat, color * wgt[:, None])
        np.add.at(accw.reshape(-1), flat, wgt)


def fill_gaps(
    stack: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    gap_length: int = 21,
    sensitivity: float = 50.0,
    amount: float = 100.0,
    auto: bool = True,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    *,
    hole_ratio: float = 0.25,
    hole_floor: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """Close dark gaps between successive star positions along a trail.

    The trail mask is max-channel luminance above a percentile of the sky
    (``sensitivity``: 0 -> 0th percentile, 50 -> ~50th, 100 -> 99.9th).  A
    structure tensor gives the local trail tangent; pixels are filled only
    along that tangent, by linear interpolation between the nearest trail
    pixels on both sides, never across the trail.  Values are only raised, so
    completed trails cannot dim.

    With ``auto=True`` and ``gap_length`` at its default (21), the gap size is
    estimated from the typical short gap along the dominant direction (clamped
    to 5..101 px); every other value -- auto-detected or set by hand -- is
    clamped to 3..101 px.  ``amount`` blends the filled image with the unfilled
    stack.  Returns ``(filled_float32_image, trail_mask_uint8)``; the
    foreground outside ``sky_alpha`` is unchanged.
    """
    if cv2 is None:
        x = to_float(np.asarray(stack))
        if x.ndim == 2:
            x = np.repeat(x[..., None], 3, axis=2)
        return x.copy(), np.zeros(x.shape[:2], np.uint8)

    x = to_float(np.asarray(stack))
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=2)
    x = np.clip(x.astype(np.float32, copy=False), 0.0, 1.0)
    h, w = x.shape[:2]
    trail_full = np.zeros((h, w), np.uint8)

    amount = float(np.clip(amount, 0.0, 100.0))
    if amount <= 0.0 or h == 0 or w == 0:
        return x.copy(), trail_full

    if sky_alpha is None:
        alpha = np.ones((h, w), np.float32)
    else:
        alpha = np.asarray(sky_alpha, np.float32)
        if alpha.ndim == 3:
            alpha = alpha[..., 0]
        if alpha.shape[:2] != (h, w):
            alpha = resize(alpha, w, h)
        alpha = np.clip(alpha, 0.0, 1.0)
    sky = alpha > 0.25
    if not sky.any():
        return x.copy(), trail_full

    # Work in the sky bounding box (plus room for the directional search).
    ys, xs = np.nonzero(sky)
    fallback = int(gap_length) if gap_length else 21
    pad = int(max(8, fallback)) + 8
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    sub = np.ascontiguousarray(x[y0:y1, x0:x1])
    sub_sky = sky[y0:y1, x0:x1]
    if not sub_sky.any() or sub.shape[0] < 3 or sub.shape[1] < 3:
        return x.copy(), trail_full

    _check_cancel(cancel)
    _report(progress, 0.05, "Analysing trail gaps…")

    lum = _max_luma(sub)
    vals = lum[sub_sky]
    if vals.size == 0:
        return x.copy(), trail_full
    sens = float(np.clip(sensitivity, 0.0, 100.0))
    pct = 0.999 * sens
    threshold = float(np.percentile(vals, pct))
    trail = (lum > threshold) & sub_sky
    n_sky = max(1, int(sub_sky.sum()))
    # A median threshold can mark half a noisy sky as "trail", and a strict
    # percentile is no better: in a dense field of long exposures the 95th
    # percentile sits on the saturated value and marks nothing at all, which
    # silently disabled gap filling.  Split sky from trail with Otsu instead
    # (it is data driven, cannot come out empty in a real field) while still
    # respecting the sensitivity slider as a lower bound.
    if trail.sum() > 0.35 * n_sky:
        u8 = (np.clip(vals, 0.0, 1.0) * 255.0).astype(np.uint8).reshape(-1, 1)
        cut, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        threshold = max(threshold, (float(cut) + 0.5) / 255.0)
        trail = (lum > threshold) & sub_sky
        if trail.sum() > 0.6 * n_sky:
            # Even Otsu split the sky: the field is mostly noise, so only keep
            # the brightest speckle and let the area filter drop the rest.
            threshold = float(np.percentile(vals, 90.0))
            trail = (lum > threshold) & sub_sky
    trail = _clean_trail_mask(trail)
    trail_u8 = (trail.astype(np.uint8) * 255)
    trail_full[y0:y1, x0:x1] = trail_u8
    if not trail.any():
        return x.copy(), trail_full

    _check_cancel(cancel)
    _report(progress, 0.12, "Measuring trail direction…")
    gx, gy = _gradients(lum)
    theta0, coh0, _ = _tensor(gx, gy, 2.0)
    dominant = _dominant_direction(theta0, coh0, trail)

    measure = auto and (gap_length is None or int(gap_length) == 21)
    if measure:
        rotated, _M, _rw, _rh = _rotated_mask(trail_u8, dominant)
        gap_length = _auto_gap_length(rotated, fallback, cancel)
    else:
        gap_length = int(np.clip(round(float(fallback)), 3, 101))
    _report(progress, 0.20, f"Bridging gaps up to {gap_length}px…")

    # A wider tensor smooths orientation across the gap itself; otherwise the
    # two trail endpoints can produce a spurious perpendicular orientation.
    sigma = max(2.0, min(14.0, 0.70 * float(gap_length)))
    theta, coh, _ = _tensor(gx, gy, sigma)
    tangent = theta + 0.5 * math.pi

    acc = np.zeros((sub.shape[0], sub.shape[1], 3), np.float32)
    accw = np.zeros(sub.shape[:2], np.float32)
    # Local trail density decides how long a bridge may be.  In an open sky a
    # dropped frame leaves a long hole and a long bridge is correct; in a dense
    # field the same bridge would join two neighbouring arcs and paint a veil
    # of thin filaments (worst near the celestial pole, where every arc is
    # parallel to its neighbour).
    angles = np.linspace(0.0, math.pi, 16, endpoint=False)
    for k, angle in enumerate(angles):
        _check_cancel(cancel)
        _accumulate_direction(acc, accw, sub, sub_sky, trail_u8, float(angle),
                              gap_length, tangent, coh, cancel,
                              hole_ratio, hole_floor)
        _report(progress, 0.20 + 0.65 * (k + 1) / len(angles),
                "Bridging gaps along the trails…")

    _check_cancel(cancel)
    _report(progress, 0.90, "Completing trail gaps…")
    color = acc / np.maximum(accw, 1e-6)[..., None]
    blend = np.clip(accw, 0.0, 1.0) * (amount / 100.0)
    blend = np.clip(blend, 0.0, 1.0)[..., None]
    filled_sub = sub * (1.0 - blend) + color * blend
    filled_sub = np.maximum(filled_sub, sub)  # trails must never dim
    filled_sub = np.where(sub_sky[..., None], filled_sub, sub)
    filled_sub = np.clip(filled_sub, 0.0, 1.0).astype(np.float32)

    out = x.copy()
    out[y0:y1, x0:x1] = filled_sub
    _report(progress, 0.95, "Trail gaps filled.")
    return out, trail_full


# ---------------------------------------------------------------------------
# Streak removal (airplanes / satellites painted by the user)
# ---------------------------------------------------------------------------
def _temporal_indices(n: int, i: int, count: int = 9) -> list[int]:
    idx = np.unique(np.linspace(0, n - 1, count).round().astype(int))
    return [int(j) for j in idx if j != i]


def _neighbour_indices(n: int, i: int, count: int = 7) -> list[int]:
    """The nearest ``count`` frames around ``i``, excluding ``i`` itself."""
    count = min(max(1, int(count)), max(0, n - 1))
    if count <= 0:
        return []
    idx = [j for j in range(n) if j != i]
    idx.sort(key=lambda j: (abs(j - i), j))
    return sorted(idx[:count])


def _normalise_roi(roi, h: int, w: int) -> np.ndarray:
    """Accept a boolean mask, an image-sized array or ``(y0, y1, x0, x1)``."""
    if roi is None:
        return np.ones((h, w), bool)
    is_box = isinstance(roi, (tuple, list)) and len(roi) == 4
    if isinstance(roi, np.ndarray) and roi.ndim == 1 and roi.size == 4:
        is_box = True
    if is_box:
        y0, y1, x0, x1 = [int(v) for v in roi]
        y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
        x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
        mask = np.zeros((h, w), bool)
        mask[y0:y1, x0:x1] = True
        return mask
    mask = np.asarray(roi)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape[:2] != (h, w):
        if cv2 is None:
            return np.ones((h, w), bool)
        mask = cv2.resize(mask.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST)
    return mask != 0


def _values_for_dtype(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype == np.uint16:
        return np.clip(values * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    if dtype == np.uint8:
        return np.clip(values * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return values.astype(dtype, copy=False)


def _streak_mask(frame: np.ndarray, median: np.ndarray, roi: np.ndarray,
                 k: float, min_length: int, max_width: float) -> np.ndarray:
    """Pixels of one frame that are new, thin and long inside ``roi``."""
    residual = np.max(frame - median, axis=2)
    vals = residual[roi]
    if vals.size == 0:
        return np.zeros(roi.shape, bool)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma < 1e-5:
        sigma = float(np.std(vals))
    threshold = max(float(k) * max(sigma, 1e-5), 1e-3)
    candidate = (residual > threshold) & roi
    if not candidate.any():
        return np.zeros(roi.shape, bool)

    contours, _ = cv2.findContours(candidate.astype(np.uint8),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    keep_u8 = np.zeros(roi.shape, np.uint8)
    for contour in contours:
        # Do not gate on cv2.contourArea: a one-pixel-wide contour has exactly
        # zero area, so the area test silently discarded every faint satellite
        # track.  Length/thickness/aspect below already reject noise blobs.
        width, height = cv2.minAreaRect(contour)[1]
        length = max(width, height)
        thickness = min(width, height)
        if length < float(min_length):
            continue
        if thickness > float(max_width):
            continue
        if length / max(thickness, 0.5) < 5.0:
            continue
        cv2.drawContours(keep_u8, [contour], -1, 1, thickness=-1)
    if not keep_u8.any():
        return keep_u8.astype(bool)
    keep = cv2.dilate(keep_u8, np.ones((3, 3), np.uint8),
                      iterations=1).astype(bool)
    return keep & roi


def remove_streaks_frames(
    arrays: list[np.ndarray],
    roi: np.ndarray | tuple | None = None,
    k: float = 6.0,
    min_length: int = 50,
    max_width: float = 4.0,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    *,
    replace: bool = True,
) -> list[np.ndarray]:
    """Find and remove thin satellite/airplane lines frame by frame.

    Each frame is compared with the temporal median of its nearest neighbours;
    bright thin components inside ``roi`` are replaced with that median.  The
    final stack is never inpainted.  Arrays are modified in place and a
    boolean replacement mask is returned for every frame.  With
    ``replace=False`` the masks are returned and the arrays are left untouched,
    which lets callers detect on a small copy and apply the result at full
    resolution.
    """
    n = len(arrays)
    if n < 2:
        return [np.zeros(arrays[i].shape[:2], bool) for i in range(n)]
    h, w = arrays[0].shape[:2]
    roi_mask = _normalise_roi(roi, h, w)
    masks = [np.zeros((h, w), bool) for _ in range(n)]
    if not roi_mask.any() or cv2 is None:
        return masks

    tile = min(_TILE_HEIGHT, h)
    action = "Removing" if replace else "Finding"
    for i in range(n):
        others = _neighbour_indices(n, i, 7)
        if not others:
            continue
        keep_full = np.zeros((h, w), bool)
        for y0 in range(0, h, tile):
            _check_cancel(cancel)
            y1 = min(h, y0 + tile)
            frame = to_float(arrays[i][y0:y1])
            sample = np.stack(
                [to_float(arrays[j][y0:y1]) for j in others], axis=0)
            median = np.median(sample, axis=0).astype(np.float32, copy=False)
            keep = _streak_mask(frame, median, roi_mask[y0:y1],
                                k, min_length, max_width)
            if not keep.any():
                continue
            if replace:
                target = arrays[i][y0:y1]
                values = _values_for_dtype(median, target.dtype)
                target[keep] = values[keep]
            keep_full[y0:y1] |= keep
        masks[i] = keep_full
        _report(progress, 0.05 + 0.90 * (i + 1) / n,
                f"{action} streaks · frame {i + 1}/{n}")
    return masks


def detect_streaks(
    arrays: list[np.ndarray],
    roi: np.ndarray | tuple | None = None,
    max_dim: int = 1600,
    k: float = 6.0,
    min_length: int = 50,
    max_width: float = 10.0,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> list[np.ndarray]:
    """Return full-resolution masks of thin transient lines in each frame.

    Detection runs on a copy no larger than ``max_dim``: a satellite track is
    only a few pixels wide at 22–60 MP, but the evidence that separates it
    from the repeated sky is a long, thin, one-frame feature, which survives
    the reduction.  The seven-frame median is therefore cheap while the mask
    is mapped back and applied at the original resolution.

    ``max_width`` is measured at the detection scale; the default of 10 px
    accepts a track that merged with a moving-star residual without turning
    into a cloud edge.
    """
    n = len(arrays)
    if n < 2 or cv2 is None:
        height, width = (arrays[0].shape[:2] if arrays else (1, 1))
        return [np.zeros((height, width), bool) for _ in range(n)]
    h, w = arrays[0].shape[:2]
    limit = max(64, int(max_dim))
    long_side = max(h, w)
    if long_side <= limit:
        small = arrays
        sh, sw = h, w
    else:
        scale = long_side / float(limit)
        sw = max(2, int(round(w / scale)))
        sh = max(2, int(round(h / scale)))
        small = [resize(array, sw, sh, area=True) for array in arrays]

    small_roi = _normalise_roi(roi, h, w)
    if (sh, sw) != (h, w):
        small_roi = cv2.resize(
            small_roi.astype(np.uint8), (sw, sh),
            interpolation=cv2.INTER_NEAREST) != 0
    small_masks = remove_streaks_frames(
        small, roi=small_roi, k=k, min_length=min_length,
        max_width=max_width, progress=progress, cancel=cancel, replace=False,
    )
    if (sh, sw) == (h, w):
        return small_masks

    kernel = np.ones((3, 3), np.uint8)
    masks: list[np.ndarray] = []
    for mask in small_masks:
        if not mask.any():
            masks.append(np.zeros((h, w), bool))
            continue
        grown = cv2.resize(mask.astype(np.uint8), (w, h),
                           interpolation=cv2.INTER_NEAREST)
        grown = cv2.dilate(grown, kernel, iterations=1).astype(bool)
        masks.append(grown)
    return masks


def replace_streaks(
    arrays: list[np.ndarray],
    masks: list[np.ndarray],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    pad: int = 8,
) -> int:
    """Replace masked pixels with the temporal median of nearby frames.

    Only the bands and columns that a mask actually touches are read, so a
    diagonal track does not force seven full frames into memory.  Returns the
    number of frames changed.
    """
    n = len(arrays)
    if n < 2 or not masks or cv2 is None:
        return 0
    h, w = arrays[0].shape[:2]
    tile = min(_TILE_HEIGHT, h)
    changed = 0
    for i in range(n):
        if i >= len(masks):
            break
        mask = np.asarray(masks[i])
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h),
                              interpolation=cv2.INTER_NEAREST) != 0
        else:
            mask = mask != 0
        if not mask.any():
            continue
        others = _neighbour_indices(n, i, 7)
        if not others:
            continue
        changed += 1
        for y0 in range(0, h, tile):
            _check_cancel(cancel)
            y1 = min(h, y0 + tile)
            band = mask[y0:y1]
            rows = np.flatnonzero(band.any(axis=1))
            if rows.size == 0:
                continue
            cols = np.flatnonzero(band.any(axis=0))
            ry0 = max(0, y0 + int(rows[0]) - pad)
            ry1 = min(h, y0 + int(rows[-1]) + 1 + pad)
            cx0 = max(0, int(cols[0]) - pad)
            cx1 = min(w, int(cols[-1]) + 1 + pad)
            sample = np.stack(
                [to_float(arrays[j][ry0:ry1, cx0:cx1]) for j in others],
                axis=0,
            )
            median = np.median(sample, axis=0).astype(np.float32, copy=False)
            target = arrays[i][ry0:ry1, cx0:cx1]
            values = _values_for_dtype(median, target.dtype)
            sub = mask[ry0:ry1, cx0:cx1]
            target[sub] = values[sub]
        _report(progress, 0.05 + 0.90 * (i + 1) / n,
                f"Removing satellite trails · frame {i + 1}/{n}")
    return changed


def remove_streaks_auto(
    arrays: list[np.ndarray],
    roi: np.ndarray | tuple | None = None,
    max_dim: int = 1600,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> tuple[int, list[np.ndarray]]:
    """Detect and replace thin transients; returns ``(frames changed, masks)``."""
    masks = detect_streaks(
        arrays, roi=roi, max_dim=max_dim, progress=progress, cancel=cancel,
    )
    changed = replace_streaks(
        arrays, masks, progress=progress, cancel=cancel,
    )
    return changed, masks


def remove_streaks(
    arrays: list[np.ndarray],
    stroke_mask: np.ndarray | None = None,
    sky_alpha: np.ndarray | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    *,
    transforms=None,
    roi: np.ndarray | tuple | None = None,
    k: float = 6.0,
    min_length: int = 50,
    max_width: float = 4.0,
) -> int:
    """Remove airplane/satellite streaks in place.

    With ``roi`` the per-frame detector (:func:`remove_streaks_frames`) is
    used: only thin, long components that are new in a frame are replaced by
    the temporal median.  Otherwise the legacy painted ``stroke_mask`` path is
    kept.  Returns the number of frames that were changed.
    """
    if roi is not None:
        masks = remove_streaks_frames(
            arrays, roi=roi, k=k, min_length=min_length, max_width=max_width,
            progress=progress, cancel=cancel)
        return int(sum(1 for mask in masks if mask.any()))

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
            # mad is a mean-absolute-deviation-like scale, not sigma; convert
            # before applying the 4-sigma threshold (was effectively 2.7 sigma).
            threshold = max(0.012, 4.0 * 1.4826 * mad)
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
