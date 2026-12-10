"""Star detection for alignment."""

from __future__ import annotations

import numpy as np

try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .imageops import gaussian_blur, luma, resize_to_max, to_float


def _centroids(res: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Sub-pixel centroids and fluxes for peak coordinates.

    One gather over a 5x5 window per peak, then the same weighted sums the
    per-peak loop used to compute; on a 2 MP detection image this is ~20x
    faster than 124k small numpy calls.
    """
    h, w = res.shape
    empty = np.zeros((0, 3), np.float32)
    if len(ys) == 0:
        return empty
    inside = (ys >= 2) & (xs >= 2) & (ys < h - 2) & (xs < w - 2)
    ys = ys[inside]
    xs = xs[inside]
    if len(ys) == 0:
        return empty
    windows = np.lib.stride_tricks.sliding_window_view(res, (5, 5))
    win = windows[ys - 2, xs - 2].astype(np.float32, copy=False)   # (N, 5, 5)
    weights = np.clip(win, 0.0, None)
    total = weights.sum(axis=(1, 2))
    keep = total > 0
    if not keep.any():
        return empty
    offs = np.arange(-2, 3, dtype=np.float32)
    dx = (weights * offs[None, None, :]).sum(axis=(1, 2))
    dy = (weights * offs[None, :, None]).sum(axis=(1, 2))
    out = np.empty((int(keep.sum()), 3), np.float32)
    out[:, 0] = xs[keep] + dx[keep] / total[keep]
    out[:, 1] = ys[keep] + dy[keep] / total[keep]
    out[:, 2] = total[keep]
    return out


def _refine_full(
    rgb: np.ndarray,
    stars: np.ndarray,
    scale: float,
    max_refine: int = 600,
) -> np.ndarray:
    """Map detections to full-resolution coordinates and refine centroids.

    Every detection is rescaled, not only the ones that get a refinement
    window.  The old code left the outer stars (and every star rejected by the
    border test) in preview coordinates inside a full-resolution list, which
    displaced them by thousands of pixels and poisoned triangle matching.
    """
    if len(stars) == 0:
        return stars
    full_h, full_w = rgb.shape[:2]
    stars = stars.copy()
    half = 5
    safe_scale = max(float(scale), 1e-6)
    count = min(len(stars), max_refine)
    for i in range(len(stars)):
        xf = (stars[i, 0] + 0.5) / safe_scale - 0.5
        yf = (stars[i, 1] + 0.5) / safe_scale - 0.5
        stars[i, 0] = xf
        stars[i, 1] = yf
        if i >= count:
            continue
        xi, yi = int(round(xf)), int(round(yf))
        if xi < half or yi < half or xi >= full_w - half or yi >= full_h - half:
            continue
        patch = rgb[yi - half : yi + half + 1, xi - half : xi + half + 1]
        lum = luma(to_float(patch))
        bg = float(np.percentile(lum, 20))
        wgt = np.clip(lum - bg, 0.0, None)
        total = float(wgt.sum())
        if total <= 1e-9:
            continue
        yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
        dx = float((wgt * xx).sum() / total)
        dy = float((wgt * yy).sum() / total)
        if abs(dx) <= half and abs(dy) <= half:
            stars[i, 0] = xi + dx
            stars[i, 1] = yi + dy
    return stars


GRID_X = 12
GRID_Y = 8


def _rank_in_cell(keys: np.ndarray, ncells: int) -> np.ndarray:
    """0-based rank of each entry within its cell, preserving input order.

    ``keys`` must already be in priority order (brightest first); the rank is
    the position of the entry among the entries that share its cell, so
    ``rank < k`` keeps the k brightest per cell without a Python loop.
    """
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    counts = np.bincount(sorted_keys, minlength=ncells)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    rank = np.empty(len(keys), np.int64)
    rank[order] = np.arange(len(keys)) - starts[sorted_keys]
    return rank


def _stratify(
    cand: np.ndarray,
    width: int,
    height: int,
    max_stars: int,
) -> np.ndarray:
    """Keep a spatially even subset of flux-sorted candidates.

    A bright Milky Way core produces far more peaks than the rest of the sky;
    taking only the global brightest would spend the whole star list there.
    Each cell of a 12x8 grid contributes at most a few of its brightest
    candidates before the global top ``max_stars`` is selected.
    """
    if len(cand) == 0:
        return cand
    gx = np.clip(
        (cand[:, 0] * (GRID_X / max(float(width), 1.0))).astype(np.int64),
        0,
        GRID_X - 1,
    )
    gy = np.clip(
        (cand[:, 1] * (GRID_Y / max(float(height), 1.0))).astype(np.int64),
        0,
        GRID_Y - 1,
    )
    keys = gy * GRID_X + gx
    per_cell = max(3, max_stars // (GRID_X * GRID_Y) + 2)
    keep = _rank_in_cell(keys, GRID_X * GRID_Y) < per_cell
    return cand[keep][:max_stars]


def detect_stars(
    rgb: np.ndarray,
    mask: np.ndarray | None = None,
    max_stars: int = 600,
    max_dim: int = 2000,
    threshold_sigma: float = 5.0,
    refine: bool = True,
) -> np.ndarray:
    """Detect stars from an RGB image.

    Returns an ``(N, 3)`` float32 array of ``(x, y, flux)`` sorted by flux.
    ``mask`` is a 0..1 sky weight map at full image resolution (or None).

    Detection runs on a preview limited to ``max_dim`` pixels, then the
    centroids of up to 600 stars are refined on the full-resolution image.
    Candidates are stratified over a 12x8 grid before the global cut so the
    Milky Way core cannot consume the whole star list.
    """
    if rgb.ndim == 2:
        rgb3 = np.repeat(rgb[..., None], 3, axis=2)
    else:
        rgb3 = rgb
    small_rgb, scale = resize_to_max(rgb3, max_dim, area=True)
    small = to_float(small_rgb)
    lum = luma(small)

    valid = np.ones(lum.shape, bool)
    if mask is not None:
        m = np.asarray(mask)
        mh, mw = m.shape[:2]
        if mh != lum.shape[0] or mw != lum.shape[1]:
            if cv2 is not None:
                m = cv2.resize(m.astype(np.float32), (lum.shape[1], lum.shape[0]),
                               interpolation=cv2.INTER_AREA)
            else:
                from .imageops import resize
                m = resize(m.astype(np.float32), lum.shape[1], lum.shape[0])
        valid = m > 0.35
        if valid.sum() < 0.02 * valid.size:
            valid = np.ones(lum.shape, bool)

    # background: large-scale glow removed with a Gaussian
    sigma = max(4.0, min(lum.shape) * 0.012)
    bg = gaussian_blur(lum, sigma)
    res = lum - bg
    vals = res[valid]
    if vals.size < 100:
        return np.zeros((0, 3), np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    noise = max(1.4826 * mad, 1e-5)
    thresh = max(threshold_sigma * noise, 2.5e-4)

    if ndimage is not None:
        mx = ndimage.maximum_filter(res, size=3, mode="nearest")
    elif cv2 is not None:
        mx = cv2.dilate(res, np.ones((3, 3), np.uint8))
    else:
        mx = res
    peaks = (res >= mx) & (res > thresh) & valid
    ys, xs = np.nonzero(peaks)
    if len(ys) == 0:
        return np.zeros((0, 3), np.float32)

    cand = _centroids(res, ys, xs)
    if len(cand) == 0:
        return np.zeros((0, 3), np.float32)

    # reject very faint detections and plateaus of noise
    cand = cand[cand[:, 2] > thresh * 2.0]
    if len(cand) == 0:
        return np.zeros((0, 3), np.float32)

    # keep the brightest candidate per small grid cell (removes doubled peaks)
    order = np.argsort(cand[:, 2])[::-1]
    cand = cand[order]
    cell = max(2, int(round(3.0 * max(scale, 1e-3))))
    gx = (cand[:, 0] // cell).astype(np.int64)
    gy = (cand[:, 1] // cell).astype(np.int64)
    keys = gy * (int(gx.max()) + 1 if len(gx) else 1) + gx
    _, first = np.unique(keys, return_index=True)
    keep = np.zeros(len(cand), bool)
    keep[first] = True
    cand = cand[keep]

    cand = _stratify(cand, lum.shape[1], lum.shape[0], max_stars)
    if refine:
        cand = _refine_full(rgb3, cand, scale, max_refine=min(max_stars, 600))
    return cand[:max_stars].astype(np.float32)
