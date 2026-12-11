"""Linear-light deconvolution for deep-sky stacks.

Stars in a stack are blurred by the optics, the pixel grid and the atmosphere.
On a *linear* image that blur can be partly undone; after a stretch the same
operation amplifies noise and ringing instead.  This module therefore works
only on scene-linear data and is applied before any stretch or tone curve.

The algorithm is Richardson-Lucy with a Gaussian point-spread function, the
same one Siril and PixInsight expose as "deconvolution".  It is deliberately
small: two Gaussian blurs per iteration, a flux-preserving update, and a blend
amount so a partial correction can be dialled in.  Ringing is suppressed by
clamping each update to a positive range and by keeping the correction
fractional.
"""

from __future__ import annotations

import numpy as np

try:  # OpenCV ships with the app; the fallback keeps the module importable.
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

_EPS = 1e-6


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    if cv2 is not None:
        return cv2.GaussianBlur(x, (0, 0), float(sigma),
                                borderType=cv2.BORDER_REFLECT)
    radius = max(1, int(round(3.0 * sigma)))
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (ax / max(sigma, 1e-3)) ** 2)
    kernel /= kernel.sum()
    y = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"),
                            1, x)
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"),
                               0, y)


def richardson_lucy(
    linear: np.ndarray,
    sigma: float = 1.2,
    iterations: int = 10,
    amount: float = 1.0,
    floor: float = 1e-5,
) -> np.ndarray:
    """Sharpen a linear image with a Gaussian PSF, one channel at a time.

    ``sigma`` is the PSF radius in pixels, ``iterations`` the number of updates
    (5-20 is a useful range; more starts to ring), and ``amount`` blends the
    result back towards the input (0 = untouched, 1 = full correction).  The
    image must be linear and finite; values are never allowed to go negative.
    """
    img = np.asarray(linear, dtype=np.float32)
    steps = int(iterations)
    fraction = float(np.clip(amount, 0.0, 1.0))
    psf = float(sigma)
    if steps <= 0 or fraction <= 0.0 or psf <= 0.0 or img.size == 0:
        return img.astype(np.float32, copy=True)

    was_2d = img.ndim == 2
    work = img[..., None] if was_2d else img
    out = np.empty_like(work)
    for c in range(work.shape[2]):
        base = work[..., c]
        # Flatten the constant background so the RL ratio is not dominated by
        # an offset, but subtract the *darkest* sample rather than the 1st
        # percentile.  The percentile sits inside the shadow-noise
        # distribution: subtracting it makes ~1% of the pixels negative, the
        # positive ratio clips them to zero and they all collapse onto a single
        # pedestal value.  Subtracting the minimum keeps every sample
        # non-negative, so the dark-end noise survives the update; on a clean
        # background (no noise) it still removes the whole offset.
        dataset = np.maximum(base, 0.0).astype(np.float32)
        ped = float(np.min(dataset)) if dataset.size else 0.0
        if not np.isfinite(ped) or ped < 0.0:
            ped = 0.0
        dataset -= ped
        estimate = np.maximum(dataset, floor)
        for _ in range(steps):
            blurred = _blur(estimate, psf)
            # blurred -> ratio in place, then reuse it for the back-projection.
            np.maximum(blurred, floor, out=blurred)
            np.divide(dataset, blurred, out=blurred)
            np.clip(blurred, 0.0, 1e4, out=blurred)
            correction = _blur(blurred, psf)
            estimate *= correction
            np.clip(estimate, floor, None, out=estimate)
        estimate += ped
        if fraction < 1.0:
            # dataset is free again: use it for the blend instead of allocating.
            np.multiply(base, 1.0 - fraction, out=dataset)
            np.multiply(estimate, fraction, out=estimate)
            estimate += dataset
        out[..., c] = estimate
    return out[..., 0] if was_2d else out


def fwhm(linear: np.ndarray) -> float:
    """Approximate FWHM in pixels of the brightest compact source.

    Used by the tests (and useful in logs): the second moment of the brightest
    region is converted to a Gaussian FWHM.  Flat fields return 0.
    """
    img = np.asarray(linear, dtype=np.float32)
    if img.ndim == 3:
        img = img.max(axis=2)
    light = np.maximum(img, 0.0)
    if light.size == 0:
        return 0.0
    peak = np.unravel_index(int(np.argmax(light)), light.shape)
    reach = 12
    y0 = max(0, peak[0] - reach)
    y1 = min(light.shape[0], peak[0] + reach + 1)
    x0 = max(0, peak[1] - reach)
    x1 = min(light.shape[1], peak[1] + reach + 1)
    patch = light[y0:y1, x0:x1].astype(np.float64)
    total = patch.sum()
    if total <= 0.0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cx = float((patch * xx).sum() / total)
    cy = float((patch * yy).sum() / total)
    var = (patch * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / total
    # 2-D Gaussian: sigma^2 = var / 2, FWHM = 2.3548 sigma
    return float(2.3548 * np.sqrt(max(var / 2.0, 0.0)))
