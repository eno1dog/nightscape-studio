"""Automatic sky/foreground segmentation for the develop stage."""

from __future__ import annotations

from typing import Callable

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .imageops import gaussian_blur, luma, resize, resize_to_max, to_float
from .mask import SkyMask

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


def _check_cancel(cancel: CancelFn | None):
    if cancel is not None and cancel():
        raise InterruptedError("Stacking cancelled.")


def _report(progress: ProgressFn | None, frac: float, msg: str):
    if progress is not None:
        progress(float(np.clip(frac, 0.0, 1.0)), msg)


def _sample_indices(n: int, count: int = 8) -> list[int]:
    if n <= 0:
        return []
    return [int(i) for i in np.unique(
        np.linspace(0, n - 1, min(count, n)).round().astype(int))]


def auto_sky_alpha(
    arrays: list[np.ndarray],
    manual: SkyMask,
    max_dim: int = 1400,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> np.ndarray:
    """Return a float32 0..1 sky weight map at full resolution.

    The sky is the part that changes between frames (stars, airglow); the
    static landscape becomes the foreground.  A manual mask always wins.
    """
    if not arrays:
        raise ValueError("No images to analyse.")
    full_h, full_w = arrays[0].shape[:2]

    if manual is not None and manual.kind not in (None, "all"):
        return np.clip(manual.alpha(full_h, full_w).astype(np.float32), 0.0, 1.0)

    idxs = _sample_indices(len(arrays))
    lumas: list[np.ndarray] = []
    for k, i in enumerate(idxs):
        _check_cancel(cancel)
        try:
            small, _ = resize_to_max(arrays[i], max_dim, area=True)
        except Exception:
            continue
        lm = luma(to_float(small))
        if lm.size:
            lumas.append(lm.astype(np.float32, copy=False))
        _report(progress, 0.05 + 0.30 * (k + 1) / max(1, len(idxs)),
                f"Sampling frame {k + 1}/{len(idxs)} for segmentation…")

    if not lumas:
        return np.ones((full_h, full_w), np.float32)

    stack = np.stack(lumas, axis=0)
    mean = stack.mean(axis=0)

    if len(lumas) > 1:
        # A fixed tripod leaves the landscape perfectly still while stars, the
        # Milky Way and clouds move.  The range over the sequence is therefore
        # a far more reliable separator than relative variance: the ground is
        # dark, so its *relative* noise is high even though nothing changes.
        score = (stack.max(axis=0) - stack.min(axis=0)).astype(np.float32)
    else:
        score = np.zeros_like(mean, dtype=np.float32)

    if float(score.max()) <= 1e-7 or float(score.std()) < 1e-6:
        # Nothing moves: treat the whole frame as sky rather than guessing.
        return np.ones((full_h, full_w), np.float32)

    _check_cancel(cancel)
    _report(progress, 0.55, "Tracing the horizon…")

    if cv2 is None:  # pragma: no cover - cv2 is a hard dependency in practice
        smooth = gaussian_blur(score, 2.0)
        thr = float(np.percentile(smooth, 40.0))
        static = smooth < thr
        ground = static
        frac_ground = float(ground.mean()) if ground.size else 0.0
    else:
        # Normalise by a high percentile so the threshold is scene-independent.
        hi = float(np.percentile(score, 99.0))
        u8 = np.clip(score * (255.0 / max(hi, 1e-7)), 0, 255).astype(np.uint8)
        u8 = cv2.GaussianBlur(u8, (0, 0), 1.5)
        base_thr, _ = cv2.threshold(
            u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        k = int(np.clip(round(0.006 * min(score.shape)), 5, 13)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        h_s = u8.shape[0]

        def _ground_at(threshold: float) -> tuple[np.ndarray, float]:
            static = (u8 < threshold).astype(np.uint8)
            static = cv2.morphologyEx(static, cv2.MORPH_OPEN, kernel)
            # The ground is the still region connected to the bottom of the
            # frame.  Remote still patches (haze, cloud gaps) stay sky because
            # they are not connected to the bottom; branches are ground because
            # they connect to the trunk.
            n_lab, labels, _, _ = cv2.connectedComponentsWithStats(static, 8)
            bottom = set(np.unique(labels[max(0, h_s - 3):, :]).tolist())
            own = np.zeros_like(static, dtype=bool)
            for label in range(1, n_lab):
                if label in bottom:
                    own |= labels == label
            return own, float(own.mean())

        # A nightscape is usually 5-60% ground.  Otsu is biased by the large,
        # bright sky, so walk the threshold down until the grounded fraction is
        # plausible; if it is too small, try slightly higher thresholds.
        ground = np.zeros_like(u8, dtype=bool)
        frac_ground = 0.0
        for factor in (1.0, 0.7, 0.5, 0.35, 0.25, 1.5, 2.0):
            candidate, frac = _ground_at(base_thr * factor)
            if 0.004 <= frac <= 0.60:
                ground, frac_ground = candidate, frac
                break
            if frac > 0.0 and frac_ground == 0.0:
                ground, frac_ground = candidate, frac

    if frac_ground < 0.004 or frac_ground > 0.70:
        # No grounded landscape, or the split swallowed the sky: assume all sky.
        return np.ones((full_h, full_w), np.float32)

    _check_cancel(cancel)
    _report(progress, 0.75, "Refining the sky boundary…")

    if cv2 is not None:
        # Grow the ground by a couple of pixels so the feathered edge lands in
        # the sky, not on the tree; otherwise the warped sky bleeds onto the
        # silhouette and produces coloured fringes.
        grown = cv2.dilate(
            ground.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        alpha_small = 1.0 - grown.astype(np.float32)
        alpha = cv2.resize(alpha_small, (full_w, full_h),
                           interpolation=cv2.INTER_LINEAR)
    else:  # pragma: no cover
        alpha = resize((~ground).astype(np.float32), full_w, full_h, area=False)

    sigma = max(1.0, 0.0012 * min(full_h, full_w))
    alpha = gaussian_blur(np.asarray(alpha, np.float32), sigma)
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    if alpha.shape[:2] != (full_h, full_w):  # pragma: no cover - defensive
        alpha = np.ones((full_h, full_w), np.float32)
    _report(progress, 0.95, "Sky region ready.")
    return alpha


def segmentation_overlay(sky_alpha: np.ndarray, opacity: float = 0.55) -> np.ndarray:
    """Build an RGBA preview of the segmentation for the UI."""
    alpha = np.asarray(sky_alpha, np.float32)
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    alpha = np.clip(alpha, 0.0, 1.0)
    h, w = alpha.shape[:2]

    sky = np.array([70.0, 140.0, 255.0], np.float32)
    foreground = np.array([255.0, 150.0, 70.0], np.float32)

    op = float(np.clip(opacity, 0.0, 1.0))
    weight = np.clip(alpha * op, 0.0, 1.0)[..., None]
    rgb = sky * weight + foreground * (1.0 - weight)

    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    valid = np.isfinite(alpha)
    out[..., 3] = np.where(valid, 255, 0).astype(np.uint8)
    return out
