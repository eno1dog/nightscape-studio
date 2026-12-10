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
    max_dim: int = 700,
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
    std = stack.std(axis=0)
    rel = std / (mean + 1e-4)

    if len(lumas) > 1:
        frame_diff = np.abs(np.diff(stack, axis=0)).mean(axis=0)
    else:
        frame_diff = np.zeros_like(rel)

    _check_cancel(cancel)

    def _norm(a: np.ndarray) -> np.ndarray:
        # The sky usually shows a common low level of variation (noise,
        # airglow); normalising by a high percentile keeps that whole region
        # high while isolated stars only clip to 1.
        hi = float(np.percentile(a, 90.0))
        if not np.isfinite(hi) or hi <= 1e-7:
            return np.zeros_like(a)
        return np.clip(a / hi, 0.0, 1.0)

    score = 0.65 * _norm(rel) + 0.35 * _norm(frame_diff)
    score = np.clip(score.astype(np.float32), 0.0, 1.0)

    if float(score.max() - score.min()) < 1e-6 or float(score.std()) < 1e-5:
        # Nothing moves: treat the whole frame as sky rather than guessing.
        return np.ones((full_h, full_w), np.float32)

    if cv2 is None:  # pragma: no cover - cv2 is a hard dependency in practice
        smooth_score = gaussian_blur(score, 1.5)
        mask = smooth_score > float(np.percentile(smooth_score, 50.0))
    else:
        u8 = np.clip(score * 255.0 + 0.5, 0, 255).astype(np.uint8)
        # Opening removes isolated star paths so a sparse star field does not
        # dominate the Otsu split; the sky's low-level texture remains.
        k = int(np.clip(round(0.03 * min(score.shape)), 5, 11)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel)
        smooth_score = gaussian_blur(opened.astype(np.float32), 1.5)
        smooth_u8 = np.clip(smooth_score + 0.5, 0, 255).astype(np.uint8)
        smooth = cv2.bilateralFilter(smooth_u8, d=9, sigmaColor=35.0,
                                     sigmaSpace=9.0)
        thr, _ = cv2.threshold(smooth, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = smooth > thr

    frac = float(mask.mean()) if mask.size else 0.0
    if frac < 0.03 or frac > 0.995:
        # Uncertain split: fall back to all sky (the top of the frame is the
        # safe assumption for a nightscape).
        return np.ones((full_h, full_w), np.float32)

    _check_cancel(cancel)
    _report(progress, 0.75, "Refining the sky boundary…")

    alpha_small = mask.astype(np.float32)
    if cv2 is not None:
        alpha = cv2.resize(alpha_small, (full_w, full_h),
                           interpolation=cv2.INTER_LINEAR)
    else:  # pragma: no cover
        alpha = resize(alpha_small, full_w, full_h, area=False)

    sigma = max(1.0, 0.002 * min(full_h, full_w))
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
