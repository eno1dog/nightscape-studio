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


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int,
                   eps: float) -> np.ndarray:
    """Edge-aware refinement of a mask against an image (He et al.).

    The mask is detected on a downscaled copy, so its boundary is a smooth
    blob several dozen pixels wide at full resolution.  The guided filter
    re-fits the mask locally to the guide's edges, which snaps the sky /
    foreground transition onto the actual branch silhouette.
    """
    radius = max(1, int(radius))
    ksize = (2 * radius + 1, 2 * radius + 1)
    guide = guide.astype(np.float32, copy=False)
    src = src.astype(np.float32, copy=False)

    def box(x):
        return cv2.boxFilter(x, -1, ksize, normalize=True,
                             borderType=cv2.BORDER_REFLECT)

    mean_i = box(guide)
    mean_p = box(src)
    corr_i = box(guide * guide)
    corr_ip = box(guide * src)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


def auto_sky_alpha(
    arrays: list[np.ndarray],
    manual: SkyMask,
    max_dim: int = 2400,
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
    # A temporal median is the cleanest signal for the landscape: the fixed
    # tripod leaves it untouched while stars, satellites and cloud move.
    med = np.median(stack, axis=0).astype(np.float32)
    del stack

    _check_cancel(cancel)
    _report(progress, 0.55, "Tracing the horizon…")

    h_s, w_s = med.shape[:2]
    # Sky level from the top of the frame: a percentile of the whole frame is
    # contaminated whenever the landscape covers a large share of it.
    sky_level = float(np.percentile(med[:int(0.30 * h_s)], 70.0))

    if cv2 is None:  # pragma: no cover - cv2 is a hard dependency in practice
        smooth = gaussian_blur(med, 1.5)
        thr = 0.35 * sky_level
        ground = smooth < thr
        frac_ground = float(ground.mean()) if ground.size else 0.0
    elif sky_level <= 1e-7:
        ground = np.zeros(med.shape, bool)
        frac_ground = 0.0
    else:
        _check_cancel(cancel)
        m = cv2.GaussianBlur(med, (0, 0), 1.2)
        k = int(np.clip(round(0.006 * min(m.shape)), 5, 13)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

        # Night landscapes are darker than the sky; dusk/dawn scenes are often
        # brighter.  Decide the polarity by comparing the bottom strip with the
        # sky at the top of the frame, then threshold the temporal median
        # against that sky level.  Thresholding by Otsu on the frame (or on the
        # temporal range) splits dim Milky Way dust in two, which paints whole
        # sky quadrants as foreground and leaves star trails in the freeze
        # composite.
        bottom_level = float(np.median(med[int(0.85 * h_s):, :]))
        dark_ground = bottom_level <= 0.90 * sky_level
        if dark_ground:
            seed = (m < 0.35 * sky_level).astype(np.uint8)
        else:
            cut = max(1.4 * sky_level, 0.5 * bottom_level)
            seed = (m > cut).astype(np.uint8)
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, kernel)
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
        seed_mask = np.zeros(seed.shape, bool)
        for label in range(1, n_lab):
            area = int(stats[label, cv2.CC_STAT_AREA])
            reach = int(stats[label, cv2.CC_STAT_TOP] +
                        stats[label, cv2.CC_STAT_HEIGHT])
            # A dark blob high in the frame (vignetted corner, cloud shadow) is
            # not landscape; require the component to reach the bottom quarter.
            if area >= 0.0015 * seed.size and reach >= 0.75 * h_s:
                seed_mask |= labels == label

        ground = seed_mask
        if seed_mask.any():
            # Branch and twig detail is thin, so it survives the area filter
            # only when grown out of the trunk along locally dark structure.
            bg = cv2.GaussianBlur(m, (0, 0), max(3.0, 0.02 * w_s))
            if dark_ground:
                thin = ((m < 0.90 * bg) & (m < 0.75 * sky_level)).astype(np.uint8)
            else:
                thin = ((m > 1.10 * bg) & (m > 1.05 * sky_level)).astype(np.uint8)
            ground_u = seed_mask.astype(np.uint8)
            grow_kernel = np.ones((3, 3), np.uint8)
            for _ in range(600):
                grown = cv2.dilate(ground_u, grow_kernel) & thin
                grown |= ground_u
                if np.array_equal(grown, ground_u):
                    break
                ground_u = grown
            ground = ground_u.astype(bool)
            ground = cv2.morphologyEx(
                ground.astype(np.uint8), cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            ).astype(bool)
        frac_ground = float(ground.mean())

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
        # Snap the coarse mask onto the actual branches.  Detection runs on a
        # downscaled frame, so without this the transition is a wide blob and
        # the develop stage paints a halo around every tree.
        guide = med
        scale = float(np.percentile(guide, 99.5))
        if scale > 1e-6:
            guide = np.clip(guide / scale, 0.0, 1.0)
            radius = max(2, int(round(0.0015 * min(guide.shape[:2]))))
            alpha_small = _guided_filter(guide, alpha_small, radius, 5e-4)
            alpha_small = np.clip(alpha_small, 0.0, 1.0)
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
