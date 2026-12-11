"""Non-destructive develop engine for Nightscape Studio.

The engine works on a linear float32 RGB image in ``0..1`` and returns a
display-referred, sRGB-encoded float32 image in ``0..1``.

Pipeline order
--------------
1. optional robust auto-stretch (linear)
2. white balance gains + exposure (linear)
3. sRGB encode
4. levels (black point / white point / midtone)
5. contrast, highlights, shadows, whites, blacks
6. tone curve
7. saturation / vibrance
8. clarity
9. denoise
10. sharpen
11. vignette, grain (per part)
12. rotation, crop

When segmentation is active and a sky mask is supplied, the whole-image
adjustments form a base and the sky / foreground adjustments are applied on
top of that base independently.  Both versions are blended with a feathered
sky mask.  A neutral part adjustment therefore reproduces the base exactly.
Rotation and crop are always global.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

try:  # pragma: no cover - cv2 is a hard requirement in practice
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .config import Adjustments, DevelopSettings
from .deconv import richardson_lucy
from .imageops import (
    asinh_stretch,
    gaussian_blur,
    guided_filter,
    luma,
    mtf_stretch,
    resize,
    resize_to_max,
    smoothstep,
    target_midtone,
)

__all__ = [
    "PRESETS",
    "apply_crop",
    "auto_stretch_linear",
    "curve_lut",
    "histogram",
    "neutralize_sky",
    "neutralize_sky_image",
    "star_colour_gains",
    "star_white_balance",
    "pick_neutral",
    "preset_settings",
    "remove_green",
    "render_develop",
    "render_preview",
    "repair_star_cores",
    "srgb_decode",
    "srgb_encode",
    "subtract_background",
]

_EPS = 1e-6
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


# ------------------------------------------------------------------ transfer
def srgb_encode(x: np.ndarray) -> np.ndarray:
    """Linear ``0..1`` values -> sRGB-encoded values (vectorised, NaN-safe)."""
    x = np.nan_to_num(
        np.asarray(x, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0
    )
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def srgb_decode(x: np.ndarray) -> np.ndarray:
    """sRGB-encoded ``0..1`` values -> linear values (vectorised, NaN-safe)."""
    x = np.nan_to_num(
        np.asarray(x, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0
    )
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((x + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


# -------------------------------------------------------------------- curves
def curve_lut(points: Iterable[Iterable[float]], size: int = 65536) -> np.ndarray:
    """Build a monotonic tone-curve lookup table.

    ``points`` are normalised ``[x, y]`` pairs.  Points are sorted by x,
    duplicate x values are merged (last one wins) and values outside ``0..1``
    are clamped.  Malformed input falls back to the identity curve.
    """
    size = max(2, int(size))
    identity = np.linspace(0.0, 1.0, size, dtype=np.float32)
    if points is None:
        return identity

    clean: list[tuple[float, float]] = []
    try:
        for point in points:
            try:
                if len(point) < 2:  # type: ignore[arg-type]
                    continue
                px = float(point[0])  # type: ignore[index]
                py = float(point[1])  # type: ignore[index]
            except (TypeError, ValueError, IndexError):
                continue
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            clean.append((float(np.clip(px, 0.0, 1.0)),
                          float(np.clip(py, 0.0, 1.0))))
    except TypeError:
        return identity

    if len(clean) < 2:
        return identity

    clean.sort(key=lambda pair: pair[0])
    xs: list[float] = []
    ys: list[float] = []
    for px, py in clean:
        if xs and abs(px - xs[-1]) <= 1e-9:
            ys[-1] = py
        else:
            xs.append(px)
            ys.append(py)
    if len(xs) < 2:
        return identity

    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    lut = np.interp(grid, np.asarray(xs), np.asarray(ys))
    return np.clip(lut, 0.0, 1.0).astype(np.float32)


def _curve_is_identity(points: Iterable[Iterable[float]]) -> bool:
    lut = curve_lut(points)
    ident = np.linspace(0.0, 1.0, lut.size, dtype=np.float32)
    return bool(np.allclose(lut, ident, atol=1e-6))


def _apply_curve(x: np.ndarray, points: Iterable[Iterable[float]]) -> np.ndarray:
    if _curve_is_identity(points):
        return x
    lut = curve_lut(points)
    idx = np.clip(
        np.rint(x * (lut.size - 1)).astype(np.int32), 0, lut.size - 1
    )
    return lut[idx]


# ------------------------------------------------------------------- helpers
def _as_rgb(image: np.ndarray) -> np.ndarray:
    """Coerce an image to a contiguous float32 HxWx3 array in ``0..1``."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("expected an HxW or HxWx3 image")
    if arr.size == 0:
        return np.zeros((1, 1, 3), dtype=np.float32)
    # Integer input is in its own code range, not 0..1.  Clipping first would
    # turn every uint8/uint16 value above 1 into white.
    if np.issubdtype(arr.dtype, np.integer):
        scale = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max(scale, 1.0)
    else:
        arr = arr.astype(np.float32, copy=False)
    arr = np.nan_to_num(
        arr, nan=0.0, posinf=1.0, neginf=0.0
    )
    return np.clip(arr, 0.0, 1.0)


def _align_mask(
    mask: np.ndarray | None,
    shape: tuple[int, int],
    smooth: bool = True,
) -> np.ndarray | None:
    """Resize/normalise a 2-D mask to ``shape``; returns float32 in ``0..1``."""
    if mask is None:
        return None
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    if m.ndim != 2 or m.size == 0:
        return None
    if m.dtype == np.uint8:
        m = m.astype(np.float32) * (1.0 / 255.0)
    elif m.dtype == np.uint16:
        m = m.astype(np.float32) * (1.0 / 65535.0)
    else:
        m = m.astype(np.float32, copy=False)
        m = np.nan_to_num(m, nan=0.0, posinf=1.0, neginf=0.0)
        peak = float(m.max()) if m.size else 0.0
        if peak > 1.5:
            m = m * (1.0 / 255.0)
    m = np.nan_to_num(m, nan=0.0, posinf=1.0, neginf=0.0)
    m = np.clip(m, 0.0, 1.0)
    h, w = shape
    if m.shape[:2] != (h, w):
        m = resize(m, w, h, area=smooth)
    return np.ascontiguousarray(np.clip(m, 0.0, 1.0).astype(np.float32))


def _feather_mask(alpha: np.ndarray, edge: float) -> np.ndarray:
    """Turn a sky alpha map into a blend mask (1 = sky).

    The sky weight is feathered spatially and ramped into the sky side of the
    boundary.  Pixels with ``alpha == 0`` stay exactly untouched, so solid
    foreground regions never receive sky adjustments (avoiding horizon halos)
    while soft/gradient masks keep a continuous transition.
    """
    alpha = np.clip(alpha.astype(np.float32, copy=False), 0.0, 1.0)
    edge = float(np.clip(edge, 0.0, 100.0))
    if edge <= 0.5:
        return (alpha >= 0.5).astype(np.float32)
    h, w = alpha.shape[:2]
    sigma = max(0.8, 0.03 * max(h, w) * edge / 100.0)
    if cv2 is not None:
        soft = cv2.GaussianBlur(
            alpha, (0, 0), sigma, borderType=cv2.BORDER_REFLECT
        )
    else:  # pragma: no cover
        soft = gaussian_blur(alpha, sigma)
    width = 0.10 + 0.40 * edge / 100.0
    mask = alpha * smoothstep(soft, 0.5 - width, 0.5 + width)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def auto_stretch_params(
    img: np.ndarray,
    valid: np.ndarray | None,
    sky_alpha: np.ndarray | None = None,
) -> tuple[float, float] | None:
    """Return the ``(shadow, midtone)`` pair for the STF auto stretch.

    On a nightscape the frame median belongs to the lit foreground, so the
    background is measured on ``sky_alpha`` when a sky mask is available.
    Otherwise a bright landscape would darken the whole sky.

    A time-lapse measures this once on a central window and reuses the pair,
    so the sky does not pulse as the sliding window changes.
    """
    light = luma(img)
    sky = None
    if sky_alpha is not None and sky_alpha.shape[:2] == light.shape[:2]:
        candidate = np.asarray(sky_alpha) >= 0.85
        # Ignore a mask that is all sky or almost all foreground: the plain
        # valid mask already describes those frames.
        share = float(candidate.mean())
        if candidate.any() and 0.05 < share < 0.98:
            sky = candidate
    if sky is not None:
        values = light[sky]
    elif valid is not None:
        values = light[valid]
    else:
        values = light.reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 16:
        return None

    stride = max(1, values.size // 200_000)
    sample = values[::stride]
    if sample.size < 16:
        sample = values
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med))) * 1.4826
    if not np.isfinite(mad) or mad <= 0.0:
        mad = float(np.std(sample))
    if not np.isfinite(mad) or mad <= 0.0:
        mad = 1e-5
    lo = float(np.clip(med - 2.8 * mad, 0.0, 0.99))
    x0 = float(np.clip((med - lo) / max(1.0 - lo, 1e-9), 1e-4, 1.0))
    # The chain returns scene-linear data and is sRGB-encoded once at the end,
    # so a display target of 0.25 needs the *linear* value that encodes to it.
    target = float(srgb_decode(np.float32(0.25)))
    return lo, target_midtone(x0, target)


def apply_auto_stretch(
    img: np.ndarray,
    params: tuple[float, float] | None,
) -> np.ndarray:
    if params is None:
        return img
    lo, m = params
    return mtf_stretch(img, lo, 1.0, m).astype(np.float32)


def _auto_stretch(
    img: np.ndarray,
    valid: np.ndarray | None,
    sky_alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Screen Transfer Function preview stretch for deep-sky data.

    A shadow clip at ``median - 2.8 MAD`` and the MTF midtone that puts the
    background on 0.25.  Unlike the old percentile-plus-gamma version nothing
    is clipped at the top, so bright star cores keep their whole range and the
    result is still linear data (the sRGB encode happens once, later).
    """
    return apply_auto_stretch(
        img, auto_stretch_params(img, valid, sky_alpha))


def _linear_stage(img: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Apply white balance gains and exposure in linear light."""
    gains = np.array([adj.wb_r, adj.wb_g, adj.wb_b], dtype=np.float32)
    gains = np.clip(gains, 0.05, 20.0)
    ev = float(np.clip(adj.exposure, -5.0, 5.0))
    factor = float(2.0 ** ev)
    return np.clip(img * (gains * factor)[None, None, :], 0.0, 1.0)


# ------------------------------------------------------- linear pre-processing
def _poly_design(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    """2-D polynomial design matrix for terms with ``i + j <= degree``."""
    columns = []
    for total in range(int(max(0, degree)) + 1):
        for power_x in range(total + 1):
            power_y = total - power_x
            columns.append(np.power(x, power_x) * np.power(y, power_y))
    return np.stack(columns, axis=1).astype(np.float64)


@dataclass
class BackgroundModel:
    """A fitted sky background, reusable across frames.

    A time-lapse must not re-fit and re-subtract a slightly different sky
    surface for every window: the low-order fit moves by a fraction of a
    percent and the whole sequence pumps.  Fitting once on the base frame and
    reusing the surface keeps every step on the same pedestal while still
    removing the lens vignetting and light-pollution gradient.
    """

    surface: np.ndarray            # coarse (grid_h, grid_w, 3) float32
    pedestal: float
    strength: float
    gain_grid: np.ndarray | None = None   # coarse chromaticity gains


def fit_background(
    img: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    degree: int = 2,
    strength: float = 1.0,
    block: int = 64,
    chroma: float = 0.7,
) -> BackgroundModel | None:
    """Fit a smooth per-channel sky background to one image.

    Block 20th percentiles are measured on a downsampled copy (bright-star
    blocks and non-sky blocks are rejected), a 2-D polynomial of ``degree`` is
    fitted per channel, and the coarse surface is kept for later application,
    so the sky becomes even and the exposure/black-point controls set its
    final level.  A small pedestal keeps the background noise from clipping at
    zero.

    ``chroma`` additionally flattens the *colour* of the fitted surface: a
    light-pollution dome tints one side of the sky and airglow the other, and
    subtracting an offset cannot remove that because it is multiplicative.  The
    sky is divided by its own low-frequency chromaticity, pulled back toward
    the frame median, which evens the cast out without touching brightness or
    star colours.  0 disables it.
    """
    rgb = _as_rgb(img)
    height, width = rgb.shape[:2]
    gain = float(strength)
    if height < 8 or width < 8 or gain <= 0.0:
        return None

    alpha = _align_mask(sky_alpha, (height, width), smooth=True)

    fit_dim = 1200
    scale = min(1.0, fit_dim / float(max(height, width)))
    if scale < 1.0:
        small_w = max(8, int(round(width * scale)))
        small_h = max(8, int(round(height * scale)))
        small = resize(rgb, small_w, small_h, area=True)
        small_alpha = (
            resize(alpha, small_w, small_h, area=True)
            if alpha is not None
            else None
        )
    else:
        small = rgb
        small_alpha = alpha
    small_h, small_w = small.shape[:2]

    degree = int(max(0, degree))
    terms = (degree + 1) * (degree + 2) // 2
    b = int(max(8, min(int(block), min(small_w, small_h))))
    while b > 8 and (small_h // b) * (small_w // b) < terms * 3:
        b = max(8, b // 2)
    grid_h = max(1, small_h // b)
    grid_w = max(1, small_w // b)
    if grid_h * grid_w < terms + 1:
        return None

    crop = small[: grid_h * b, : grid_w * b]
    blocks = (
        crop.reshape(grid_h, b, grid_w, b, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(grid_h * grid_w, b * b, 3)
    )
    block_light = luma(blocks)
    p20 = np.percentile(blocks, 20.0, axis=1).astype(np.float32)
    p95 = np.percentile(block_light, 95.0, axis=1)
    block_max = np.max(block_light, axis=1)

    if small_alpha is not None:
        alpha_blocks = (
            small_alpha[: grid_h * b, : grid_w * b]
            .reshape(grid_h, b, grid_w, b)
            .transpose(0, 2, 1, 3)
            .reshape(grid_h * grid_w, b * b)
            .mean(axis=1)
        )
        valid = alpha_blocks > 0.5
    else:
        valid = np.ones(grid_h * grid_w, dtype=bool)

    if int(np.count_nonzero(valid)) < terms + 1:
        return None

    p20_light = (
        p20[:, 0] * _LUMA_WEIGHTS[0]
        + p20[:, 1] * _LUMA_WEIGHTS[1]
        + p20[:, 2] * _LUMA_WEIGHTS[2]
    )
    sky_level = float(np.median(p20_light[valid]))
    bright_limit = max(0.10, 6.0 * max(sky_level, 1e-5))
    quiet = valid & (p95 <= bright_limit) & (block_max < 0.9)
    if int(np.count_nonzero(quiet)) < terms + 1:
        quiet = valid
    if int(np.count_nonzero(quiet)) < terms + 1:
        return None

    xs = (np.arange(grid_w, dtype=np.float64) + 0.5) / grid_w * 2.0 - 1.0
    ys = (np.arange(grid_h, dtype=np.float64) + 0.5) / grid_h * 2.0 - 1.0
    mesh_x, mesh_y = np.meshgrid(xs, ys)
    design = _poly_design(mesh_x.reshape(-1), mesh_y.reshape(-1), degree)
    fit_design = design[quiet]

    surface = np.empty((grid_h * grid_w, 3), dtype=np.float64)
    for channel in range(3):
        values = p20[quiet, channel].astype(np.float64)
        keep = np.ones(values.shape, dtype=bool)
        coef = np.linalg.lstsq(fit_design, values, rcond=None)[0]
        for _ in range(3):
            residual = values - fit_design @ coef
            centre = float(np.median(residual))
            mad = float(np.median(np.abs(residual - centre)))
            if mad <= 1e-9:
                break
            keep = np.abs(residual - centre) <= 2.5 * 1.4826 * mad
            if int(np.count_nonzero(keep)) < terms + 1:
                break
            coef = np.linalg.lstsq(
                fit_design[keep], values[keep], rcond=None
            )[0]
        surface[:, channel] = design @ coef

    coarse = np.maximum(surface.reshape(grid_h, grid_w, 3), 0.0).astype(
        np.float32
    )
    background = resize(coarse, width, height, area=False)
    residual = rgb - gain * background

    # A small pedestal keeps the noise around the still-positive sky from
    # clipping to exactly zero.  It must come from the *lower* edge of the
    # residual, not from its spread: in a dense star-trail or star field the
    # spread is the signal, so a "3 sigma" term lifted the whole frame by a
    # third of full scale and flattened every highlight.
    step_y = max(1, height // 256)
    step_x = max(1, width // 256)
    probe = residual[::step_y, ::step_x]
    probe_light = luma(probe).reshape(-1)
    if alpha is not None:
        probe_alpha = alpha[::step_y, ::step_x].reshape(-1)
        if np.any(probe_alpha > 0.5):
            probe_light = probe_light[probe_alpha > 0.5]
    probe_light = probe_light[np.isfinite(probe_light)]
    if probe_light.size >= 16:
        low = float(np.percentile(probe_light, 0.1))
        pedestal = float(np.clip(-low, 1e-4, 0.02))
    else:
        pedestal = 1e-4
    chroma = float(np.clip(chroma, 0.0, 1.0))
    gain_grid = None
    if chroma > 1e-3:
        luma_bg = coarse @ _LUMA_WEIGHTS.astype(np.float32)
        ratio = coarse / np.maximum(luma_bg, 1e-5)[..., None]
        reference = np.median(ratio.reshape(-1, 3)[quiet], axis=0)
        reference = np.maximum(reference.astype(np.float32), 1e-3)
        gain_grid = (reference[None, None, :] / np.maximum(ratio, 1e-4))
        gain_grid = np.clip(gain_grid, 0.85, 1.18) ** chroma
        # Only the *colour* of the correction may change: dividing by the
        # gain's own luminance keeps the sky at the same brightness, otherwise
        # the tinted side of the frame is also lifted and the sky reads grey.
        gain_luma = gain_grid.reshape(-1, 3) @ _LUMA_WEIGHTS.astype(np.float32)
        gain_grid = gain_grid / np.maximum(
            gain_luma.reshape(grid_h, grid_w), 1e-4)[..., None]
        gain_grid = gain_grid.astype(np.float32)
    return BackgroundModel(
        surface=coarse,
        pedestal=float(pedestal),
        strength=gain,
        gain_grid=gain_grid,
    )


def apply_background(
    img: np.ndarray,
    model: BackgroundModel,
    sky_alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Subtract a model returned by :func:`fit_background`."""
    rgb = _as_rgb(img)
    height, width = rgb.shape[:2]
    alpha = _align_mask(sky_alpha, (height, width), smooth=True)
    background = resize(model.surface, width, height, area=False)
    out = rgb - float(model.strength) * background
    out = out + float(model.pedestal)
    if model.gain_grid is not None:
        gain_full = resize(model.gain_grid, width, height, area=False)
        if alpha is not None:
            gain_full = 1.0 + (gain_full - 1.0) * alpha[..., None]
        out = out * gain_full
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def subtract_background(
    img: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    degree: int = 2,
    strength: float = 1.0,
    block: int = 64,
    chroma: float = 0.7,
    model: BackgroundModel | None = None,
) -> np.ndarray:
    """Fit (unless ``model`` is given) and subtract a sky background."""
    rgb = _as_rgb(img)
    if model is None:
        model = fit_background(
            rgb, sky_alpha, degree=degree, strength=strength,
            block=block, chroma=chroma,
        )
    if model is None:
        return rgb.astype(np.float32, copy=True)
    return apply_background(rgb, model, sky_alpha)


def _sky_pixels(
    img: np.ndarray, alpha: np.ndarray | None
) -> np.ndarray | None:
    if alpha is None:
        return img.reshape(-1, 3)
    selected = alpha > 0.5
    if not np.any(selected):
        return None
    return img[selected]


def star_colour_gains(
    linear: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    max_stars: int = 250,
    radius: int = 5,
) -> np.ndarray:
    """Per-channel gains that make the median detected star neutral.

    The aperture flux of each bright star is measured after removing the local
    sky, and the median ``R/G`` and ``B/G`` ratios are inverted.  Measuring the
    stars instead of an empty patch matters when the frame is full of Milky
    Way and no clean background patch exists.  Returns ``[gR, gG, gB]`` with
    ``gG = 1``; a frame that is already balanced returns ones.
    """
    from .stars import detect_stars

    rgb = _as_rgb(linear)
    stars = detect_stars(rgb, mask=sky_alpha)
    if stars is None or len(stars) < 8:
        return np.ones(3, np.float32)
    order = np.argsort(stars[:, 2])[::-1]
    stars = stars[order[: int(max_stars)]]
    height, width = rgb.shape[:2]
    r = max(2, int(radius))
    ratios = []
    for x, y, flux in stars:
        cx, cy = int(round(float(x))), int(round(float(y)))
        if cx < r or cy < r or cx >= width - r or cy >= height - r:
            continue
        patch = rgb[cy - r:cy + r + 1, cx - r:cx + r + 1]
        if patch.size == 0:
            continue
        background = np.median(patch.reshape(-1, 3), axis=0)
        signal = patch.reshape(-1, 3) - background
        total = signal.sum(axis=0)
        if not np.all(np.isfinite(total)) or total[1] <= 0.0:
            continue
        if total[0] <= 0.0 or total[2] <= 0.0:
            continue
        ratios.append((total[0] / total[1], total[2] / total[1]))
    if len(ratios) < 6:
        return np.ones(3, np.float32)
    ratios = np.asarray(ratios, np.float64)
    rg = float(np.median(ratios[:, 0]))
    bg = float(np.median(ratios[:, 1]))
    if not np.isfinite(rg) or rg <= 1e-6 or not np.isfinite(bg) or bg <= 1e-6:
        return np.ones(3, np.float32)
    gains = np.array([1.0 / rg, 1.0, 1.0 / bg], np.float32)
    return np.clip(gains, 0.4, 2.5).astype(np.float32)


def star_white_balance(
    linear: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    max_stars: int = 250,
    radius: int = 5,
) -> np.ndarray:
    """White-balance a linear image from its own stars (see gains helper)."""
    rgb = _as_rgb(linear)
    gains = star_colour_gains(rgb, sky_alpha, max_stars, radius)
    if np.allclose(gains, 1.0):
        return rgb
    return (rgb * gains.reshape(1, 1, 3)).astype(np.float32)


def neutralize_sky_image(
    img: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    target: tuple[float, float, float] = (1.00, 1.00, 1.00),
    clamp: tuple[float, float] = (0.85, 1.30),
) -> np.ndarray:
    """Neutralise the linear sky background with per-channel gains.

    The default target is neutral: a deliberately blue cast on top of real
    airglow and haze is what turns a night sky teal.

    Pixels are restricted to the sky mask and to the 10th-60th luminance
    percentile band, then 2.5-sigma clipped before the medians are measured.
    Gains are normalised so green is exactly 1, clamped, and multiplied into
    the image.  ``target`` describes the desired sky ratios (green = 1).
    """
    rgb = _as_rgb(img)
    if rgb.size == 0:
        return rgb.astype(np.float32, copy=True)
    height, width = rgb.shape[:2]
    alpha = _align_mask(sky_alpha, (height, width), smooth=True)
    pixels = _sky_pixels(rgb, alpha)
    if pixels is None or pixels.shape[0] < 4:
        return rgb.astype(np.float32, copy=True)

    light = (
        pixels[:, 0] * _LUMA_WEIGHTS[0]
        + pixels[:, 1] * _LUMA_WEIGHTS[1]
        + pixels[:, 2] * _LUMA_WEIGHTS[2]
    )
    low, high = np.percentile(light, [10.0, 60.0])
    band = (light >= low) & (light <= high)
    if int(np.count_nonzero(band)) >= 8:
        pixels = pixels[band]
        light = light[band]

    keep = np.ones(pixels.shape[0], dtype=bool)
    for _ in range(3):
        values = light[keep]
        if values.size < 8:
            break
        centre = float(np.median(values))
        mad = float(np.median(np.abs(values - centre)))
        if mad <= 1e-9:
            break
        within = np.abs(light - centre) <= 2.5 * 1.4826 * mad
        if int(np.count_nonzero(within)) < 8:
            break
        keep = within
    pixels = pixels[keep]
    if pixels.shape[0] < 4:
        return rgb.astype(np.float32, copy=True)

    medians = np.median(pixels, axis=0).astype(np.float64)
    if not np.all(np.isfinite(medians)) or np.any(medians <= _EPS):
        return rgb.astype(np.float32, copy=True)

    wanted = np.asarray(target, dtype=np.float64).reshape(-1)
    if wanted.size < 3 or not np.all(np.isfinite(wanted)):
        wanted = np.ones(3, dtype=np.float64)
    wanted = np.maximum(wanted[:3], _EPS)
    if wanted[1] <= _EPS:
        wanted = np.ones(3, dtype=np.float64)

    gains = (medians[1] / medians) * (wanted / wanted[1])
    gains[1] = 1.0
    lo, hi = sorted((float(clamp[0]), float(clamp[1])))
    lo = max(lo, 1e-3)
    hi = max(hi, lo)
    gains = np.clip(gains, lo, hi)
    gains[1] = 1.0

    if alpha is not None:
        # Gains must only touch the sky: multiplying the whole frame would
        # recolour the foreground lit by a different source.  Apply them one
        # channel at a time into a single output buffer instead of building a
        # full (h, w, 3) gain map plus two more copies.
        blend = alpha.astype(np.float32)
    else:
        blend = None
    out = rgb.astype(np.float32, copy=True)
    for channel in range(3):
        gain = float(gains[channel])
        if blend is not None:
            gain_map = 1.0 + (gain - 1.0) * blend
            np.multiply(out[..., channel], gain_map, out=out[..., channel])
        elif gain != 1.0:
            out[..., channel] *= gain
    np.clip(out, 0.0, 1.0, out=out)
    return out


def remove_green(
    img: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    amount: float = 0.7,
) -> np.ndarray:
    """Average-neutral SCNR on sky-masked pixels (``G' = G - a*max(0, G-(R+B)/2))``."""
    rgb = _as_rgb(img)
    height, width = rgb.shape[:2]
    strength = float(np.clip(amount, 0.0, 1.0))
    if strength <= 0.0:
        return rgb.astype(np.float32, copy=True)
    alpha = _align_mask(sky_alpha, (height, width), smooth=True)
    if alpha is None:
        scale = np.full((height, width), strength, dtype=np.float32)
    else:
        # Feather the correction with the sky mask instead of a hard cut, so
        # the horizon boundary does not show a green fringe.
        scale = (strength * alpha).astype(np.float32)

    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]
    excess = np.maximum(0.0, green - 0.5 * (red + blue))
    corrected = green - scale * excess
    out = rgb.copy()
    out[..., 1] = corrected.astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def repair_star_cores(img: np.ndarray, threshold: float = 0.98) -> np.ndarray:
    """Neutralise saturated cores and lift green-starved core pixels."""
    rgb = _as_rgb(img)
    limit = float(np.clip(threshold, 0.0, 1.0))
    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]

    minimum = np.minimum(np.minimum(red, green), blue)
    neutral = minimum > limit
    if np.any(neutral):
        mean = ((red + green + blue) / 3.0).astype(np.float32)
        rgb[neutral] = mean[neutral][:, None]

    min_rb = np.minimum(red, blue)
    lift = (
        (green < min_rb - 0.15)
        & (red > 0.7)
        & (green > 0.7)
        & (blue > 0.7)
    )
    if np.any(lift):
        rgb[..., 1] = np.where(lift, min_rb, rgb[..., 1])
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def auto_stretch_linear(
    img: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    target: float = 0.10,
) -> np.ndarray:
    """Display-encode a still's linear data with one measured MTF stretch.

    Shadows/highlights are the 0.5th/99.9th percentiles of sky luminance and
    the MTF midtone places the 20th-percentile sky level at ``target`` in the
    final sRGB display.  A soft highlight rolloff protects star cores.
    """
    rgb = _as_rgb(img)
    if rgb.size == 0:
        return rgb.astype(np.float32, copy=True)
    height, width = rgb.shape[:2]
    alpha = _align_mask(sky_alpha, (height, width), smooth=True)

    sample = rgb[
        :: max(1, height // 256), :: max(1, width // 256)
    ]
    values = luma(sample).reshape(-1)
    if alpha is not None:
        sample_alpha = alpha[
            :: max(1, height // 256), :: max(1, width // 256)
        ].reshape(-1)
        masked = values[sample_alpha > 0.5]
        if masked.size >= 16:
            values = masked
    values = values[np.isfinite(values)]
    if values.size < 16:
        return srgb_encode(rgb)

    shadows, highlights = np.percentile(values, [0.5, 99.9])
    if highlights <= shadows + 1e-6:
        return srgb_encode(rgb)
    sky = float(np.percentile(values, 20.0))
    sky_norm = (sky - shadows) / (highlights - shadows)

    display_target = float(np.clip(target, 1e-3, 1.0 - 1e-3))
    if display_target <= 0.04045:
        linear_target = display_target / 12.92
    else:
        linear_target = float(
            np.power((display_target + 0.055) / 1.055, 2.4)
        )
    midtone = target_midtone(float(sky_norm), linear_target)
    stretched = mtf_stretch(rgb, shadows, highlights, midtone)
    stretched = _soft_rolloff(stretched)
    return srgb_encode(np.clip(stretched, 0.0, 1.0))


def _soft_rolloff(x: np.ndarray, knee: float = 0.75, amount: float = 0.30) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    knee = float(np.clip(knee, 0.0, 0.999))
    t = np.clip((arr - knee) / max(1e-6, 1.0 - knee), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return np.clip(arr - amount * smooth * (arr - knee), 0.0, 1.0).astype(
        np.float32
    )


def _levels(x: np.ndarray, adj: Adjustments) -> np.ndarray:
    bp = float(np.clip(adj.black_point, 0.0, 0.25))
    wp = float(np.clip(adj.white_point, 0.5, 1.0))
    if wp <= bp + 1e-4:
        wp = min(1.0, bp + 1e-4)
    if abs(bp) > 1e-6 or abs(wp - 1.0) > 1e-6:
        x = np.clip((x - bp) / (wp - bp), 0.0, 1.0)
    midtone = float(np.clip(adj.midtone, 0.2, 3.0))
    if abs(midtone - 1.0) > 1e-6:
        x = np.power(x, 1.0 / midtone)
    return x.astype(np.float32)


def _contrast(x: np.ndarray, amount: float) -> np.ndarray:
    c = float(np.clip(amount / 100.0, -1.0, 1.0))
    if abs(c) < 1e-6:
        return x
    # Smooth S-curve blended by the amount; endpoints stay fixed.
    s = x * x * (3.0 - 2.0 * x)
    return np.clip(x + c * (s - x), 0.0, 1.0).astype(np.float32)


def _tone(x: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Smooth luminance-masked highlight/shadow/white/black adjustments."""
    if all(
        abs(value) < 1e-6
        for value in (adj.highlights, adj.shadows, adj.whites, adj.blacks)
    ):
        return x
    light = luma(x)
    mask_hi = smoothstep(light, 0.40, 1.0)
    mask_lo = 1.0 - smoothstep(light, 0.0, 0.60)
    mask_wh = smoothstep(light, 0.65, 1.0)
    mask_bl = 1.0 - smoothstep(light, 0.0, 0.35)

    def _apply(values: np.ndarray, amount: float, mask: np.ndarray,
               strength: float) -> np.ndarray:
        a = float(np.clip(amount / 100.0, -1.0, 1.0))
        if abs(a) < 1e-6:
            return values
        k = a * strength * mask[..., None]
        if a >= 0.0:
            return values + k * (1.0 - values)
        return values + k * values

    x = _apply(x, adj.highlights, mask_hi, 0.60)
    x = _apply(x, adj.shadows, mask_lo, 0.55)
    x = _apply(x, adj.whites, mask_wh, 0.35)
    x = _apply(x, adj.blacks, mask_bl, 0.30)
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _saturation(x: np.ndarray, amount: float) -> np.ndarray:
    a = float(np.clip(amount / 100.0, -1.0, 1.0))
    if abs(a) < 1e-6:
        return x
    light = luma(x)[..., None]
    factor = float(np.clip(1.0 + a, 0.0, 2.0))
    return np.clip(light + (x - light) * factor, 0.0, 1.0).astype(np.float32)


def _vibrance(x: np.ndarray, amount: float) -> np.ndarray:
    a = float(np.clip(amount / 100.0, -1.0, 1.0))
    if abs(a) < 1e-6:
        return x
    high = x.max(axis=2)
    low = x.min(axis=2)
    sat = (high - low) / np.maximum(high, 1e-5)
    weight = np.square(1.0 - sat)  # already-saturated pixels change least
    factor = np.clip(1.0 + a * 0.9 * weight, 0.1, 2.5)
    light = luma(x)[..., None]
    return np.clip(
        light + (x - light) * factor[..., None], 0.0, 1.0
    ).astype(np.float32)


def _local_contrast(
    x: np.ndarray, amount: float, sigma: float, strength: float
) -> np.ndarray:
    a = float(np.clip(amount / 100.0, -1.0, 1.0))
    if abs(a) < 1e-6:
        return x
    light = luma(x)
    blurred = gaussian_blur(light, sigma)
    target = light + a * strength * (light - blurred)
    ratio = np.clip(target / np.maximum(light, 1e-4), 0.25, 4.0)
    return np.clip(x * ratio[..., None], 0.0, 1.0).astype(np.float32)


def _clarity(x: np.ndarray, amount: float) -> np.ndarray:
    h, w = x.shape[:2]
    sigma = max(1.5, min(h, w) / 220.0)
    return _local_contrast(x, amount, sigma, 0.8)


def _sharpen(x: np.ndarray, amount: float) -> np.ndarray:
    return _local_contrast(x, amount, 1.0, 1.25)


def _denoise(x: np.ndarray, amount: float) -> np.ndarray:
    """Colour-noise suppression that keeps star cores and luminance detail.

    Nightscape stacks from 8-bit stills carry most of their noise as colour
    speckle.  Chroma is smoothed over a wide radius while luminance is left
    almost untouched, but a star's own chroma is written back where a pixel is
    much brighter than its surroundings: without that the blur spreads star
    colour across its radius and a dense field reads as purple halos.

    Everything happens in float32 display RGB.  The old implementation round
    tripped through an 8-bit LAB image, which quantised both the chroma blur
    and the guided luminance filter to 256 levels and left banding in the sky.
    """
    strength = float(np.clip(amount, 0.0, 100.0))
    if strength < 1e-3:
        return x

    light = luma(x)
    # The threshold is measured from this image, not fixed: faint-star peaks
    # are only a few sigma above the sky, so the mask has to be relative.
    quiet = light[::4, ::4]
    sky = float(np.median(quiet))
    noise = float(np.median(np.abs(quiet - sky))) * 1.4826
    noise = max(noise, 3.0 / 255.0)
    star = np.clip(
        (light - (sky + 3.0 * noise)) * (1.0 / (9.0 * noise)), 0.0, 1.0
    ).astype(np.float32)

    sigma = 2.0 + strength * 0.22
    out = x.astype(np.float32, copy=True)
    inv_star = 1.0 - star
    for c in range(3):
        chroma = x[..., c] - light
        blended = gaussian_blur(chroma, sigma)
        # Write the blend back into the two scratch planes instead of forming
        # three more full-size temporaries for every channel.
        np.multiply(blended, inv_star, out=blended)
        np.multiply(chroma, star, out=chroma)
        blended += chroma
        blended += light
        out[..., c] = blended

    if strength > 4.0:
        # Luminance: an edge-preserving guided filter with a small radius
        # removes the mottled noise floor without softening the Milky Way's
        # dust lanes, which live at a much larger scale.
        radius = 3 + int(round(strength * 0.10))
        smooth = guided_filter(light, light, radius, 6e-3)
        detail = (smooth * (1.0 - star) + light * star) - light
        out = out + detail[..., None]

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_display(x: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Everything that happens in display-referred sRGB space."""
    if adj.is_neutral():
        return x
    x = _levels(x, adj)
    x = _contrast(x, adj.contrast)
    x = _tone(x, adj)
    x = _apply_curve(x, adj.curve_points)
    x = _saturation(x, adj.saturation)
    x = _vibrance(x, adj.vibrance)
    x = _clarity(x, adj.clarity)
    x = _denoise(x, adj.denoise)
    x = _sharpen(x, adj.sharpen)
    x = _vignette(x, adj.vignette)
    x = _grain(x, adj.grain)
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _apply_part_version(base: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Apply one part's adjustments on top of the whole-image base."""
    if adj.is_neutral():
        return base
    x = base
    if (
        abs(adj.exposure) > 1e-6
        or abs(adj.wb_r - 1.0) > 1e-6
        or abs(adj.wb_g - 1.0) > 1e-6
        or abs(adj.wb_b - 1.0) > 1e-6
    ):
        # Exposure/WB live in linear light; the part is blended in display
        # space, so round-trip just this version through the transfer curve.
        x = srgb_encode(_linear_stage(srgb_decode(x), adj))
    return _apply_display(x, adj)


def _vignette(x: np.ndarray, amount: float) -> np.ndarray:
    a = float(np.clip(amount / 100.0, -1.0, 1.0))
    if abs(a) < 1e-6:
        return x
    h, w = x.shape[:2]
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    radius = np.sqrt(xx * xx + yy * yy) / np.sqrt(2.0)
    mask = smoothstep(radius, 0.45, 1.0)
    factor = 1.0 + a * 0.65 * mask
    return np.clip(x * factor[..., None], 0.0, 1.0).astype(np.float32)


def _grain(x: np.ndarray, amount: float) -> np.ndarray:
    strength = float(np.clip(amount, 0.0, 100.0))
    if strength < 1e-3:
        return x
    h, w = x.shape[:2]
    rng = np.random.default_rng(0x5EED)
    noise = rng.standard_normal((h, w), dtype=np.float32)
    return np.clip(
        x + noise[..., None] * (strength / 100.0 * 0.035), 0.0, 1.0
    ).astype(np.float32)


# --------------------------------------------------------------------- crop
def _largest_inside_rect(width: int, height: int, angle: float) -> tuple[float, float]:
    """Largest axis-aligned rectangle inside a rotated ``width x height`` frame."""
    if width <= 0 or height <= 0:
        return 0.0, 0.0
    radians = abs(float(angle)) % 180.0 * np.pi / 180.0
    if radians > np.pi / 2.0:
        radians = np.pi - radians
    sin_a = float(abs(np.sin(radians)))
    cos_a = float(abs(np.cos(radians)))
    if sin_a < 1e-9 or cos_a < 1e-9:
        return float(width), float(height)
    longer, shorter = (width, height) if width >= height else (height, width)
    if shorter <= 2.0 * sin_a * cos_a * longer or abs(sin_a - cos_a) < 1e-9:
        half = 0.5 * shorter
        if width >= height:
            return half / sin_a, half / cos_a
        return half / cos_a, half / sin_a
    cos_2a = cos_a * cos_a - sin_a * sin_a
    return (
        (width * cos_a - height * sin_a) / cos_2a,
        (height * cos_a - width * sin_a) / cos_2a,
    )


def apply_crop(
    img: np.ndarray,
    crop: list[float] | tuple[float, ...] | None,
    rotation: float,
) -> np.ndarray:
    """Rotate around the centre then crop normalised bounds.

    Rotation fills the corners by *insetting* to the largest rectangle that
    still shows only real pixels.  The old border-reflect fill mirrored stars
    into the corners, which reads as a second sky.  When an explicit crop is
    given it is applied in the rotated frame, so the user's framing is kept.
    """
    out = np.asarray(img)
    if out.ndim not in (2, 3) or out.size == 0:
        return out

    angle = float(rotation)
    if abs(angle % 360.0) > 1e-6 and cv2 is not None:
        h, w = out.shape[:2]
        centre = (w * 0.5 - 0.5, h * 0.5 - 0.5)
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        out = cv2.warpAffine(
            out,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if crop is None:
            keep_w, keep_h = _largest_inside_rect(w, h, angle)
            keep_w = int(max(1, min(w, round(keep_w))))
            keep_h = int(max(1, min(h, round(keep_h))))
            x0 = (w - keep_w) // 2
            y0 = (h - keep_h) // 2
            out = out[y0:y0 + keep_h, x0:x0 + keep_w]

    if crop is None:
        return np.ascontiguousarray(out)
    try:
        if len(crop) < 4:  # type: ignore[arg-type]
            return np.ascontiguousarray(out)
        x0, y0, x1, y1 = (float(v) for v in crop[:4])  # type: ignore[index]
    except (TypeError, ValueError):
        return np.ascontiguousarray(out)
    if not all(np.isfinite([x0, y0, x1, y1])):
        return np.ascontiguousarray(out)

    x0, x1 = sorted((float(np.clip(x0, 0.0, 1.0)),
                     float(np.clip(x1, 0.0, 1.0))))
    y0, y1 = sorted((float(np.clip(y0, 0.0, 1.0)),
                     float(np.clip(y1, 0.0, 1.0))))
    h, w = out.shape[:2]
    px0 = int(round(x0 * w))
    px1 = int(round(x1 * w))
    py0 = int(round(y0 * h))
    py1 = int(round(y1 * h))
    px0 = max(0, min(w - 1, px0))
    py0 = max(0, min(h - 1, py0))
    px1 = max(px0 + 1, min(w, px1))
    py1 = max(py0 + 1, min(h, py1))
    return np.ascontiguousarray(out[py0:py1, px0:px1])


# ------------------------------------------------------------------- render
def _linear_preprocess(
    img: np.ndarray,
    settings: DevelopSettings,
    alpha: np.ndarray | None,
    *,
    background: bool,
    neutralize: bool,
    scnr: bool,
    repair_cores: bool,
    deconvolve: bool | None = None,
    star_balance: bool | None = None,
    background_model: BackgroundModel | None = None,
    sigma_scale: float = 1.0,
) -> np.ndarray:
    """The linear half of Develop, up to (not including) the stretch."""
    if background:
        img = subtract_background(img, alpha, model=background_model)
    # Deconvolution is linear-only: run it after the sky pedestal is gone and
    # before any stretch, so RL sharpens stars instead of noise.
    do_deconv = (int(getattr(settings, "deconvolve", 0) or 0) > 0
                 if deconvolve is None else bool(deconvolve))
    if do_deconv:
        img = richardson_lucy(
            img,
            sigma=float(getattr(settings, "deconvolve_sigma", 1.2))
            * max(1e-3, float(sigma_scale)),
            iterations=int(settings.deconvolve),
        )
    do_stars = (bool(getattr(settings, "star_balance", False))
                if star_balance is None else bool(star_balance))
    if do_stars:
        img = star_white_balance(img, alpha)
    # Remove any green excess first, then set the final background balance.
    # The other order double-corrects: neutralising on the brighter part of a
    # graded sky leaves the dark background slightly green, and SCNR then
    # pulls that green out again, leaving a magenta cast over the whole frame.
    if scnr:
        img = remove_green(img, alpha)
    if neutralize:
        img = neutralize_sky_image(img, alpha)
    if repair_cores:
        img = repair_star_cores(img)
    return img


def prepare_develop_linear(
    linear: np.ndarray,
    settings: DevelopSettings,
    sky_alpha: np.ndarray | None = None,
    background_model: BackgroundModel | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run Develop's linear pre-processing for measurement.

    A time-lapse uses this to measure the stretch on exactly the pixels that
    will be stretched, then hands the prepared image to
    :func:`render_develop` with ``preprocessed=True``.
    """
    rgb = _as_rgb(linear)
    h, w = rgb.shape[:2]
    alpha = _align_mask(sky_alpha, (h, w), smooth=True)
    return _linear_preprocess(
        rgb, settings, alpha,
        background=settings.background, neutralize=settings.neutralize,
        scnr=settings.scnr, repair_cores=settings.repair_cores,
        background_model=background_model,
    ), alpha


def render_develop(
    linear: np.ndarray,
    settings: DevelopSettings,
    sky_alpha: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    max_dim: int | None = None,
    *,
    background: bool = False,
    neutralize: bool = False,
    scnr: bool = False,
    repair_cores: bool = False,
    deconvolve: bool | None = None,
    star_balance: bool | None = None,
    stretch_params: tuple[float, float] | None = None,
    background_model: BackgroundModel | None = None,
    preprocessed: bool = False,
) -> np.ndarray:
    """Render a linear image through the non-destructive develop pipeline.

    Parameters
    ----------
    linear:
        Linear float32 (or convertible) RGB image in ``0..1``.
    settings:
        The complete develop state.
    sky_alpha:
        Optional sky mask (1 = sky) used for per-part adjustments.
    valid:
        Optional validity mask used when computing auto-stretch statistics.
    max_dim:
        If given, the input is downscaled so its longest side is ``max_dim``.
        The reduced-size image is returned.
    background, neutralize, scnr, repair_cores:
        Optional linear pre-processing steps, run in that order before the
        white-balance/exposure stage and the sRGB encode.  All default off.
    background_model:
        A surface from :func:`fit_background`.  A time-lapse fits it once and
        passes the same model to every frame, so the sky pedestal cannot pump
        from step to step.
    deconvolve, star_balance:
        Override the matching ``DevelopSettings`` switch.  ``None`` uses the
        setting; the preview path passes ``False`` because it has already run
        those steps on its cached linear base (and must not run them twice).
    """
    img = _as_rgb(linear)
    source_width = img.shape[1]
    if max_dim is not None:
        limit = int(max_dim)
        if limit > 0:
            img, _ = resize_to_max(img, limit, area=True)
    sigma_scale = img.shape[1] / max(1, source_width)

    h, w = img.shape[:2]
    alpha = _align_mask(sky_alpha, (h, w), smooth=True)
    valid_mask = _align_mask(valid, (h, w), smooth=False)
    valid_bool: np.ndarray | None = None
    if valid_mask is not None:
        valid_bool = valid_mask > 0.5
        if not np.any(valid_bool):
            valid_bool = None

    # Linear pre-processing: background model, star white balance, sky
    # neutralisation, SCNR and star-core repair.  These must see the linear
    # data -- a stretch changes the noise and the shape of the gradient, so
    # fitting the background on stretched data is not the same operation.
    if not preprocessed:
        img = _linear_preprocess(
            img, settings, alpha,
            background=background, neutralize=neutralize, scnr=scnr,
            repair_cores=repair_cores, deconvolve=deconvolve,
            star_balance=star_balance, background_model=background_model,
            sigma_scale=sigma_scale,
        )

    # Deep-sky stretch, applied last so it operates on a calibrated image.
    if settings.auto_stretch:
        params = (stretch_params if stretch_params is not None
                  else auto_stretch_params(img, valid_bool, alpha))
        img = apply_auto_stretch(img, params)
    elif float(getattr(settings, "stretch", 0.0)) > 0.0:
        img = asinh_stretch(img, float(settings.stretch))

    # Linear stage: white balance + exposure.
    img = _linear_stage(img, settings.whole)
    display = srgb_encode(img)

    # Whole-image base in display space.
    base = _apply_display(display, settings.whole)

    if settings.segmentation and alpha is not None:
        if settings.sky.is_neutral() and settings.foreground.is_neutral():
            # Short-circuit: neutral part adjustments must reproduce base.
            display = base
        else:
            sky_version = _apply_part_version(base, settings.sky)
            fg_version = _apply_part_version(base, settings.foreground)
            blend = _feather_mask(alpha, settings.edge)[..., None]
            display = fg_version * (1.0 - blend) + sky_version * blend
    else:
        display = base

    # Global finishing: rotation/crop.  Vignette and grain live inside each
    # part's adjustments (see ``_apply_display``) so the per-part controls work.
    display = apply_crop(display, settings.crop, settings.rotation)

    display = np.nan_to_num(
        display.astype(np.float32, copy=False),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    return np.clip(display, 0.0, 1.0).astype(np.float32)


def render_preview(
    linear: np.ndarray,
    settings: DevelopSettings,
    sky_alpha: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    max_dim: int = 1800,
    *,
    background: bool = False,
    neutralize: bool = False,
    scnr: bool = False,
    repair_cores: bool = False,
    deconvolve: bool | None = None,
    star_balance: bool | None = None,
) -> np.ndarray:
    """Render an 8-bit sRGB preview."""
    display = render_develop(
        linear, settings, sky_alpha=sky_alpha, valid=valid, max_dim=max_dim,
        background=background, neutralize=neutralize, scnr=scnr,
        repair_cores=repair_cores, deconvolve=deconvolve,
        star_balance=star_balance,
    )
    return (np.clip(display, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def histogram(display: np.ndarray, bins: int = 256) -> dict[str, np.ndarray]:
    """Per-channel and luminance histogram, each normalised to max ``1.0``."""
    bins = max(2, int(bins))
    arr = np.asarray(display)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.size == 0 or arr.ndim != 3:
        empty = np.zeros(bins, dtype=np.float32)
        return {"r": empty.copy(), "g": empty.copy(), "b": empty.copy(),
                "luma": empty.copy()}

    if arr.dtype == np.uint8:
        data = arr.astype(np.float32) * (1.0 / 255.0)
    elif arr.dtype == np.uint16:
        data = arr.astype(np.float32) * (1.0 / 65535.0)
    else:
        data = arr.astype(np.float32, copy=False)
    data = np.clip(np.nan_to_num(data, nan=0.0), 0.0, 1.0)

    result: dict[str, np.ndarray] = {}
    for index, key in enumerate(("r", "g", "b")):
        counts, _ = np.histogram(data[..., index], bins=bins, range=(0.0, 1.0))
        counts = counts.astype(np.float32)
        peak = float(counts.max()) if counts.size else 0.0
        result[key] = counts / peak if peak > 0.0 else counts

    light = np.clip(
        data[..., 0] * _LUMA_WEIGHTS[0]
        + data[..., 1] * _LUMA_WEIGHTS[1]
        + data[..., 2] * _LUMA_WEIGHTS[2],
        0.0,
        1.0,
    )
    counts, _ = np.histogram(light, bins=bins, range=(0.0, 1.0))
    counts = counts.astype(np.float32)
    peak = float(counts.max()) if counts.size else 0.0
    result["luma"] = counts / peak if peak > 0.0 else counts
    return result


# -------------------------------------------------------------- neutralisers
def _gains_from_pixels(pixels: np.ndarray) -> tuple[float, float, float]:
    """Median-based channel gains that make bright-sky pixels neutral."""
    if pixels.size == 0:
        return (1.0, 1.0, 1.0)
    pixels = np.nan_to_num(
        pixels.astype(np.float32, copy=False),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    pixels = np.clip(pixels, 0.0, None)
    if pixels.ndim != 2 or pixels.shape[1] < 3:
        return (1.0, 1.0, 1.0)
    pixels = pixels[:, :3]
    light = (
        pixels[:, 0] * _LUMA_WEIGHTS[0]
        + pixels[:, 1] * _LUMA_WEIGHTS[1]
        + pixels[:, 2] * _LUMA_WEIGHTS[2]
    )
    if pixels.shape[0] > 8:
        cutoff = float(np.percentile(light, 90.0))
        keep = light <= cutoff
        if int(np.count_nonzero(keep)) >= max(4, pixels.shape[0] // 50):
            pixels = pixels[keep]
    medians = np.median(pixels, axis=0).astype(np.float64)
    green = float(medians[1])
    if green <= _EPS:
        return (1.0, 1.0, 1.0)
    gains = np.array(
        [green / max(float(medians[0]), _EPS),
         green / max(float(medians[1]), _EPS),
         green / max(float(medians[2]), _EPS)],
        dtype=np.float64,
    )
    gains = np.clip(gains, 0.4, 2.5)
    gains[1] = 1.0
    return (float(gains[0]), float(gains[1]), float(gains[2]))


def neutralize_sky(
    linear: np.ndarray,
    sky_alpha: np.ndarray | None = None,
    target: tuple[float, float, float] | None = None,
    clamp: tuple[float, float] = (0.85, 1.30),
) -> tuple[float, float, float] | np.ndarray:
    """Neutralise the sky background.

    The legacy two-argument call returns white-balance gains
    ``(r, g, b)`` exactly as before.  Passing a ``target`` tuple selects the
    newer image-returning neutralisation (see :func:`neutralize_sky_image`).
    """
    if target is not None:
        return neutralize_sky_image(
            linear, sky_alpha, target=target, clamp=clamp
        )
    img = _as_rgb(linear)
    h, w = img.shape[:2]
    alpha = _align_mask(sky_alpha, (h, w), smooth=True)
    if alpha is None:
        pixels = img.reshape(-1, 3)
    else:
        selected = alpha > 0.5
        if not np.any(selected):
            return (1.0, 1.0, 1.0)
        pixels = img[selected]
    return _gains_from_pixels(pixels)


def pick_neutral(
    linear: np.ndarray, x: int, y: int, radius: int = 8
) -> tuple[float, float, float]:
    """Return WB gains computed from a small patch around ``(x, y)``."""
    img = _as_rgb(linear)
    h, w = img.shape[:2]
    radius = max(1, int(radius))
    px = int(np.clip(x, 0, w - 1))
    py = int(np.clip(y, 0, h - 1))
    x0 = max(0, px - radius)
    x1 = min(w, px + radius + 1)
    y0 = max(0, py - radius)
    y1 = min(h, py + radius + 1)
    patch = img[y0:y1, x0:x1].reshape(-1, 3)
    return _gains_from_pixels(patch)


# ------------------------------------------------------------------- presets
def _new_preset(name: str, whole: Adjustments,
                auto_stretch: bool = False) -> DevelopSettings:
    return DevelopSettings(
        whole=whole,
        auto_stretch=auto_stretch,
        preset=name,
    )


PRESETS: dict[str, DevelopSettings] = {
    "Neutral": _new_preset("Neutral", Adjustments()),
    "Milky Way": _new_preset(
        "Milky Way",
        Adjustments(
            contrast=12.0,
            highlights=-12.0,
            shadows=8.0,
            whites=6.0,
            saturation=8.0,
            vibrance=22.0,
            clarity=10.0,
            denoise=20.0,
            black_point=0.12,
            white_point=0.99,
            midtone=1.0,
        ),
        auto_stretch=True,
    ),
    # A lighten blend keeps every trail pixel, so the frame carries far more
    # light than a single exposure: the sky background sits about twice as
    # high and a deep-sky stretch turns it into flat grey.  These settings pull
    # the background back to a true night level so the arcs read as white lines
    # on black instead of grey lines on grey.
    "Star Trails": _new_preset(
        "Star Trails",
        Adjustments(
            exposure=-0.7,
            contrast=24.0,
            highlights=-14.0,
            shadows=10.0,
            whites=6.0,
            saturation=8.0,
            vibrance=12.0,
            clarity=10.0,
            denoise=15.0,
            black_point=0.06,
            midtone=1.05,
        ),
    ),
    "Deep Sky": _new_preset(
        "Deep Sky",
        Adjustments(
            contrast=18.0,
            shadows=8.0,
            saturation=10.0,
            vibrance=10.0,
            denoise=18.0,
        ),
        auto_stretch=True,
    ),
}


def preset_settings(name: str) -> DevelopSettings:
    """Return an independent copy of a named preset (Neutral if unknown)."""
    source = PRESETS.get(name, PRESETS["Neutral"])
    return DevelopSettings.from_dict(source.to_dict())
