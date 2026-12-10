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
11. vignette, grain (global)
12. rotation, crop

When segmentation is active and a sky mask is supplied, the whole-image
adjustments form a base and the sky / foreground adjustments are applied on
top of that base independently.  Both versions are blended with a feathered
sky mask.  A neutral part adjustment therefore reproduces the base exactly.
Vignette, grain, rotation and crop are always global.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

try:  # pragma: no cover - cv2 is a hard requirement in practice
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .config import Adjustments, DevelopSettings
from .imageops import (
    gaussian_blur,
    luma,
    resize,
    resize_to_max,
    smoothstep,
)

__all__ = [
    "PRESETS",
    "apply_crop",
    "curve_lut",
    "histogram",
    "neutralize_sky",
    "pick_neutral",
    "preset_settings",
    "render_develop",
    "render_preview",
    "srgb_decode",
    "srgb_encode",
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
def curve_lut(points: Iterable[Iterable[float]], size: int = 4096) -> np.ndarray:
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
    arr = np.nan_to_num(
        arr.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0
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


def _auto_stretch(img: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    """A deep-sky STF-like robust stretch computed from luminance statistics."""
    light = luma(img)
    if valid is not None:
        values = light[valid]
    else:
        values = light.reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 16:
        return img

    stride = max(1, values.size // 200_000)
    sample = values[::stride]
    if sample.size < 16:
        sample = values
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    sigma = 1.4826 * mad
    lo = max(0.0, med - 2.8 * sigma)
    hi = float(np.percentile(sample, 99.9))
    if hi <= lo + 1e-5:
        hi = min(1.0, lo + 1e-3)
    if hi <= lo + 1e-6:
        return img

    out = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    mnorm = (med - lo) / (hi - lo)
    if 0.01 < mnorm < 0.5:
        exponent = float(np.log(0.25) / np.log(mnorm))
        exponent = float(np.clip(exponent, 0.3, 3.0))
    else:
        exponent = 1.0
    if exponent != 1.0:
        out = np.power(out, exponent)
    return out.astype(np.float32)


def _linear_stage(img: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Apply white balance gains and exposure in linear light."""
    gains = np.array([adj.wb_r, adj.wb_g, adj.wb_b], dtype=np.float32)
    gains = np.clip(gains, 0.05, 20.0)
    ev = float(np.clip(adj.exposure, -5.0, 5.0))
    factor = float(2.0 ** ev)
    return np.clip(img * (gains * factor)[None, None, :], 0.0, 1.0)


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
    strength = float(np.clip(amount, 0.0, 100.0))
    if strength < 1e-3 or cv2 is None:
        return x
    u8 = np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    d = 5 if strength < 45.0 else 7
    sigma_color = 4.0 + strength * 0.35
    out = cv2.bilateralFilter(u8, d, sigma_color, 5.0)
    return out.astype(np.float32) * (1.0 / 255.0)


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
def apply_crop(
    img: np.ndarray,
    crop: list[float] | tuple[float, ...] | None,
    rotation: float,
) -> np.ndarray:
    """Rotate around the centre (reflect border) then crop normalised bounds."""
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
            borderMode=cv2.BORDER_REFLECT_101,
        )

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
def render_develop(
    linear: np.ndarray,
    settings: DevelopSettings,
    sky_alpha: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    max_dim: int | None = None,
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
    """
    img = _as_rgb(linear)
    if max_dim is not None:
        limit = int(max_dim)
        if limit > 0:
            img, _ = resize_to_max(img, limit, area=True)

    h, w = img.shape[:2]
    alpha = _align_mask(sky_alpha, (h, w), smooth=True)
    valid_mask = _align_mask(valid, (h, w), smooth=False)
    valid_bool: np.ndarray | None = None
    if valid_mask is not None:
        valid_bool = valid_mask > 0.5
        if not np.any(valid_bool):
            valid_bool = None

    if settings.auto_stretch:
        img = _auto_stretch(img, valid_bool)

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

    # Global finishing: vignette and grain, then rotation/crop.
    display = _vignette(display, settings.whole.vignette)
    display = _grain(display, settings.whole.grain)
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
) -> np.ndarray:
    """Render an 8-bit sRGB preview."""
    display = render_develop(
        linear, settings, sky_alpha=sky_alpha, valid=valid, max_dim=max_dim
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
    linear: np.ndarray, sky_alpha: np.ndarray | None = None
) -> tuple[float, float, float]:
    """Return WB gains that make the sky background neutral."""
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
            exposure=0.15,
            contrast=8.0,
            highlights=-20.0,
            shadows=20.0,
            whites=8.0,
            blacks=-5.0,
            saturation=6.0,
            vibrance=14.0,
            clarity=10.0,
            denoise=10.0,
        ),
    ),
    "Star Trails": _new_preset(
        "Star Trails",
        Adjustments(
            contrast=12.0,
            highlights=-10.0,
            shadows=12.0,
            saturation=5.0,
            clarity=8.0,
        ),
    ),
    "Deep Sky": _new_preset(
        "Deep Sky",
        Adjustments(
            contrast=18.0,
            shadows=15.0,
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
