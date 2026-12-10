"""Image helpers: resize, tone curves, display conversion, filters."""

from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

from PIL import Image


# ---------------------------------------------------------------- conversions
def to_float(arr: np.ndarray) -> np.ndarray:
    """Linear image -> float32 in 0..1. Accepts uint8/uint16/float."""
    if arr.dtype == np.float32:
        return arr
    if arr.dtype == np.float64:
        return arr.astype(np.float32)
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) * (1.0 / 65535.0)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) * (1.0 / 255.0)
    # integers of other widths
    maxv = float(np.iinfo(arr.dtype).max)
    return arr.astype(np.float32) / maxv


def to_u16(arr: np.ndarray) -> np.ndarray:
    """Image -> uint16 full range.  Integer input is scaled by its own depth.

    A plain ``arr * 65535`` would map every non-zero uint8 code to 65535, so
    8-bit data has to be expanded by 257 (``0..255`` -> ``0..65535``) instead.
    """
    if arr.dtype == np.uint16:
        return arr
    if arr.dtype == np.uint8:
        return arr.astype(np.uint16) * np.uint16(257)
    if np.issubdtype(arr.dtype, np.integer):
        maxv = float(np.iinfo(arr.dtype).max) or 1.0
        return np.clip(
            arr.astype(np.float32) * (65535.0 / maxv) + 0.5, 0, 65535
        ).astype(np.uint16)
    return np.clip(arr * 65535.0 + 0.5, 0, 65535).astype(np.uint16)


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 linear luminance from HxWx3 (or pass through 2-D)."""
    if rgb.ndim == 2:
        return rgb.astype(np.float32, copy=False)
    return (
        rgb[..., 0] * 0.2126
        + rgb[..., 1] * 0.7152
        + rgb[..., 2] * 0.0722
    )


def apply_color_space(img: np.ndarray, space: str) -> np.ndarray:
    """Encode linear 0..1 data for saving/display."""
    x = np.clip(img, 0.0, 1.0)
    if space == "linear":
        return x
    if space == "adobe":
        return np.power(x, 1.0 / 2.19921875)
    # sRGB standard transfer
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def srgb_decode(img: np.ndarray) -> np.ndarray:
    """Invert the sRGB transfer curve (display 0..1 -> scene-linear 0..1)."""
    x = np.clip(img, 0.0, 1.0)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((x + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


# --------------------------------------------------------------------- resize
def resize(arr: np.ndarray, width: int, height: int, area: bool = True) -> np.ndarray:
    width = max(1, int(width))
    height = max(1, int(height))
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    is_uint16 = arr.dtype == np.uint16
    src = arr
    if cv2 is not None:
        interp = cv2.INTER_AREA if area else cv2.INTER_LINEAR
        out = cv2.resize(src, (width, height), interpolation=interp)
        return out if out.dtype == arr.dtype else out.astype(arr.dtype)
    if arr.dtype in (np.float32, np.float64):
        im = Image.fromarray(arr.astype(np.float32), mode="F" if arr.ndim == 2 else "RGB")
    else:
        im = Image.fromarray(arr)
    im = im.resize((width, height), Image.LANCZOS if area else Image.BILINEAR)
    out = np.asarray(im)
    if is_uint16 and out.dtype != np.uint16:
        out = out.astype(np.uint16)
    return out


def resize_to_max(arr: np.ndarray, max_dim: int, area: bool = True) -> tuple[np.ndarray, float]:
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return arr, 1.0
    scale = max_dim / float(longest)
    return resize(arr, int(round(w * scale)), int(round(h * scale)), area=area), scale


# --------------------------------------------------------------- tone curves
def mtf_stretch(
    x: np.ndarray,
    shadows: float = 0.0,
    highlights: float = 1.0,
    midtone: float = 0.5,
) -> np.ndarray:
    """PixInsight/Siril midtone-transfer-function stretch.

    ``x`` is normalised to ``(x - shadows) / (highlights - shadows)`` and
    clipped to ``0..1`` before the MTF

        y = ((m - 1) * x) / ((2m - 1) * x - m)

    is applied.  Values below the shadows point stay black; the branch near
    ``x == 0`` is handled explicitly so the division never produces NaNs.
    """
    arr = np.asarray(x, dtype=np.float32)
    low = float(shadows)
    high = float(highlights)
    if not np.isfinite(low):
        low = 0.0
    if not np.isfinite(high):
        high = 1.0
    span = high - low
    if span <= 1e-8:
        return np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 1.0).astype(np.float32)

    norm = np.clip((arr - low) / span, 0.0, 1.0)
    m = float(np.clip(midtone, 1e-4, 1.0 - 1e-4))
    numerator = (m - 1.0) * norm
    denominator = (2.0 * m - 1.0) * norm - m
    out = np.zeros_like(norm, dtype=np.float32)
    safe = np.abs(denominator) > 1e-12
    np.divide(numerator, denominator, out=out, where=safe)
    out = np.where(norm <= 1e-8, 0.0, out)
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def asinh_stretch(
    linear: np.ndarray,
    strength: float,
    black: float = 0.0,
    white: float = 1.0,
) -> np.ndarray:
    """Asinh stretch (Lupton et al. 2004); ``strength`` 0..100, 0 is identity.

    ``y = asinh(a x) / asinh(a)`` with ``a = 10 ** (2.5 * strength / 100)``.  All
    channels share one curve, so a grey sky stays grey and star colours keep
    their ratios until the shoulder compresses them.  It is monotonic and never
    clips the top of the range, which is what makes it usable as a linear
    deep-sky stretch rather than a preview.
    """
    x = np.asarray(linear, dtype=np.float32)
    s = float(np.clip(strength, 0.0, 100.0)) / 100.0
    low = float(np.clip(black, 0.0, 0.9))
    high = float(np.clip(white, low + 1e-4, 1.0))
    if low > 0.0 or high < 1.0:
        x = np.clip((x - low) / (high - low), 0.0, 1.0)
    else:
        x = np.clip(x, 0.0, 1.0)
    if s <= 0.0:
        return x.astype(np.float32, copy=False)
    a = float(10.0 ** (2.5 * s))
    return (np.arcsinh(a * x) / np.arcsinh(a)).astype(np.float32)


def target_midtone(x: float, target: float = 0.10) -> float:
    """Return the MTF ``m`` that maps normalised level ``x`` to ``target``.

    Inverts ``y = ((m-1)x) / ((2m-1)x - m)`` for ``m``:

        m = x * (y - 1) / (2*x*y - y - x)
    """
    level = float(np.clip(x, 0.0, 1.0))
    wanted = float(np.clip(target, 1e-4, 1.0 - 1e-4))
    if level <= 1e-6:
        return 0.5
    denominator = 2.0 * level * wanted - wanted - level
    if abs(denominator) <= 1e-12:
        return 0.5
    m = level * (wanted - 1.0) / denominator
    if not np.isfinite(m):
        return 0.5
    return float(np.clip(m, 1e-4, 1.0 - 1e-4))


def _soft_highlight_rolloff(
    x: np.ndarray, knee: float = 0.75, amount: float = 0.30
) -> np.ndarray:
    """Gently compress values above ``knee`` so stars keep a little headroom."""
    arr = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    knee = float(np.clip(knee, 0.0, 0.999))
    t = np.clip((arr - knee) / max(1e-6, 1.0 - knee), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    out = arr - amount * smooth * (arr - knee)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _display_stretch(rgb: np.ndarray, still: bool) -> np.ndarray:
    """Measured MTF display stretch for linear preview data."""
    sample = rgb[
        :: max(1, rgb.shape[0] // 256), :: max(1, rgb.shape[1] // 256)
    ]
    values = luma(sample).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 16:
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)

    if still:
        shadows, sky, highlights = np.percentile(values, [0.5, 20.0, 99.9])
        if highlights <= shadows + 1e-6:
            return np.clip(rgb, 0.0, 1.0).astype(np.float32)
        sky_norm = (sky - shadows) / (highlights - shadows)
        # The target is the final sRGB display value; convert it into the
        # linear value the MTF has to produce before the sRGB encode.
        display_target = 0.11
        if display_target <= 0.04045:
            target_linear = display_target / 12.92
        else:
            target_linear = float(
                np.power((display_target + 0.055) / 1.055, 2.4)
            )
        midtone = target_midtone(float(sky_norm), target_linear)
        out = mtf_stretch(rgb, shadows, highlights, midtone)
        return _soft_highlight_rolloff(out)

    shadows, highlights = np.percentile(values, [0.5, 99.85])
    if highlights <= shadows + 1e-6:
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)
    median = float(np.median(values))
    median_norm = (median - shadows) / (highlights - shadows)
    midtone = target_midtone(median_norm, 0.25)
    out = mtf_stretch(rgb, shadows, highlights, midtone)
    return _soft_highlight_rolloff(out, amount=0.20)


def preview_encode(
    img: np.ndarray,
    max_dim: int = 1400,
) -> np.ndarray:
    """Linear float image -> 8-bit sRGB preview with no stretch.

    This is the display transform that ``output.save_result`` applies (sRGB
    encode only), so a preview of already-developed stills matches the file
    instead of being brightened by a measured MTF stretch.
    """
    small, _ = resize_to_max(img, max_dim, area=True)
    if small.ndim == 2:
        rgb = np.repeat(small[..., None], 3, axis=2)
    else:
        rgb = small
    if rgb.size == 0:
        return np.zeros((2, 2, 3), np.uint8)
    rgb = np.asarray(rgb, dtype=np.float32)
    srgb = apply_color_space(np.clip(rgb, 0.0, 1.0), "srgb")
    return (np.clip(srgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def preview_from_linear(
    img: np.ndarray,
    max_dim: int = 1400,
    stretch: bool = True,
    still: bool = False,
) -> np.ndarray:
    """Linear float image -> 8-bit sRGB preview.

    ``stretch=True`` (RAW) auto-expands the histogram with a measured MTF
    stretch.  ``still=True`` applies a gentler measured display stretch that
    places the sky background around 0.11 sRGB.  A still preview call with
    ``stretch=False`` also gets the measured still stretch, because linear
    data would otherwise render as a flat grey rectangle.
    """
    small, _ = resize_to_max(img, max_dim, area=True)
    if small.ndim == 2:
        rgb = np.repeat(small[..., None], 3, axis=2)
    else:
        rgb = small
    if rgb.size == 0:
        return np.zeros((2, 2, 3), np.uint8)
    rgb = np.asarray(rgb, dtype=np.float32)
    # ``still`` wins when both flags are set; a non-stretched call is a still.
    rgb = _display_stretch(rgb, still=bool(still) or not bool(stretch))
    rgb = np.clip(rgb, 0.0, 1.0)
    srgb = apply_color_space(rgb, "srgb")
    return (np.clip(srgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)


# ----------------------------------------------------------------- dithering
def tpdf_dither(arr: np.ndarray, bits: int = 8, seed: int = 0) -> np.ndarray:
    """Add triangular ±1 LSB dither in output code space.

    The returned float array is clipped to ``0..1`` and is intended to be
    quantised to ``bits`` afterwards.  The noise is the difference of two
    independent uniforms (triangular PDF, peak-to-peak 2 LSB) and is fully
    deterministic for a given ``seed``.  Large images are processed in row
    chunks to keep peak memory bounded.
    """
    data = np.asarray(arr)
    out = np.clip(data.astype(np.float32, copy=True), 0.0, 1.0)
    levels = (1 << max(1, int(bits))) - 1
    step = 1.0 / float(levels)
    rng = np.random.default_rng(int(seed))

    height = out.shape[0]
    width = int(np.prod(out.shape[1:])) if out.ndim > 1 else 1
    chunk_rows = max(1, 4_000_000 // max(1, width))
    for start in range(0, height, chunk_rows):
        stop = min(height, start + chunk_rows)
        block = out[start:stop]
        a = rng.random(block.shape, dtype=np.float32)
        b = rng.random(block.shape, dtype=np.float32)
        block += (a - b) * step
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# -------------------------------------------------------------------- filters
def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    sigma = float(max(0.1, sigma))
    if cv2 is not None:
        ksize = (0, 0)
        if arr.ndim == 2:
            return cv2.GaussianBlur(arr, ksize, sigma, borderType=cv2.BORDER_REFLECT)
        out = cv2.GaussianBlur(arr, ksize, sigma, borderType=cv2.BORDER_REFLECT)
        return out
    if ndimage is not None:
        sig = [sigma] * arr.ndim if arr.ndim == 2 else [sigma, sigma, 0]
        return ndimage.gaussian_filter(arr, sig, mode="reflect")
    # crude fallback
    return arr


def median_blur(arr: np.ndarray, size: int = 3) -> np.ndarray:
    size = int(size) | 1
    if cv2 is not None:
        return cv2.medianBlur(arr, size)
    if ndimage is not None:
        sig = [size, size] if arr.ndim == 2 else [size, size, 1]
        return ndimage.median_filter(arr, size=sig, mode="reflect")
    return arr


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int,
                  eps: float) -> np.ndarray:
    """Edge-aware smoothing of ``src`` guided by ``guide`` (He et al.).

    Fast, linear-time and free of the halos a plain blur leaves: values are
    averaged inside a window only where the guide is locally flat, so real
    edges survive.  Used both to snap the sky mask onto branches and to knock
    the noise floor out of a stack without touching star cores.
    """
    if cv2 is None:  # pragma: no cover - cv2 is a hard dependency in practice
        return gaussian_blur(src, max(1.0, radius / 2.0))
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


def hot_pixel_clean(img: np.ndarray, strength: float = 5.0) -> np.ndarray:
    """Replace isolated hot/warm pixels using a 3x3 median comparison.

    ``img`` is float32 0..1 (or uint16, which is converted internally).
    Works on each channel, so coloured hot pixels are handled too.
    """
    was_u16 = img.dtype == np.uint16
    x = img.astype(np.float32) * (1.0 / 65535.0) if was_u16 else img.astype(np.float32)
    med = median_blur(x, 3)
    noise = float(np.median(np.abs(x - med)))
    thresh = max(0.02, strength * noise)
    diff = x - med
    mask = diff > thresh
    if not np.any(mask):
        return img
    out = x.copy()
    out[mask] = med[mask]
    if was_u16:
        return np.clip(out * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    return out


def half_bin(img: np.ndarray) -> np.ndarray:
    """Average 2x2 blocks, halving the resolution."""
    h, w = img.shape[:2]
    h -= h % 2
    w -= w % 2
    x = img[:h, :w]
    if x.ndim == 2:
        return x.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)).astype(x.dtype)
    return x.reshape(h // 2, 2, w // 2, 2, -1).mean(axis=(1, 3)).astype(x.dtype)


def smoothstep(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    if edge1 <= edge0:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
