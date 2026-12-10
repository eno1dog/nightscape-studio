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
    if arr.dtype == np.uint16:
        return arr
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


def preview_from_linear(
    img: np.ndarray, max_dim: int = 1400, stretch: bool = True
) -> np.ndarray:
    """Linear float image -> 8-bit sRGB preview.

    ``stretch`` auto-expands the histogram, which is what dark RAW frames need.
    Already-developed stills keep their own tonality instead.
    """
    small, _ = resize_to_max(img, max_dim, area=True)
    if small.ndim == 2:
        rgb = np.repeat(small[..., None], 3, axis=2)
    else:
        rgb = small
    if rgb.size == 0:
        return np.zeros((2, 2, 3), np.uint8)
    # robust display stretch so a dark RAW preview is never a black rectangle
    if stretch:
        sample = rgb[
            :: max(1, rgb.shape[0] // 200), :: max(1, rgb.shape[1] // 200)
        ]
        vals = sample.reshape(-1)
        lo, hi = np.percentile(vals, [0.5, 99.85])
        if hi - lo > 1e-6:
            rgb = (rgb - lo) / (hi - lo)
    rgb = np.clip(rgb, 0.0, 1.0)
    srgb = apply_color_space(rgb, "srgb")
    return (np.clip(srgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)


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
