"""Saving 16-bit TIFF and 8-bit JPEG results."""

from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
from PIL import Image

from .config import APP_NAME, APP_VERSION
from .imageops import apply_color_space, tpdf_dither

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None

try:  # pragma: no cover - ImageCms is present in normal Pillow installs
    from .export import _srgb_icc_profile
except Exception:  # pragma: no cover
    def _srgb_icc_profile() -> bytes | None:
        return None


_FORMAT_EXTENSION = {
    "tiff": ".tif",
    "tiff8": ".tif",
    "jpeg": ".jpg",
    "png": ".png",
}

_IMAGE_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}


def format_extension(fmt: str) -> str:
    """File extension for one of the ``OUTPUT_FORMATS`` keys."""
    return _FORMAT_EXTENSION.get((fmt or "").lower(), ".tif")


def ensure_extension(path: str, fmt: str) -> str:
    """Return ``path`` with the extension that belongs to ``fmt``."""
    fmt = (fmt or "tiff").lower()
    if fmt not in _FORMAT_EXTENSION:
        fmt = "tiff"
    ext = _FORMAT_EXTENSION[fmt]
    root, current = os.path.splitext(path)
    low = current.lower()
    wanted = {".tif", ".tiff"} if ext == ".tif" else {ext}
    if low in wanted:
        return path
    if low in _IMAGE_SUFFIXES:
        return root + ext
    return path + ext


def _description(settings) -> str:
    return (
        f"{APP_NAME} {APP_VERSION} | {settings.describe()} | "
        + json.dumps(settings.to_dict(), separators=(",", ":"))
    )


def save_linear_tiff(arr16: np.ndarray, path: str) -> str:
    """Write a 16-bit linear RGB TIFF without any tone curve."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    data = np.ascontiguousarray(arr16[..., :3])
    if tifffile is not None:
        tifffile.imwrite(path, data, photometric="rgb", resolution=(300, 300))
    else:
        Image.fromarray(data).save(path, compression="tiff_deflate")
    return path


def save_result(img: np.ndarray, path: str, settings, *, still: bool = False) -> str:
    """Encode a linear float image and write it to ``path``.

    ``settings.output_format`` selects 16-bit TIFF, 8-bit TIFF, JPEG or PNG.
    8-bit output is triangular-PDF dithered and carries the sRGB ICC profile
    when the chosen colour space is sRGB.  Already-developed still frames are
    stacked in linear light, so an 8-bit output needs one measured display
    stretch or it would look almost black.
    """
    fmt = (getattr(settings, "output_format", "tiff") or "tiff").lower()
    if fmt not in _FORMAT_EXTENSION:
        fmt = "tiff"
    path = ensure_extension(path, fmt)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if still and fmt != "tiff":
        try:
            from .develop import auto_stretch_linear
            img = auto_stretch_linear(np.clip(img, 0.0, 1.0))
            settings = dataclasses.replace(settings, color_space="linear")
        except Exception:
            pass

    space = getattr(settings, "color_space", "srgb")
    encoded = apply_color_space(np.clip(img, 0.0, 1.0), space)
    # Only sRGB output may carry the sRGB profile: a linear or Adobe-encoded
    # file tagged as sRGB would be un-encoded again by a colour-managed viewer.
    icc = _srgb_icc_profile() if space == "srgb" else None
    description = _description(settings)

    if fmt == "tiff":
        # 16-bit output keeps full precision: never dither before quantising.
        data = np.clip(encoded * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        data = np.ascontiguousarray(data[..., :3])
        if tifffile is not None:
            extra = (
                [(34675, "B", len(icc), icc, True)] if icc is not None else None
            )
            tifffile.imwrite(
                path,
                data,
                photometric="rgb",
                resolution=(300, 300),
                description=description,
                extratags=extra,
            )
        else:
            kwargs = {"icc_profile": icc} if icc is not None else {}
            Image.fromarray(data).save(
                path, compression="tiff_deflate", **kwargs
            )
        return path

    dithered = tpdf_dither(encoded)
    data8 = np.ascontiguousarray(
        np.clip(dithered * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., :3]
    )

    if fmt == "tiff8":
        kwargs = {"icc_profile": icc} if icc is not None else {}
        Image.fromarray(data8).save(
            path, compression="tiff_deflate", **kwargs
        )
        return path

    im = Image.fromarray(data8, mode="RGB")
    if fmt == "png":
        kwargs = {"icc_profile": icc} if icc is not None else {}
        im.save(path, optimize=True, **kwargs)
        return path

    exif = im.getexif()
    try:
        exif[0x010E] = description  # ImageDescription
    except Exception:
        pass
    quality = int(np.clip(getattr(settings, "jpeg_quality", 95), 1, 100))
    kwargs = {"icc_profile": icc} if icc is not None else {}
    im.save(
        path,
        quality=quality,
        subsampling=0,
        progressive=True,
        exif=exif,
        dpi=(300, 300),
        **kwargs,
    )
    return path
