"""Saving 16-bit TIFF and 8-bit JPEG results."""

from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
from PIL import Image

from .config import APP_NAME, APP_VERSION
from .imageops import apply_color_space

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None


def ensure_extension(path: str, fmt: str) -> str:
    ext = ".tif" if fmt == "tiff" else ".jpg"
    root, current = os.path.splitext(path)
    if current.lower() not in (".tif", ".tiff", ".jpg", ".jpeg"):
        return path + ext
    if fmt == "tiff" and current.lower() not in (".tif", ".tiff"):
        return root + ext
    if fmt == "jpeg" and current.lower() not in (".jpg", ".jpeg"):
        return root + ext
    return path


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

    TIFF is 16-bit; JPEG is 8-bit with the chosen colour space baked in.
    Already-developed still frames are stacked in linear light, so an 8-bit
    output needs one measured display stretch or it would look almost black.
    """
    path = ensure_extension(path, settings.output_format)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if still and settings.output_format != "tiff":
        try:
            from .develop import auto_stretch_linear
            img = auto_stretch_linear(np.clip(img, 0.0, 1.0))
            settings = dataclasses.replace(settings, color_space="linear")
        except Exception:
            pass
    encoded = apply_color_space(np.clip(img, 0.0, 1.0), settings.color_space)
    if settings.output_format == "tiff":
        data = np.clip(encoded * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        if tifffile is not None:
            tifffile.imwrite(
                path,
                np.ascontiguousarray(data[..., :3]),
                photometric="rgb",
                resolution=(300, 300),
                description=_description(settings),
            )
        else:
            Image.fromarray(data).save(path, compression="tiff_deflate")
    else:
        data8 = np.clip(encoded * 255.0 + 0.5, 0, 255).astype(np.uint8)
        im = Image.fromarray(np.ascontiguousarray(data8[..., :3]), mode="RGB")
        exif = im.getexif()
        try:
            exif[0x010E] = _description(settings)  # ImageDescription
        except Exception:
            pass
        im.save(path, quality=96, subsampling=0, exif=exif, dpi=(300, 300))
    return path
