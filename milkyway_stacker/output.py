"""Saving stacked results: 16-bit TIFF, 8-bit TIFF, JPEG and PNG.

There is exactly **one** tone path here.  ``save_result`` receives scene-linear
data, encodes it once for the chosen colour space and writes it.  Formats do
not change the picture: a 16-bit TIFF and a JPEG of the same stack differ only
in precision and compression, never in brightness.

Every file is written atomically (see :mod:`milkyway_stacker.fileio`), so a
cancelled or failed save can never damage an existing export.
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image, PngImagePlugin

from .config import APP_NAME, APP_VERSION
from .fileio import atomic_write
from .imageops import apply_color_space, tpdf_dither
from .tifftags import extra_tags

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
    "fits": ".fits",
}

_IMAGE_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp",
                   ".fit", ".fits", ".fts"}


class OutputError(RuntimeError):
    """Raised when a result cannot be written."""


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


def save_linear_tiff(arr16: np.ndarray, path: str, description: str = "") -> str:
    """Write a 16-bit linear RGB TIFF without any tone curve."""
    data = np.ascontiguousarray(np.asarray(arr16)[..., :3])
    with atomic_write(path) as tmp:
        if tifffile is not None:
            tifffile.imwrite(
                tmp,
                data,
                photometric="rgb",
                resolution=(300, 300),
                description=description or None,
                extratags=extra_tags(None, True),
            )
        else:  # pragma: no cover - minimal install
            Image.fromarray(data).save(tmp, compression="tiff_deflate")
    return path


def save_result(img: np.ndarray, path: str, settings, *, still: bool = False,
                wcs=None) -> str:
    """Encode a scene-linear float image once and write it to ``path``.

    ``settings.output_format`` selects 16-bit TIFF, 8-bit TIFF, JPEG or PNG.
    8-bit output is triangular-PDF dithered; 16-bit output is never dithered.
    ``still`` is kept for callers that distinguish already-developed input, but
    it no longer changes the picture: the same stack must look the same in
    every format.

    ``wcs`` is an optional :class:`~milkyway_stacker.wcs.Wcs` describing the
    output grid.  It is written into a FITS export (and ignored by the raster
    formats, which have no standard place for it).
    """
    fmt = (getattr(settings, "output_format", "tiff") or "tiff").lower()
    if fmt not in _FORMAT_EXTENSION:
        fmt = "tiff"
    space = getattr(settings, "color_space", "srgb")
    if space not in ("srgb", "linear"):
        space = "srgb"
    if fmt == "fits":
        # FITS is scene-linear interchange: write the linear stack, never the
        # sRGB-encoded display copy.
        from .fitsio import write_fits
        path = ensure_extension(path, fmt)
        header = wcs.to_header() if wcs is not None else None
        if header is not None:
            header = dict(header)
            header["HISTORY"] = [
                f"Stacked by {APP_NAME} {APP_VERSION}",
                f"{settings.describe()}",
            ]
        return write_fits(
            path, np.clip(np.asarray(img, np.float32), 0.0, 1.0),
            header=header, float32=True)
    if space == "linear" and fmt != "tiff":
        raise OutputError(
            "Linear output needs 16-bit TIFF or FITS: 8-bit formats cannot "
            "hold a linear tone curve without posterising the sky."
        )
    path = ensure_extension(path, fmt)
    encoded = apply_color_space(np.clip(np.asarray(img, np.float32), 0.0, 1.0), space)
    # Only sRGB output may carry the sRGB profile: a linear file tagged as sRGB
    # would be un-encoded again by a colour-managed viewer.
    icc = _srgb_icc_profile() if space == "srgb" else None
    description = _description(settings)
    linear = space == "linear"

    with atomic_write(path) as tmp:
        if fmt == "tiff":
            data = np.clip(encoded * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
            data = np.ascontiguousarray(data[..., :3])
            if tifffile is not None:
                tifffile.imwrite(
                    tmp,
                    data,
                    photometric="rgb",
                    resolution=(300, 300),
                    description=description,
                    extratags=extra_tags(icc, linear),
                )
            else:  # pragma: no cover - minimal install
                kwargs = {"icc_profile": icc} if icc is not None else {}
                Image.fromarray(data).save(
                    tmp, compression="tiff_deflate", **kwargs
                )
            return path

        dithered = tpdf_dither(encoded)
        data8 = np.ascontiguousarray(
            np.clip(dithered * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., :3]
        )

        if fmt == "tiff8":
            if tifffile is not None:
                tifffile.imwrite(
                    tmp,
                    data8,
                    photometric="rgb",
                    resolution=(300, 300),
                    compression="deflate",
                    description=description,
                    extratags=extra_tags(icc, False),
                )
            else:  # pragma: no cover - minimal install
                kwargs = {"icc_profile": icc} if icc is not None else {}
                Image.fromarray(data8).save(
                    tmp, compression="tiff_deflate", **kwargs
                )
            return path

        im = Image.fromarray(data8, mode="RGB")
        if fmt == "png":
            info = PngImagePlugin.PngInfo()
            info.add_text("Description", description)
            kwargs = {"icc_profile": icc} if icc is not None else {}
            im.save(tmp, optimize=True, pnginfo=info, **kwargs)
            return path

        exif = im.getexif()
        try:
            exif[0x010E] = description  # ImageDescription
        except Exception:
            pass
        quality = int(np.clip(getattr(settings, "jpeg_quality", 95), 1, 100))
        kwargs = {"icc_profile": icc} if icc is not None else {}
        im.save(
            tmp,
            format="JPEG",
            quality=quality,
            subsampling=0,
            progressive=True,
            exif=exif,
            dpi=(300, 300),
            **kwargs,
        )
    return path
