"""Decoding RAW and standard image files into linear 16-bit RGB arrays."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from .config import RAW_EXTENSIONS, TIFF_EXTENSIONS
from .imageops import resize_to_max, to_u16

try:
    import rawpy
except Exception:  # pragma: no cover
    rawpy = None

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from PIL import Image, ExifTags


class ImageLoadError(RuntimeError):
    pass


def is_raw(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in RAW_EXTENSIONS


def is_tiff(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in TIFF_EXTENSIONS


def _read_tiff(path: str) -> np.ndarray:
    arr = None
    if tifffile is not None:
        try:
            arr = tifffile.imread(path)
        except Exception:
            arr = None
    if arr is None:
        arr = np.array(Image.open(path))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[0] < arr.shape[-1]:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[..., :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.uint16) * 257
    elif arr.dtype != np.uint16:
        if np.issubdtype(arr.dtype, np.floating):
            mx = float(np.nanmax(arr)) if arr.size else 1.0
            if mx <= 1.001:
                arr = arr * 65535.0
            else:
                arr = arr * (65535.0 / max(mx, 1e-6))
            arr = np.clip(arr, 0, 65535).astype(np.uint16)
        else:
            arr = to_u16(arr.astype(np.float32) / max(float(np.max(arr)), 1))
    if arr.dtype.byteorder == ">":
        arr = arr.astype(arr.dtype.newbyteorder("<"))
    return np.ascontiguousarray(arr)


def _normalise_still(arr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV-decoded still (BGR/BGRA/gray) to linear uint16 RGB."""
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] == 2:  # grayscale + alpha
            arr = np.repeat(arr[..., :1], 3, axis=2)
        elif arr.shape[2] >= 3:  # BGR / BGRA -> RGB
            arr = arr[..., :3][..., ::-1]

    if arr.dtype == np.uint8:
        arr = arr.astype(np.uint16) * 257
    elif arr.dtype != np.uint16:
        if np.issubdtype(arr.dtype, np.floating):
            mx = float(np.nanmax(arr)) if arr.size else 1.0
            scale = 65535.0 if mx <= 1.001 else 65535.0 / max(mx, 1e-6)
            arr = np.clip(arr * scale, 0, 65535).astype(np.uint16)
        else:
            arr = to_u16(arr.astype(np.float32) / max(float(np.max(arr)), 1))
    return np.ascontiguousarray(arr[..., :3])


def _read_still(path: str) -> np.ndarray:
    """Read JPEG/PNG/BMP, preserving 16-bit PNG data when OpenCV supports it."""
    if cv2 is not None:
        try:
            buf = np.fromfile(path, dtype=np.uint8)
            decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
        except Exception:
            decoded = None
        if decoded is not None:
            return _normalise_still(decoded)

    # Pillow fallback. `I;16` keeps 16-bit grayscale PNG precision.
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L"):
            arr = np.repeat(np.array(im)[..., None], 3, axis=2)
            return np.ascontiguousarray(arr.astype(np.uint16))
        if im.mode == "I":
            arr = np.clip(np.array(im), 0, 65535).astype(np.uint16)
            return np.ascontiguousarray(np.repeat(arr[..., None], 3, axis=2))
        arr = np.array(im.convert("RGB"))
    return np.ascontiguousarray(arr.astype(np.uint16) * 257)


def _read_raw(path: str, half_size: bool = False) -> np.ndarray:
    if rawpy is None:
        raise ImageLoadError(
            "rawpy is not installed, so RAW files cannot be decoded.\n"
            "Run: .venv/bin/pip install rawpy"
        )
    try:
        with rawpy.imread(path) as raw:
            kwargs: dict[str, Any] = dict(
                half_size=half_size,
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                gamma=(1, 1),
                output_color=rawpy.ColorSpace.sRGB,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            )
            try:
                kwargs["highlight_mode"] = rawpy.HighlightMode.Blend
                arr = raw.postprocess(**kwargs)
            except Exception:
                kwargs.pop("highlight_mode", None)
                try:
                    arr = raw.postprocess(**kwargs)
                except Exception:
                    kwargs["use_camera_wb"] = False
                    kwargs["use_auto_wb"] = True
                    arr = raw.postprocess(**kwargs)
    except ImageLoadError:
        raise
    except Exception as exc:
        raise ImageLoadError(f"Could not decode RAW file:\n{path}\n\n{exc}") from exc
    return np.ascontiguousarray(arr[..., :3])


def decode_image(
    path: str,
    half_size: bool = False,
    max_dim: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode ``path`` to a linear uint16 RGB array.

    RAW files use the camera white balance, a linear tone curve and 16 bits.
    Returns ``(array, info)``.
    """
    if not os.path.isfile(path):
        raise ImageLoadError(f"File not found:\n{path}")
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXTENSIONS:
        arr = _read_raw(path, half_size=half_size)
        israw = True
    elif ext in TIFF_EXTENSIONS:
        arr = _read_tiff(path)
        israw = False
    else:
        arr = _read_still(path)
        israw = False

    scale = 1.0
    if max_dim is not None and max(arr.shape[:2]) > max_dim:
        arr, scale = resize_to_max(arr, max_dim, area=True)

    info = {
        "path": path,
        "name": os.path.basename(path),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "is_raw": israw,
        "scale": scale,
    }
    return arr, info


def read_exif(path: str) -> dict[str, Any]:
    """Best-effort EXIF summary (used for suggestions and metadata)."""
    out: dict[str, Any] = {}
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return out
            data = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            out["camera"] = str(data.get("Model", "")).strip()
            out["lens"] = str(data.get("LensModel", "")).strip()
            exposure = data.get("ExposureTime")
            if exposure is not None:
                try:
                    out["exposure"] = float(exposure)
                except Exception:
                    pass
            iso = data.get("ISOSpeedRatings") or data.get("PhotographicSensitivity")
            if iso:
                try:
                    out["iso"] = int(iso)
                except Exception:
                    pass
            out["datetime"] = str(data.get("DateTimeOriginal", ""))
    except Exception:
        pass
    return out
