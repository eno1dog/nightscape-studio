"""Decoding RAW and standard image files into linear 16-bit RGB arrays."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from .config import FITS_EXTENSIONS, RAW_EXTENSIONS, TIFF_EXTENSIONS
from .fitsio import FitsError, read_fits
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


def _tiff_transfer(path: str, eight_bit: bool) -> str:
    """Decide whether a TIFF holds encoded sRGB or scene-linear samples.

    Policy: an identity transfer table (tag 301) or a float/16-bit file with
    no colour tag is treated as linear; an embedded ICC profile, a non-identity
    transfer table, or any 8-bit file is treated as sRGB.  This lets our tagged
    linear masters and scientific TIFFs pass through untouched while a normal
    photo TIFF is linearised exactly once.
    """
    try:
        if tifffile is not None:
            with tifffile.TiffFile(path) as handle:
                page = handle.pages[0]
                tags = page.tags
                transfer = tags.get(301)
                if transfer is not None:
                    values = np.asarray(transfer.value).reshape(-1)
                    if values.size % 3 == 0:
                        levels = values.size // 3
                        ramp = np.arange(levels, dtype=values.dtype)
                        if levels in (256, 65536) and all(
                            np.array_equal(values[i * levels:(i + 1) * levels], ramp)
                            for i in range(3)
                        ):
                            return "linear"
                    return "srgb"
                if 34675 in tags:  # ICC profile
                    return "srgb"
    except Exception:
        pass
    return "srgb" if eight_bit else "linear"


def _read_tiff(path: str) -> tuple[np.ndarray, bool]:
    """Read a TIFF and say whether its samples are scene-linear."""
    arr = None
    # Pillow first for colour models tifffile returns as raw samples.
    try:
        with Image.open(path) as im:
            if im.mode in ("P", "CMYK", "YCbCr", "LAB", "1"):
                arr = np.array(im.convert("RGB"))
    except Exception:
        arr = None
    if arr is None and tifffile is not None:
        try:
            arr = tifffile.imread(path)
        except Exception:
            arr = None
    if arr is None:
        arr = np.array(Image.open(path).convert("RGB"))
    was_float = np.issubdtype(np.asarray(arr).dtype, np.floating)
    eight_bit = np.asarray(arr).dtype == np.uint8
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[0] < arr.shape[-1]:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[..., :3]
    elif arr.ndim == 3 and arr.shape[2] == 2:  # grayscale + alpha
        arr = np.repeat(arr[..., :1], 3, axis=2)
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
    linear = True
    if not was_float:
        linear = _tiff_transfer(path, eight_bit) == "linear"
        if not linear:
            arr = _srgb_to_linear16(arr)
    return _apply_orientation(
        np.ascontiguousarray(arr), _exif_orientation(path)), linear


def _read_fits_frame(path: str) -> tuple[np.ndarray, dict]:
    """Read a FITS image into linear uint16 plus its header.

    FITS samples are scene-linear by definition.  Data already in 16-bit ADU
    range is kept; float data in 0..1 is scaled up, and anything brighter is
    normalised to its own peak so a 32-bit master still stacks.
    """
    try:
        data, header = read_fits(path)
    except FitsError as exc:
        raise ImageLoadError(f"Could not read FITS file:\n{path}\n\n{exc}") from exc
    x = np.nan_to_num(
        np.asarray(data, dtype=np.float32),
        nan=0.0, posinf=65535.0, neginf=0.0,
    )
    peak = float(np.max(x)) if x.size else 0.0
    if peak <= 1.001:
        x = x * 65535.0
    elif peak > 65535.0:
        x = x * (65535.0 / peak)
    arr = np.clip(x + 0.5, 0, 65535).astype(np.uint16)
    return np.ascontiguousarray(arr), header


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


def _exif_orientation(path: str) -> int:
    """Return the EXIF orientation tag (1..8), defaulting to 1."""
    try:
        with Image.open(path) as im:
            return int(im.getexif().get(274, 1) or 1)
    except Exception:
        return 1


def _apply_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
    """Rotate/flip a decoded array so it matches the camera orientation."""
    if orientation == 2:
        arr = arr[:, ::-1]
    elif orientation == 3:
        arr = arr[::-1, ::-1]
    elif orientation == 4:
        arr = arr[::-1]
    elif orientation == 5:
        arr = np.swapaxes(arr, 0, 1)
    elif orientation == 6:
        arr = np.rot90(arr, k=-1)
    elif orientation == 7:
        arr = np.swapaxes(arr, 0, 1)[::-1, ::-1]
    elif orientation == 8:
        arr = np.rot90(arr, k=1)
    return np.ascontiguousarray(arr)


_SRGB_TO_LINEAR16: np.ndarray | None = None
_SRGB8_TO_LINEAR16: np.ndarray | None = None


def _srgb16_lut() -> np.ndarray:
    """256 KiB table mapping every 16-bit sRGB code to linear uint16."""
    global _SRGB_TO_LINEAR16
    if _SRGB_TO_LINEAR16 is None:
        x = np.arange(65536, dtype=np.float32) * (1.0 / 65535.0)
        lin = np.where(
            x <= 0.04045,
            x / 12.92,
            np.power((x + 0.055) / 1.055, 2.4),
        )
        _SRGB_TO_LINEAR16 = np.clip(
            lin * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    return _SRGB_TO_LINEAR16


def _srgb8_to_linear16(arr: np.ndarray) -> np.ndarray:
    """8-bit sRGB code -> linear uint16 through a 256-entry table.

    Stills decoded from JPEG are 8-bit, so gathering through the 16-bit table
    is pure waste: it needs an intermediate uint16 copy of the whole frame.
    Every 257th entry of the 16-bit table is the value for code ``k * 257``,
    which is exactly ``k / 255``, so this is bit-identical to expanding first
    and then using the full table.
    """
    global _SRGB8_TO_LINEAR16
    if _SRGB8_TO_LINEAR16 is None:
        _SRGB8_TO_LINEAR16 = np.ascontiguousarray(_srgb16_lut()[::257])
    return _SRGB8_TO_LINEAR16[arr]


def _srgb_to_linear16(arr: np.ndarray) -> np.ndarray:
    """sRGB-encoded uint16 still -> linear-light uint16.

    A 16-bit lookup table keeps this to one gather per pixel: a 61 MP frame
    would otherwise need two float32 temporaries and a ``power`` over 180 M
    values, which dominates loading time for a long stills sequence.
    """
    data = np.asarray(arr)
    if data.dtype != np.uint16:
        data = np.clip(data, 0, 65535).astype(np.uint16)
    return _srgb16_lut()[data]


def _read_still(path: str) -> np.ndarray:
    """Read JPEG/PNG/BMP as **linear-light uint16** RGB.

    Still formats are sRGB-encoded, so the transfer curve is removed here, at
    the door: everything downstream works in linear light.

    Deliberately a full decode even for previews: a reduced DCT decode is only
    ~120 ms cheaper per frame and throws away a third of the high-frequency
    detail at 1/4 scale, which visibly softens stars in the preview the user
    judges the stack by.
    """
    orientation = _exif_orientation(path)
    if cv2 is not None:
        try:
            buf = np.fromfile(path, dtype=np.uint8)
            flags = cv2.IMREAD_UNCHANGED | getattr(
                cv2, "IMREAD_IGNORE_ORIENTATION", 128)
            decoded = cv2.imdecode(buf, flags) if buf.size else None
        except Exception:
            decoded = None
        if decoded is not None:
            if (
                decoded.dtype == np.uint8
                and decoded.ndim == 3
                and decoded.shape[2] == 3
            ):
                rgb8 = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
                return _apply_orientation(
                    _srgb8_to_linear16(rgb8), orientation)
            return _apply_orientation(
                _srgb_to_linear16(_normalise_still(decoded)), orientation)

    # Pillow fallback. `I;16` keeps 16-bit grayscale PNG precision.
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L"):
            arr = np.repeat(np.array(im)[..., None], 3, axis=2)
            return _apply_orientation(
                _srgb_to_linear16(arr.astype(np.uint16)), orientation)
        if im.mode == "I":
            arr = np.clip(np.array(im), 0, 65535).astype(np.uint16)
            arr = np.repeat(arr[..., None], 3, axis=2)
            return _apply_orientation(_srgb_to_linear16(arr), orientation)
        arr = np.array(im.convert("RGB"))
    return _apply_orientation(_srgb8_to_linear16(arr), orientation)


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
    header: dict | None = None
    if ext in RAW_EXTENSIONS:
        arr = _read_raw(path, half_size=half_size)
        israw = True
        linear = True
    elif ext in TIFF_EXTENSIONS:
        arr, linear = _read_tiff(path)
        israw = False
    elif ext in FITS_EXTENSIONS:
        arr, header = _read_fits_frame(path)
        israw = False
        linear = True
    else:
        # ``_read_still`` already removed the sRGB transfer curve: stacking and
        # develop math work in linear light.
        arr = _read_still(path)
        israw = False
        linear = False

    scale = 1.0
    if max_dim is not None and max(arr.shape[:2]) > max_dim:
        arr, scale = resize_to_max(arr, max_dim, area=True)

    info = {
        "path": path,
        "name": os.path.basename(path),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "is_raw": israw,
        "linear": linear,
        "scale": scale,
    }
    if header is not None:
        info["fits_header"] = header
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
            # Some bodies record the sensor/ambient temperature in EXIF; a dark
            # library is only useful if it can be matched on it.
            for key in ("Temperature", "AmbientTemperature", "SensorTemperature"):
                temp = data.get(key)
                if temp is None:
                    continue
                try:
                    if isinstance(temp, tuple):
                        value = float(temp[0])
                        den = float(temp[1]) if len(temp) > 1 else 0.0
                        if den not in (0.0,):
                            value /= den
                        out["temperature"] = value
                    else:
                        out["temperature"] = float(temp)
                    break
                except Exception:
                    continue
    except Exception:
        pass
    return out
