"""Minimal FITS reader/writer for deep-sky interchange.

Only what an imaging pipeline needs: one image HDU, BITPIX 8/16/32/64 and
-32/-64, big-endian data, ``BSCALE``/``BZERO``, and preservation of the
``WCS`` keyword block.  It deliberately does not implement tables, random
groups or tiled compression; those belong in Astropy, which is an optional
dependency of the app.
"""

from __future__ import annotations

import math
import os

import numpy as np

BLOCK = 2880
CARD = 80

# A header that never reaches END is malformed.  Without this cap a small
# misnamed file (or a crafted one) makes the scanner read the whole file, and
# re-searching the accumulated header on every block makes that quadratic.
MAX_HEADER_BYTES = 1 << 20          # ~1 MiB, over 13k header cards
_END_CARD = b"END" + b" " * 77

# A single image bigger than this is refused before any data allocation.  It is
# far above any real sensor while still keeping a hostile header from asking
# the process for tens of gigabytes.
MAX_IMAGE_PIXELS = 300_000_000

_BITPIX = {
    8: np.dtype(">u1"),
    16: np.dtype(">i2"),
    32: np.dtype(">i4"),
    64: np.dtype(">i8"),
    -32: np.dtype(">f4"),
    -64: np.dtype(">f8"),
}

WCS_KEYS = (
    "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRPIX1", "CRPIX2",
    "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
    "CDELT1", "CDELT2", "CROTA1", "CROTA2", "PC1_1", "PC1_2",
    "PC2_1", "PC2_2", "EQUINOX", "RADESYS", "OBJECT", "DATE-OBS",
    "EXPTIME", "GAIN", "CCD-TEMP", "INSTRUME", "TELESCOP", "FILTER",
    "BAYERPAT", "XBAYROFF", "YBAYROFF",
)


class FitsError(RuntimeError):
    pass


def is_fits(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in (".fit", ".fits", ".fts")


def _parse_value(text: str):
    text = text.strip()
    if not text:
        return None
    if text.startswith("'"):
        end = text.find("'", 1)
        value = text[1:end] if end > 0 else text[1:]
        return value.rstrip()
    head = text.split("/")[0].strip()
    if head in ("T", "F"):
        return head == "T"
    try:
        if any(c in head for c in ".eEdD"):
            return float(head.replace("D", "E").replace("d", "e"))
        return int(head)
    except ValueError:
        return head


def _read_header(handle) -> dict:
    cards = bytearray()
    while True:
        if len(cards) >= MAX_HEADER_BYTES:
            raise FitsError(
                "The FITS header has no END card within "
                f"{MAX_HEADER_BYTES // 1024} KiB; refusing to scan further.")
        block = handle.read(BLOCK)
        if len(block) < BLOCK:
            raise FitsError("The FITS header is truncated.")
        start = len(cards)
        cards.extend(block)
        # Cards are 80 bytes and a block is 36 cards, so END can never straddle
        # a block boundary.  Searching only the new block keeps scanning
        # linear instead of rescanning the whole header on every read.
        if cards.find(_END_CARD, max(0, start - CARD)) != -1:
            break
    header: dict = {}
    for offset in range(0, len(cards), CARD):
        card = bytes(cards[offset:offset + CARD])
        key = card[:8].decode("ascii", "replace").strip()
        if not key:
            continue
        if key == "END":
            break
        if card[8:10] == b"= ":
            header[key] = _parse_value(card[10:].decode("ascii", "replace"))
        elif key in ("COMMENT", "HISTORY"):
            header.setdefault(key, []).append(
                card[8:].decode("ascii", "replace").rstrip())
    return header


def _header_int(header: dict, key: str, default: int = 0) -> int:
    """Read a numeric FITS card, reporting the keyword instead of a traceback."""
    value = header.get(key, default)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FitsError(
            f"FITS header {key} is not a whole number ({value!r}).") from exc


def _header_float(header: dict, key: str, default: float = 0.0) -> float:
    value = header.get(key, default)
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FitsError(
            f"FITS header {key} is not a number ({value!r}).") from exc
    if not math.isfinite(number):
        raise FitsError(f"FITS header {key} is not a finite number.")
    return number


def _skip_hdu(handle, header: dict):
    """Move the file pointer past this HDU's data (used for empty primaries)."""
    naxis = _header_int(header, "NAXIS", 0)
    if naxis == 0:
        return
    if naxis < 0:
        raise FitsError(f"Invalid FITS NAXIS {naxis}.")
    bitpix = _header_int(header, "BITPIX", 0)
    if bitpix not in _BITPIX:
        raise FitsError(f"Unsupported FITS BITPIX {bitpix}.")
    count = 1
    for axis in range(1, naxis + 1):
        length = _header_int(header, f"NAXIS{axis}", 0)
        if length < 0:
            raise FitsError(f"Invalid FITS NAXIS{axis} {length}.")
        count *= length
    if count > MAX_IMAGE_PIXELS:
        raise FitsError(
            f"FITS HDU declares {count:,} pixels, over the "
            f"{MAX_IMAGE_PIXELS:,} pixel safety limit.")
    nbytes = count * abs(bitpix) // 8
    handle.seek(nbytes + (-nbytes) % BLOCK, os.SEEK_CUR)


def read_header(path: str) -> dict:
    """Read only the primary header of a FITS file (cheap metadata pass)."""
    with open(path, "rb") as handle:
        return _read_header(handle)


def read_fits(path: str) -> tuple[np.ndarray, dict]:
    """Read the first image HDU and return ``(float32 array, header)``."""
    with open(path, "rb") as handle:
        header = _read_header(handle)
        while _header_int(header, "NAXIS", 0) <= 0:
            _skip_hdu(handle, header)
            if not handle.read(1):
                raise FitsError("This FITS file has no image data.")
            handle.seek(-1, os.SEEK_CUR)
            header = _read_header(handle)
        bitpix = _header_int(header, "BITPIX", 0)
        dtype = _BITPIX.get(bitpix)
        if dtype is None:
            raise FitsError(f"Unsupported FITS BITPIX {bitpix}.")
        naxis = _header_int(header, "NAXIS", 0)
        if naxis not in (2, 3):
            raise FitsError(
                f"FITS image has {naxis} axes; only 2-D images and 3-D "
                "colour cubes are supported.")
        shape = tuple(_header_int(header, f"NAXIS{i}", 0)
                      for i in range(naxis, 0, -1))
        if any(length <= 0 for length in shape):
            raise FitsError(f"Invalid FITS image dimensions {shape}.")
        count = math.prod(shape)
        if count > MAX_IMAGE_PIXELS:
            raise FitsError(
                f"FITS image is {shape} ({count:,} pixels), over the "
                f"{MAX_IMAGE_PIXELS:,} pixel safety limit.")
        raw = handle.read(count * dtype.itemsize)
        if len(raw) < count * dtype.itemsize:
            raise FitsError("The FITS data block is truncated.")
        data = np.frombuffer(raw, dtype=dtype).reshape(shape).astype(np.float32)
    bscale = _header_float(header, "BSCALE", 1.0)
    bzero = _header_float(header, "BZERO", 0.0)
    if bscale == 0.0:
        raise FitsError("FITS header BSCALE is zero.")
    if bscale != 1.0 or bzero != 0.0:
        data = data * bscale + bzero
    data = _to_rgb_planes(data)
    return np.ascontiguousarray(data, dtype=np.float32), header


def _to_rgb_planes(data: np.ndarray) -> np.ndarray:
    """Normalise decoded FITS data to an ``(H, W, 3)`` float array.

    FITS stores colour planes first, ``(3, H, W)``, but some writers and all
    of our internal arrays use ``(H, W, 3)``.  A leading singleton axis (a
    single-plane cube) is squeezed.  Anything else is rejected instead of
    being silently sliced into a wrong-shaped or transposed image.
    """
    if data.ndim == 2:
        return np.repeat(data[..., None], 3, axis=2)
    if data.ndim != 3:
        raise FitsError(
            f"Unsupported FITS image shape {data.shape}; expected 2-D data or "
            "a 3-D colour cube.")
    if data.shape[0] == 1:                     # (1, H, W) single frame
        return np.repeat(data[0][..., None], 3, axis=2)
    if data.shape[-1] in (1, 3, 4):            # (H, W, C)
        planes = data
    elif data.shape[0] in (3, 4):              # (C, H, W)
        planes = np.transpose(data, (1, 2, 0))
    else:
        raise FitsError(
            f"Unsupported FITS image shape {data.shape}; expected 2-D data, "
            "(H, W, 3) or (3, H, W).")
    if planes.shape[2] == 1:
        return np.repeat(planes, 3, axis=2)
    return planes[..., :3]


def _card(key: str, value=None) -> bytes:
    key = key.upper()[:8].ljust(8)
    if value is None:
        return (key + " " * 72)[:CARD].encode("ascii", "replace")
    if isinstance(value, bool):
        text = "T" if value else "F"
        body = f"= {text:>20}"
    elif isinstance(value, (int, np.integer)):
        body = f"= {int(value):>20d}"
    elif isinstance(value, (float, np.floating)):
        body = f"= {float(value):>20.10G}"
    else:
        text = str(value).replace("'", "''")
        body = f"= '{text:<18}'"
    return (key + body).ljust(CARD)[:CARD].encode("ascii", "replace")


def write_fits(path: str, array: np.ndarray, header: dict | None = None,
               float32: bool = True) -> str:
    """Write a 2-D or RGB image as a primary FITS HDU.

    Scene-linear float data is written as BITPIX -32 by default; pass
    ``float32=False`` for unsigned 16-bit data (stored with the standard
    ``BZERO=32768`` offset).
    """
    data = np.asarray(array)
    if data.ndim == 2:
        planes = data[..., None]
    elif data.ndim != 3:
        raise FitsError("FITS output expects a 2-D or RGB image.")
    elif data.shape[0] == 1:                    # (1, H, W) single frame
        planes = data[0][..., None]
    elif data.shape[-1] in (1, 3, 4):           # (H, W, C)
        planes = data[..., :3]
    elif data.shape[0] in (3, 4):               # (C, H, W)
        planes = np.transpose(data, (1, 2, 0))[..., :3]
    else:
        raise FitsError(
            f"Unsupported FITS output shape {data.shape}; expected a 2-D "
            "image, (H, W, 3) or (3, H, W).")
    h, w, channels = planes.shape
    if float32:
        scaled = np.clip(planes.astype(np.float32), 0.0, 1.0)
        bitpix = -32
        payload = np.moveaxis(scaled, -1, 0).astype(">f4")
        bzero = 0.0
    else:
        values = np.clip(planes.astype(np.float32) * 65535.0 + 0.5, 0, 65535)
        bitpix = 16
        payload = (values.astype(np.int32) - 32768).astype(">i2")
        payload = np.moveaxis(payload, -1, 0)
        bzero = 32768.0

    cards = [
        _card("SIMPLE", True), _card("BITPIX", bitpix),
        _card("NAXIS", 3 if channels > 1 else 2),
        _card("NAXIS1", w), _card("NAXIS2", h),
    ]
    if channels > 1:
        cards.append(_card("NAXIS3", channels))
    cards.extend([_card("BSCALE", 1.0), _card("BZERO", bzero)])
    if header:
        for key in WCS_KEYS:
            if key in header and header[key] not in (None, ""):
                cards.append(_card(key, header[key]))
        for key in ("COMMENT", "HISTORY"):
            for line in header.get(key, [])[:20]:
                cards.append((key.ljust(8) + str(line)).ljust(CARD)
                             .encode("ascii", "replace")[:CARD])
    cards.append(_card("END"))
    head = b"".join(cards)
    head += b" " * ((-len(head)) % BLOCK)

    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    from .fileio import atomic_write
    with atomic_write(path) as tmp:
        with open(tmp, "wb") as handle:
            handle.write(head)
            raw = payload.tobytes(order="C")
            handle.write(raw)
            handle.write(b"\0" * ((-len(raw)) % BLOCK))
    return path
