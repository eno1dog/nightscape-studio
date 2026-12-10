"""Saved-result formats: extension, real encoder, dither and ICC tagging.

Run with:  .venv/bin/python tests/test_output.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.config import StackSettings
from milkyway_stacker.imageops import to_u16
from milkyway_stacker.output import ensure_extension, format_extension, save_result

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None


def _gradient(h: int = 64, w: int = 96) -> np.ndarray:
    """A linear-light image with a smooth sky gradient and a few stars."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lum = 0.02 + 0.10 * (yy / h) + 0.03 * (xx / w)
    img = np.repeat(lum[..., None], 3, axis=2)
    img[10, 10] = 0.9
    img[30, 40] = 0.5
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_extensions():
    assert format_extension("tiff") == ".tif"
    assert format_extension("tiff8") == ".tif"
    assert format_extension("jpeg") == ".jpg"
    assert format_extension("png") == ".png"
    assert format_extension("nonsense") == ".tif"

    assert ensure_extension("a.png", "png").endswith(".png")
    assert ensure_extension("a.jpg", "png").endswith(".png")
    assert ensure_extension("a", "png").endswith(".png")
    assert ensure_extension("a.png", "tiff").endswith(".tif")
    assert ensure_extension("a.tif", "tiff8").endswith(".tif")
    assert ensure_extension("a.bmp", "jpeg").endswith(".jpg")
    print("extensions: ok")


def test_uint8_scaling():
    """8-bit input must expand by 257, not saturate against the uint16 scale."""
    got = to_u16(np.array([0, 1, 127, 255], np.uint8))
    assert got.dtype == np.uint16, got.dtype
    assert got.tolist() == [0, 257, 32639, 65535], got.tolist()
    # float and uint16 paths must be untouched
    assert np.array_equal(to_u16(np.array([0.0, 1.0], np.float32)),
                          np.array([0, 65535], np.uint16))
    keep = np.array([[0, 300, 65535]], np.uint16)
    assert to_u16(keep) is keep
    print("uint8 -> uint16: ok")


def test_formats_write_what_they_say():
    img = _gradient()
    with tempfile.TemporaryDirectory() as tmp:
        for fmt, dtype in (("tiff", np.uint16), ("tiff8", np.uint8),
                           ("jpeg", np.uint8), ("png", np.uint8)):
            settings = StackSettings(output_format=fmt)
            path = save_result(img, os.path.join(tmp, "out.jpg"), settings)
            assert path.endswith(format_extension(fmt)), path
            assert os.path.isfile(path), (fmt, path)
            with Image.open(path) as im:
                assert im.format == {"tiff": "TIFF", "tiff8": "TIFF",
                                     "jpeg": "JPEG", "png": "PNG"}[fmt], (
                    fmt, im.format)
            if fmt in ("tiff", "tiff8") and tifffile is not None:
                back = tifffile.imread(path)
                assert back.dtype == dtype, (fmt, back.shape, back.dtype)
            if fmt == "png":
                with open(path, "rb") as fh:
                    assert fh.read(4) == b"\x89PNG", "PNG signature missing"
        print("formats: ok")


def test_quality_dither_and_icc():
    img = _gradient()
    flat = np.full((128, 128, 3), 0.5, np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        # jpeg_quality is honoured
        settings = StackSettings(output_format="jpeg", jpeg_quality=95)
        best = save_result(img, os.path.join(tmp, "hi.jpg"), settings)
        settings = StackSettings(output_format="jpeg", jpeg_quality=40)
        small = save_result(img, os.path.join(tmp, "lo.jpg"), settings)
        assert os.path.getsize(small) < os.path.getsize(best), (
            os.path.getsize(small), os.path.getsize(best))

        # 8-bit output is dithered, so a flat field does not land on one code
        settings = StackSettings(output_format="png")
        path = save_result(flat, os.path.join(tmp, "flat.png"), settings)
        value = np.asarray(Image.open(path))
        assert len(np.unique(value)) >= 2, np.unique(value)

        # sRGB output carries the sRGB profile
        with Image.open(best) as im:
            assert im.info.get("icc_profile"), "no ICC profile on sRGB JPEG"
        print("quality/dither/icc: ok")


def test_non_srgb_is_untagged():
    """A linear or Adobe-encoded file must not carry an sRGB profile."""
    img = _gradient()
    with tempfile.TemporaryDirectory() as tmp:
        for space in ("linear", "adobe"):
            settings = StackSettings(output_format="jpeg", color_space=space)
            path = save_result(img, os.path.join(tmp, f"{space}.jpg"), settings)
            with Image.open(path) as im:
                assert not im.info.get("icc_profile"), (
                    space, "sRGB profile on a non-sRGB file")
    print("non-sRGB untagged: ok")


def main() -> None:
    test_extensions()
    test_uint8_scaling()
    test_formats_write_what_they_say()
    test_quality_dither_and_icc()
    test_non_srgb_is_untagged()
    print("ALL OUTPUT TESTS PASSED")


if __name__ == "__main__":
    main()
