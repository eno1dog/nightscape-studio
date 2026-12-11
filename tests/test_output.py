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

        settings = StackSettings(output_format="fits", color_space="linear")
        fits_path = save_result(img, os.path.join(tmp, "out.fits"), settings)
        assert fits_path.endswith(".fits"), fits_path
        from milkyway_stacker.fitsio import read_fits
        back, header = read_fits(fits_path)
        assert back.shape == img.shape, (back.shape, img.shape)
        assert abs(float(back[:, :, 0].mean()) - float(img[:, :, 0].mean())) < 1e-4
        assert header.get("NAXIS1") == img.shape[1]
        print("formats: ok")


def test_fits_carries_the_plate_solution():
    """A stacked FITS must describe its own grid, so astrometry still works."""
    from milkyway_stacker.wcs import Wcs

    wcs = Wcs(
        crpix=(48.5, 32.5),
        crval=(210.25, -12.5),
        cd=np.array([[0.001, 0.0002], [-0.0001, 0.0009]], np.float64),
    )
    img = _gradient()
    settings = StackSettings(output_format="fits", color_space="linear")
    with tempfile.TemporaryDirectory() as tmp:
        path = save_result(img, os.path.join(tmp, "stack.fits"), settings,
                           wcs=wcs)
        from milkyway_stacker.fitsio import read_fits
        _data, header = read_fits(path)
        back = Wcs.from_header(header)
        assert back is not None
        assert np.allclose(back.cd, wcs.cd, atol=1e-15)
        assert np.allclose(back.crpix, wcs.crpix)
        assert np.allclose(back.crval, wcs.crval)
        assert header.get("RADESYS") == "ICRS"
        # Raster formats ignore the solution rather than writing a sidecar.
        tif = save_result(img, os.path.join(tmp, "stack.tif"),
                          StackSettings(output_format="tiff"), wcs=wcs)
        assert os.path.isfile(tif)
    print("fits plate solution: ok")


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
    """A linear file must not carry an sRGB profile, and 8-bit linear is refused."""
    img = _gradient()
    with tempfile.TemporaryDirectory() as tmp:
        settings = StackSettings(output_format="tiff", color_space="linear")
        path = save_result(img, os.path.join(tmp, "linear.tif"), settings)
        with Image.open(path) as im:
            assert not im.info.get("icc_profile"), (
                "sRGB profile on a linear TIFF")
        settings = StackSettings(output_format="jpeg", color_space="linear")
        try:
            save_result(img, os.path.join(tmp, "linear.jpg"), settings)
        except Exception as exc:
            assert "TIFF" in str(exc) or "FITS" in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError("linear JPEG was accepted")
    print("non-sRGB untagged: ok")


def test_save_image_fits_is_linear():
    """``save_image`` receives display sRGB and must decode it for FITS."""
    from milkyway_stacker.export import save_image
    from milkyway_stacker.fitsio import read_fits
    from milkyway_stacker.imageops import srgb_decode
    display = np.full((12, 16, 3), 0.5, np.float32)
    want = float(srgb_decode(display)[0, 0, 0])
    with tempfile.TemporaryDirectory() as tmp:
        for space in ("srgb", "linear"):
            path = save_image(display, os.path.join(tmp, f"x_{space}.fits"),
                              fmt="fits", color_space=space)
            back, _header = read_fits(path)
            got = float(back[0, 0, 0])
            assert abs(got - want) < 1e-5, (space, got, want)
    print("save_image FITS is scene-linear: ok")


def main() -> None:
    test_extensions()
    test_uint8_scaling()
    test_formats_write_what_they_say()
    test_fits_carries_the_plate_solution()
    test_quality_dither_and_icc()
    test_non_srgb_is_untagged()
    test_save_image_fits_is_linear()
    print("ALL OUTPUT TESTS PASSED")


if __name__ == "__main__":
    main()
