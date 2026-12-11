"""Audit regressions for the IO / recipe / WCS / calibration edge cases.

Run with:  PYTHONPATH=. .venv/bin/python tests/test_io_audit.py
"""

from __future__ import annotations

import json
import os
import stat
import struct
import sys
import tempfile
import zlib

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker import calibration as cal
from milkyway_stacker import fitsio, rawio
from milkyway_stacker.deconv import fwhm, richardson_lucy
from milkyway_stacker.fitsio import FitsError, read_fits, write_fits
from milkyway_stacker.fileio import atomic_write
from milkyway_stacker.recipe import Recipe, RecipeError
from milkyway_stacker.wcs import Wcs, homography


class _CheckFailed(AssertionError):
    pass


def _expect(exc_type, fn, contains: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if contains is not None:
            assert contains in str(exc), (contains, str(exc))
        return exc
    except Exception as exc:  # pragma: no cover - diagnostic path
        raise _CheckFailed(
            f"expected {exc_type.__name__}, got {type(exc).__name__}: {exc}")
    raise _CheckFailed(f"expected {exc_type.__name__}, nothing was raised")


# ---------------------------------------------------------------------------
# M7 -- FITS / TIFF colour-plane shapes
# ---------------------------------------------------------------------------
def _write_raw_fits(path: str, arr: np.ndarray, bitpix: int = -32) -> str:
    """Write a FITS HDU whose parsed shape is exactly ``arr.shape``."""
    arr = np.asarray(arr)
    dtype = fitsio._BITPIX[bitpix]
    cards = [
        fitsio._card("SIMPLE", True),
        fitsio._card("BITPIX", bitpix),
        fitsio._card("NAXIS", arr.ndim),
    ]
    for axis in range(arr.ndim):
        cards.append(fitsio._card(f"NAXIS{axis + 1}",
                                  arr.shape[arr.ndim - 1 - axis]))
    cards.append(fitsio._card("END"))
    head = b"".join(cards)
    head += b" " * ((-len(head)) % fitsio.BLOCK)
    payload = arr.astype(dtype).tobytes(order="C")
    with open(path, "wb") as handle:
        handle.write(head)
        handle.write(payload)
        handle.write(b"\0" * ((-len(payload)) % fitsio.BLOCK))
    return path


def test_fits_cube_shapes():
    h, w = 8, 10
    base = np.linspace(0.0, 1.0, h * w, dtype=np.float32).reshape(h, w)
    planes = np.stack([base, base * 0.5 + 0.1, base * 0.25 + 0.2])
    hwc = np.moveaxis(planes, 0, 2)
    with tempfile.TemporaryDirectory() as tmp:
        # (1, H, W) must be squeezed rather than sliced to (1, H, 3).
        path = _write_raw_fits(os.path.join(tmp, "one.fits"), base[None])
        got, _header = read_fits(path)
        assert got.shape == (h, w, 3), got.shape
        assert np.allclose(got, np.repeat(base[..., None], 3, axis=2),
                           atol=1e-6)

        # Planes-first (3, H, W).
        path = _write_raw_fits(os.path.join(tmp, "planes.fits"), planes)
        got, _header = read_fits(path)
        assert got.shape == (h, w, 3), got.shape
        assert np.allclose(got, hwc, atol=1e-6)

        # Channels-last (H, W, 3).
        path = _write_raw_fits(os.path.join(tmp, "hwc.fits"), hwc)
        got, _header = read_fits(path)
        assert got.shape == (h, w, 3), got.shape
        assert np.allclose(got, hwc, atol=1e-6)

        # Anything else is a clear error, not a silent wrong slice.
        path = _write_raw_fits(os.path.join(tmp, "bad.fits"),
                               np.stack([base, base]))
        _expect(FitsError, lambda: read_fits(path), "Unsupported FITS image shape")

        path = _write_raw_fits(os.path.join(tmp, "fourd.fits"),
                               np.zeros((2, 3, h, w), np.float32))
        _expect(FitsError, lambda: read_fits(path), "only 2-D images")

    # write_fits now understands planes-first input too.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "planes_out.fits")
        write_fits(path, planes)
        got, _header = read_fits(path)
        assert got.shape == (h, w, 3)
        assert np.allclose(got, hwc, atol=1e-6)
    print("FITS cube shapes: ok")


def test_tiff_plane_shapes():
    h, w = 8, 10
    base = np.linspace(0.0, 1.0, h * w, dtype=np.float32).reshape(h, w)
    planes = np.stack([base, base * 0.5 + 0.1, base * 0.25 + 0.2])
    hwc = np.moveaxis(planes, 0, 2)
    with tempfile.TemporaryDirectory() as tmp:
        for name, arr, expect in (
            ("one.tif", base[None], np.repeat(base[..., None], 3, axis=2)),
            ("planes.tif", planes, hwc),
            ("hwc.tif", hwc, hwc),
        ):
            path = os.path.join(tmp, name)
            tifffile.imwrite(path, arr)
            got, linear = rawio._read_tiff(path)
            assert got.shape == (h, w, 3), (name, got.shape)
            assert linear
            want = np.clip(expect * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
            assert np.allclose(got, want, atol=1), (name, np.abs(
                got.astype(int) - want.astype(int)).max())

        path = os.path.join(tmp, "bad.tif")
        tifffile.imwrite(path, np.stack([base, base]))
        _expect(rawio.ImageLoadError, lambda: rawio._read_tiff(path),
                "unsupported shape")
    print("TIFF plane shapes: ok")


# ---------------------------------------------------------------------------
# M8 -- recipe type validation and round trip
# ---------------------------------------------------------------------------
def test_recipe_validation_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        recipe = Recipe(
            star_paths=["/frames/a.tif", "/frames/b.tif"],
            dark_paths=["/frames/dark.tif"],
            base_index=1,
            output_path="/out/master.tif",
        )
        path = recipe.save(os.path.join(tmp, "session"))
        assert path.endswith(".nsp"), path
        back = Recipe.load(path)
        assert back.star_paths == recipe.star_paths
        assert back.dark_paths == recipe.dark_paths
        assert back.base_index == 1
        assert back.output_path == "/out/master.tif"
        assert not [n for n in os.listdir(tmp) if n.endswith(".part.nsp")]

        def write_and_load(mutate):
            data = json.loads(json.dumps(recipe.to_dict()))
            mutate(data)
            target = os.path.join(tmp, "bad.json")
            with open(target, "w", encoding="utf-8") as handle:
                json.dump(data, handle)  # default allows NaN/Infinity
            return target

        # A single string means one path, not a list of characters.
        target = write_and_load(
            lambda data: data.__setitem__("star_paths", "photo.tif"))
        single = Recipe.load(target)
        assert single.star_paths == ["photo.tif"], single.star_paths

        # null and non-string entries must be RecipeError, with the file name.
        for key, value in (
            ("star_paths", None),
            ("flat_paths", ["ok.tif", 7]),
            ("version", float("nan")),
            ("base_index", float("inf")),
            ("output_path", 3.5),
            ("created", 123),
        ):
            target = write_and_load(
                lambda data, key=key, value=value: data.__setitem__(key, value))
            exc = _expect(RecipeError, lambda target=target: Recipe.load(target))
            assert target in str(exc), (target, str(exc))

        # A corrupt settings block is already wrapped.
        target = write_and_load(
            lambda data: data.__setitem__("develop", {"edge": "not-a-number"}))
        _expect(RecipeError, lambda: Recipe.load(target), target)

        # Hand-edited numbers must fail here, with the field named, rather than
        # loading and crashing the UI when the panel reads them.
        for block, key, value in (
            ("stack", "reject_low", "abc"),
            ("stack", "timelapse_fps", None),
            ("stack", "gap_length", [1]),
            ("stack", "trail_tail", float("inf")),
            ("stack", "preview_max_images", "many"),
            ("develop", "edge", "wide"),
            ("export", "quality", "best"),
        ):
            def mutate(data, block=block, key=key, value=value):
                data.setdefault(block, {})[key] = value
            target = write_and_load(mutate)
            exc = _expect(RecipeError, lambda target=target: Recipe.load(target))
            assert target in str(exc), (target, str(exc))
            assert key in str(exc), (key, str(exc))
    print("recipe validation and round trip: ok")


def test_recipe_save_is_atomic():
    with tempfile.TemporaryDirectory() as tmp:
        victim = os.path.join(tmp, "victim.txt")
        with open(victim, "w", encoding="utf-8") as handle:
            handle.write("safe")
        # The old implementation wrote this predictable sibling, following a
        # planted symlink and truncating the victim.
        os.symlink(victim, os.path.join(tmp, ".recipe.part.nsp"))
        Recipe(star_paths=[]).save(os.path.join(tmp, "recipe"))
        with open(victim, "r", encoding="utf-8") as handle:
            assert handle.read() == "safe"
    print("recipe save is atomic: ok")


# ---------------------------------------------------------------------------
# M10 -- non-finite WCS headers must not reach math functions
# ---------------------------------------------------------------------------
def _wcs_header(**overrides) -> dict:
    header = {
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
        "CRPIX1": 50.0, "CRPIX2": 40.0,
        "CRVAL1": 100.0, "CRVAL2": 30.0,
        "CD1_1": 0.001, "CD1_2": 0.0,
        "CD2_1": 0.0, "CD2_2": 0.001,
        "NAXIS1": 100, "NAXIS2": 80,
    }
    header.update(overrides)
    return header


def test_wcs_nonfinite_headers():
    inf, nan = float("inf"), float("nan")
    for key, value in (
        ("CRVAL2", inf), ("CRVAL1", nan), ("CRPIX1", inf),
        ("CD1_1", inf), ("CD2_2", nan), ("NAXIS1", inf),
    ):
        assert Wcs.from_header(_wcs_header(**{key: value})) is None, key

    # Same for the alternate CDELT/PC/CROTA description.
    for overrides in (
        {"CDELT1": nan, "CDELT2": 0.001, "PC1_1": 1.0, "PC1_2": 0.0,
         "PC2_1": 0.0, "PC2_2": 1.0},
        {"CDELT1": 0.001, "CDELT2": 0.001, "PC1_1": inf, "PC1_2": 0.0,
         "PC2_1": 0.0, "PC2_2": 1.0},
        {"CDELT1": 0.001, "CDELT2": 0.001, "CROTA2": inf},
    ):
        header = _wcs_header()
        for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            header.pop(key)
        header.update(overrides)
        assert Wcs.from_header(header) is None, overrides

    # A direct Wcs with a bad value must fail as "no solution", not raise.
    good = Wcs(crpix=(50.0, 40.0), crval=(100.0, 30.0),
               cd=np.array([[0.001, 0.0], [0.0, 0.001]]))
    bad = Wcs(crpix=(50.0, 40.0), crval=(100.0, inf),
              cd=np.array([[0.001, 0.0], [0.0, 0.001]]))
    assert homography(bad, good, (80, 100)) is None
    singular = Wcs(crpix=(50.0, 40.0), crval=(100.0, 30.0),
                   cd=np.zeros((2, 2)))
    assert homography(singular, good, (80, 100)) is None
    print("non-finite WCS headers: ok")


# ---------------------------------------------------------------------------
# M15 -- robust float scaling (an outlier must not change the frame gain)
# ---------------------------------------------------------------------------
def test_robust_float_scaling():
    h, w = 32, 40
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (0.05 + 0.7 * (yy / h) + 0.1 * (xx / w)).astype(np.float32)
    clean = np.repeat(base[..., None], 3, axis=2)
    outlier = clean.copy()
    outlier[5, 7, :] = 100.0

    with tempfile.TemporaryDirectory() as tmp:
        for writer, reader, name in (
            (tifffile.imwrite, rawio._read_tiff, "tif"),
            (lambda p, a: _write_raw_fits(p, a), rawio._read_fits_frame, "fits"),
        ):
            p_clean = os.path.join(tmp, f"clean.{name}")
            p_out = os.path.join(tmp, f"outlier.{name}")
            writer(p_clean, clean)
            writer(p_out, outlier)
            a_clean = reader(p_clean)[0]
            a_out = reader(p_out)[0]
            assert a_clean.shape == (h, w, 3), (name, a_clean.shape)
            assert np.allclose(a_clean, np.clip(clean * 65535, 0, 65535),
                               atol=2), name
            mask = np.ones((h, w), bool)
            mask[5, 7] = False
            assert np.allclose(a_out[mask], a_clean[mask], atol=1), name
            assert int(a_out[5, 7].max()) == 65535, name
            assert float(np.median(a_out)) > 10000, (name, np.median(a_out))

    # Unit float -> full scale; 16-bit ADU stays put; over-range scales down.
    assert rawio._float_scale(np.full((4, 4), 0.5, np.float32)) == 65535.0
    assert rawio._float_scale(np.full((4, 4), 50000.0, np.float32)) == 1.0
    assert abs(rawio._float_scale(np.full((4, 4), 100000.0, np.float32))
               - 0.65535) < 1e-6

    # An 8-bit FITS sample is expanded by 257 like an 8-bit TIFF, not left in
    # the 0..255 range (BITPIX tells us the depth; values alone are ambiguous).
    with tempfile.TemporaryDirectory() as tmp:
        data8 = np.arange(64, dtype=np.uint8).reshape(8, 8)
        path = _write_raw_fits(
            os.path.join(tmp, "eight.fits"),
            np.repeat(data8[..., None], 3, axis=2), bitpix=8)
        got, header = rawio._read_fits_frame(path)
        assert int(header["BITPIX"]) == 8, header["BITPIX"]
        assert got.shape == (8, 8, 3), got.shape
        assert int(got[7, 7, 0]) == 63 * 257, got[7, 7, 0]
    print("robust float scaling: ok")


# ---------------------------------------------------------------------------
# Security 1/2 -- atomic_write uses an exclusive, unpredictable temporary
# ---------------------------------------------------------------------------
def test_atomic_write_security():
    with tempfile.TemporaryDirectory() as tmp:
        dest = os.path.join(tmp, "out.txt")
        with open(dest, "w", encoding="utf-8") as handle:
            handle.write("old")
        os.chmod(dest, 0o640)
        victim = os.path.join(tmp, "victim.txt")
        with open(victim, "w", encoding="utf-8") as handle:
            handle.write("safe")
        planted = os.path.join(tmp, ".out.part.txt")
        os.symlink(victim, planted)

        with atomic_write(dest) as tmp_path:
            assert os.path.basename(tmp_path) != ".out.part.txt"
            assert os.path.basename(tmp_path).startswith(".out.")
            assert os.path.basename(tmp_path).endswith(".part.txt")
            with open(tmp_path, "w", encoding="utf-8") as handle:
                handle.write("new")

        with open(dest, "r", encoding="utf-8") as handle:
            assert handle.read() == "new"
        with open(victim, "r", encoding="utf-8") as handle:
            assert handle.read() == "safe"
        assert stat.S_IMODE(os.stat(dest).st_mode) == 0o640
        assert os.path.islink(planted), "the planted symlink must be untouched"

        # A failed writer leaves the destination intact and no random temp.
        def fail():
            with atomic_write(dest) as tmp_path:
                with open(tmp_path, "w", encoding="utf-8") as handle:
                    handle.write("partial")
                raise RuntimeError("cancel")

        _expect(RuntimeError, fail)
        with open(dest, "r", encoding="utf-8") as handle:
            assert handle.read() == "new"
        leftovers = [n for n in os.listdir(tmp)
                     if n.startswith(".out.") and n.endswith(".part.txt")
                     and n != ".out.part.txt"]
        assert not leftovers, leftovers
    print("atomic write security: ok")


# ---------------------------------------------------------------------------
# Security 3 -- the header scanner is capped and linear
# ---------------------------------------------------------------------------
class _CountingReader:
    def __init__(self, data: bytes):
        self.data = data
        self.position = 0
        self.read_bytes = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self.data) - self.position
        chunk = self.data[self.position:self.position + size]
        self.position += len(chunk)
        self.read_bytes += len(chunk)
        return chunk


def test_header_scan_capped():
    blob = b" " * (3 * 1024 * 1024)  # no END card anywhere
    reader = _CountingReader(blob)
    _expect(FitsError, lambda: fitsio._read_header(reader), "END card")
    assert reader.read_bytes <= fitsio.MAX_HEADER_BYTES + fitsio.BLOCK, (
        reader.read_bytes, fitsio.MAX_HEADER_BYTES)

    # A normal header still terminates.
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_raw_fits(os.path.join(tmp, "ok.fits"),
                               np.zeros((4, 5), np.float32))
        header = fitsio.read_header(path)
        assert header["NAXIS1"] == 5 and header["NAXIS2"] == 4
    print("bounded header scan: ok")


# ---------------------------------------------------------------------------
# Security 4 -- dimensions are checked before allocation
# ---------------------------------------------------------------------------
def _png_header(width: int, height: int) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return (struct.pack(">I", len(body)) + kind + body
                + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", b""))


def _tiny_tiff(width: int, height: int) -> bytes:
    """A 122-byte TIFF header that only declares its dimensions."""
    entries = [
        (256, 4, 1, struct.pack("<I", width)),      # ImageWidth
        (257, 4, 1, struct.pack("<I", height)),     # ImageLength
        (258, 3, 1, struct.pack("<H", 8) + b"\0\0"),
        (259, 3, 1, struct.pack("<H", 1) + b"\0\0"),
        (262, 3, 1, struct.pack("<H", 1) + b"\0\0"),
        (273, 4, 1, struct.pack("<I", 0)),          # StripOffsets
        (277, 3, 1, struct.pack("<H", 1) + b"\0\0"),
        (278, 4, 1, struct.pack("<I", height)),     # RowsPerStrip
        (279, 4, 1, struct.pack("<I", 0)),          # StripByteCounts
    ]
    ifd = struct.pack("<H", len(entries))
    for tag, kind, count, value in entries:
        ifd += struct.pack("<HHI", tag, kind, count) + value
    ifd += struct.pack("<I", 0)
    return b"II" + struct.pack("<H", 42) + struct.pack("<I", 8) + ifd


def test_dimension_caps():
    with tempfile.TemporaryDirectory() as tmp:
        # A hostile FITS header must be refused before the data read.
        path = os.path.join(tmp, "huge.fits")
        cards = [
            fitsio._card("SIMPLE", True), fitsio._card("BITPIX", 16),
            fitsio._card("NAXIS", 2),
            fitsio._card("NAXIS1", 1_000_000),
            fitsio._card("NAXIS2", 1_000_000),
            fitsio._card("END"),
        ]
        head = b"".join(cards)
        head += b" " * ((-len(head)) % fitsio.BLOCK)
        with open(path, "wb") as handle:
            handle.write(head)
        exc = _expect(FitsError, lambda: read_fits(path), "safety limit")
        assert "1,000,000" in str(exc) or "pixels" in str(exc)

        # The shared helper enforces the cap without touching a decoder.
        _expect(rawio.ImageLoadError,
                lambda: rawio._check_pixel_count(20_000, 20_000, "x"),
                "too large")
        rawio._check_pixel_count(100, 100, "x")

        # A PNG whose header claims a huge image is rejected before cv2/Pillow
        # allocate the pixel buffer.
        png = os.path.join(tmp, "bomb.png")
        with open(png, "wb") as handle:
            handle.write(_png_header(40_000, 40_000))
        _expect(rawio.ImageLoadError,
                lambda: rawio._check_image_header(png), "too large")
        _expect(rawio.ImageLoadError,
                lambda: rawio.decode_image(png), "too large")

        # Pillow refuses anything over ~179 MP at open.  A TIFF of 200 MP is
        # still within this project's cap, so the IFD check must let it
        # through; a 400 MP TIFF must not.
        big = os.path.join(tmp, "big.tif")
        with open(big, "wb") as handle:
            handle.write(_tiny_tiff(10_000, 20_000))
        rawio._check_image_header(big)
        assert rawio._check_tiff_header(big)

        huge = os.path.join(tmp, "huge.tif")
        with open(huge, "wb") as handle:
            handle.write(_tiny_tiff(20_000, 20_000))
        _expect(rawio.ImageLoadError,
                lambda: rawio._check_image_header(huge), "too large")
    print("dimension caps: ok")


# ---------------------------------------------------------------------------
# M4 -- three-frame calibration master rejects a single bad frame
# ---------------------------------------------------------------------------
def test_three_frame_master_rejects_outlier():
    rng = np.random.default_rng(17)
    h, w = 40, 56
    baseline = 0.012
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i in range(3):
            frame = baseline + rng.normal(
                0, 2e-4, (h, w, 3)).astype(np.float32)
            if i == 1:
                frame[8:12, 8:12] += 0.4       # cosmic ray
            if i == 2:
                frame[20, 20] = 0.001          # dead pixel
            path = os.path.join(tmp, f"dark{i}.tif")
            tifffile.imwrite(path, frame)
            paths.append(path)
        master = cal.build_master_dark(paths)
        assert abs(float(np.median(master)) - baseline) < 5e-4, np.median(master)
        assert abs(float(master[10, 10].mean()) - baseline) < 5e-4, \
            master[10, 10]
        assert abs(float(master[20, 20].mean()) - baseline) < 5e-4, \
            master[20, 20]
        assert float(master.max()) < 0.02, master.max()
    print("three-frame master rejects one bad frame: ok")


# ---------------------------------------------------------------------------
# M16 -- Richardson-Lucy keeps the dark-end noise distribution
# ---------------------------------------------------------------------------
def test_deconvolution_preserves_dark_noise():
    rng = np.random.default_rng(4)
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    star = np.exp(-((xx - 48) ** 2 + (yy - 48) ** 2) / (2 * 3.0 ** 2))
    background = 0.02 + rng.normal(0, 0.003, (h, w)).astype(np.float32)
    img = (background + 0.5 * star)[..., None].repeat(3, axis=2)
    mask = np.ones((h, w), bool)
    mask[30:66, 30:66] = False  # exclude the star

    before = img[..., 1][mask]
    out = richardson_lucy(img, sigma=3.0, iterations=12)
    after = out[..., 1][mask]
    cut = np.percentile(before, 1.0)
    low_before = before[before <= cut]
    low_after = after[before <= cut]
    assert len(np.unique(low_after)) > 0.5 * len(np.unique(low_before)), (
        len(np.unique(low_before)), len(np.unique(low_after)))
    assert float(low_after.std()) > 0.5 * float(low_before.std()), (
        low_before.std(), low_after.std())
    assert float(after.std()) > 0.7 * float(before.std())
    assert float(out.min()) >= 0.0
    assert fwhm(out) < fwhm(img) * 0.95, (fwhm(img), fwhm(out))
    print("deconvolution preserves dark-end noise: ok")


def main():
    test_fits_cube_shapes()
    test_tiff_plane_shapes()
    test_recipe_validation_roundtrip()
    test_recipe_save_is_atomic()
    test_wcs_nonfinite_headers()
    test_robust_float_scaling()
    test_atomic_write_security()
    test_header_scan_capped()
    test_dimension_caps()
    test_three_frame_master_rejects_outlier()
    test_deconvolution_preserves_dark_noise()
    print("\nALL IO AUDIT TESTS PASSED")


if __name__ == "__main__":
    main()
