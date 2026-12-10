"""Deep-sky primitives: calibration, FITS interchange and linear stretches.

Run with:  .venv/bin/python tests/test_dso.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker import calibration as cal
from milkyway_stacker.fitsio import read_fits, write_fits
from milkyway_stacker.imageops import asinh_stretch, mtf_stretch, target_midtone


def _write(path: str, arr: np.ndarray) -> str:
    tifffile.imwrite(path, arr.astype(np.float32))
    return path


def test_master_clips_cosmic_ray():
    """One bad frame must not leak into the master dark."""
    rng = np.random.default_rng(7)
    h, w = 40, 56
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i in range(7):
            frame = 0.012 + rng.normal(0, 2e-4, (h, w, 3)).astype(np.float32)
            if i == 3:
                frame[8:12, 8:12] += 0.4          # cosmic ray
            paths.append(_write(os.path.join(tmp, f"dark{i}.tif"), frame))
        master = cal.build_master_dark(paths)
        assert abs(float(np.median(master)) - 0.012) < 5e-4, np.median(master)
        assert abs(float(master[10, 10].mean()) - 0.012) < 5e-4, master[10, 10]
        # no cosmic ray anywhere
        assert float(master.max()) < 0.02, master.max()
    print("master dark clips cosmic rays: ok")


def test_master_flat_normalises():
    rng = np.random.default_rng(3)
    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    vignette = (1.0 - 0.4 * np.clip(r2, 0.0, 1.0))[..., None]
    with tempfile.TemporaryDirectory() as tmp:
        flat = np.clip(vignette * 0.5 + rng.normal(0, 0.002, (h, w, 3)),
                       1e-4, None).astype(np.float32)
        master = cal.build_master_flat(
            [_write(os.path.join(tmp, "flat.tif"), flat)], homogenize=False)
        corrected = flat / master
        assert float(corrected.std()) < 5e-3, corrected.std()
        # each channel is normalised to its own mean of 1
        assert np.allclose(master.mean(axis=(0, 1)), 1.0, atol=0.02), \
            master.mean(axis=(0, 1))
        # the master kept the real vignetting: centre is brighter than corner
        centre = float(master[h // 2, w // 2].mean())
        corner = float(master[:4, :4].mean())
        assert centre > corner + 0.2, (centre, corner)
        # a mismatched bias is refused rather than silently ignored
        try:
            cal.build_master_flat(
                [_write(os.path.join(tmp, "flat.tif"), flat)],
                homogenize=False, subtract=np.zeros((4, 4, 3), np.float32))
        except cal.CalibrationError:
            pass
        else:
            raise AssertionError("a mismatched bias must raise")
        # a uniformly illuminated sky, vignetted by the same profile, comes out
        # flat once it is divided by the master
        sky = (np.full((h, w, 3), 0.3, np.float32) * vignette)
        flat_fielded = sky / master
        assert float(flat_fielded.std()) < 6e-3, flat_fielded.std()
    print("master flat normalises without flattening vignetting: ok")


def test_dark_scaling():
    light = cal.FrameMeta(exposure=30.0, temperature=12.0)
    dark = cal.MasterMeta(exposure=10.0, temperature=18.0, count=20)
    scale = cal.dark_scale(light, dark)
    expected = 3.0 * 2.0 ** ((12.0 - 18.0) / cal.DARK_DOUBLING_C)
    assert abs(scale - expected) < 1e-6, (scale, expected)
    # unknown metadata: no guessing
    assert cal.dark_scale(cal.FrameMeta(), dark) == 1.0
    # a 40x exposure ratio is outside tolerance and must not be applied
    assert cal.dark_scale(cal.FrameMeta(exposure=400.0), dark) == 1.0
    print("dark scaling: ok")


def test_hot_pixels_and_cosmetic():
    h, w = 32, 32
    dark = np.full((h, w, 3), 0.01, np.float32)
    dark[5, 5] = 0.4
    dark[9, 20] = 0.25
    defects = cal.hot_pixel_map(dark)
    assert defects[5, 5] and defects[9, 20]
    assert int(defects.sum()) < 12, defects.sum()
    frame = (np.full((h, w, 3), 0.2) * 65535).astype(np.uint16)
    frame[5, 5] = 65535
    fixed = cal.cosmetic_correct(frame, defects)
    assert fixed[5, 5].max() < 20000, fixed[5, 5]
    assert abs(int(fixed[20, 20, 0]) - int(frame[20, 20, 0])) <= 1
    print("hot pixel map and cosmetic correction: ok")


def test_hot_columns_and_rows():
    """A stuck readout line is rebuilt from its clean neighbours."""
    h, w, cols, rows = 48, 64, (17,), (30,)
    rng = np.random.default_rng(3)
    dark = 0.010 + rng.normal(0, 1.5e-4, (h, w, 3)).astype(np.float32)
    dark[:, 17, :] += 0.004          # a modest offset, not a hot pixel
    dark[30, :, :] += 0.003

    lines = cal.column_defect_map(dark)
    assert lines.any(), "no lines detected"
    assert lines.all(axis=0)[17], "hot column missed"
    assert lines.all(axis=1)[30], "hot row missed"
    flagged_cols = np.flatnonzero(lines.all(axis=0))
    flagged_rows = np.flatnonzero(lines.all(axis=1))
    assert list(flagged_cols) == list(cols), flagged_cols
    assert list(flagged_rows) == list(rows), flagged_rows
    assert int(np.count_nonzero(lines)) == h * len(cols) + w * len(rows) \
        - len(cols) * len(rows), "line mask should be pure"

    frame = np.clip((0.02 + rng.normal(0, 0.01, (h, w, 3))) * 65535,
                    0, 65535).astype(np.uint16)
    frame[:, 17, :] = 60000
    frame[30, :, :] = 60000
    before = frame.astype(np.float32).mean()
    fixed = cal.cosmetic_correct(frame, None, lines=lines)
    column = fixed[:, 17, :].astype(np.float32).mean()
    row = fixed[30, :, :].astype(np.float32).mean()
    clean = fixed[10:20, 30:40, :].astype(np.float32).mean()
    assert abs(column - clean) < 0.10 * clean, (column, clean)
    assert abs(row - clean) < 0.10 * clean, (row, clean)
    assert fixed.astype(np.float32).mean() < before * 0.8
    print("hot column / row detection and interpolation: ok")


def test_fits_roundtrip():
    img = np.zeros((24, 36, 3), np.float32)
    img[..., 0] = np.linspace(0, 1, 36)[None, :]
    img[..., 1] = np.linspace(1, 0, 24)[:, None]
    header = {"CTYPE1": "RA---TAN", "CRVAL1": 123.45, "OBJECT": "M 31",
              "EXPTIME": 300.0, "CCD-TEMP": -10.0}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "master.fits")
        write_fits(path, img, header)
        back, head = read_fits(path)
        assert back.shape == img.shape, back.shape
        assert np.allclose(back, img, atol=1e-6), np.abs(back - img).max()
        assert head["CTYPE1"] == "RA---TAN", head["CTYPE1"]
        assert abs(head["CRVAL1"] - 123.45) < 1e-9
        assert head["OBJECT"] == "M 31", head["OBJECT"]
        assert abs(head["EXPTIME"] - 300.0) < 1e-9
        assert abs(head["CCD-TEMP"] + 10.0) < 1e-9
        assert cal.read_meta(path).exposure == 300.0
        assert cal.read_meta(path).temperature == -10.0
        # 16-bit integer FITS keeps the unsigned range through BZERO
        path16 = os.path.join(tmp, "u16.fits")
        write_fits(path16, img, float32=False)
        back16, _ = read_fits(path16)
        assert abs(float(back16[0, -1, 0]) - 65535.0) < 1.0
        assert abs(float(back16[..., 0].mean() - img[..., 0].mean() * 65535)) < 40
    print("FITS round trip and metadata: ok")


def test_stretches():
    x = np.array([0.0, 0.001, 0.01, 0.1, 0.5, 1.0], np.float32)
    # MTF maps its own midtone parameter to 0.5
    assert abs(float(mtf_stretch(np.float32(0.3), 0, 1, 0.3)) - 0.5) < 1e-6
    m = target_midtone(0.1, 0.25)
    assert abs(float(mtf_stretch(np.float32(0.1), 0, 1, m)) - 0.25) < 1e-6
    # asinh is monotonic, fixed at both ends and leaves 0 alone
    previous = None
    for strength in (0, 10, 50, 100):
        y = asinh_stretch(x, strength)
        assert y[0] == 0.0 and abs(float(y[-1]) - 1.0) < 1e-6
        assert np.all(np.diff(y) >= 0)
        assert np.all(np.isfinite(y))
        # every step lifts the faint values without moving the top
        if previous is not None:
            assert np.all(y[1:4] >= previous[1:4] - 1e-6)
        previous = y
    # strength 0 is the identity
    assert np.allclose(asinh_stretch(x, 0), np.clip(x, 0, 1))
    # a grey sky stays grey for every strength
    grey = np.full((8, 8, 3), 0.02, np.float32)
    for strength in (25, 50, 75):
        out = asinh_stretch(grey, strength)
        assert np.allclose(out[..., 0], out[..., 1])
        assert np.allclose(out[..., 1], out[..., 2])
    print("linear stretches: ok")


def test_scaled_dark_application():
    """A light with double the dark current is calibrated by a scaled dark."""
    h, w = 16, 20
    bias = 0.01
    dark_current = 0.003
    bias_frame = np.full((h, w, 3), bias, np.float32)
    dark = np.full((h, w, 3), bias + dark_current, np.float32)
    light = (bias + 2.0 * dark_current) * np.ones((h, w, 3), np.float32)
    scaled = cal.apply_calibration(
        np.clip(light * 65535, 0, 65535).astype(np.uint16), dark, None,
        dark_scale=2.0, bias=bias_frame)
    residual = cal.to_float(scaled)
    # bias removed once, dark current removed twice: the frame goes to zero
    assert abs(float(residual.mean())) < 2e-4, residual.mean()

    # Without a bias master the dark's pedestal must not be scaled too.
    unscaled = cal.apply_calibration(
        np.clip(light * 65535, 0, 65535).astype(np.uint16), dark, None,
        dark_scale=2.0, bias=None)
    residual = cal.to_float(unscaled)
    expected = light - (bias + dark_current)
    assert abs(float(residual.mean()) - expected.mean()) < 2e-4, (
        residual.mean(), expected.mean())
    print("scaled dark application: ok")


def test_deconvolution_sharpens_linear():
    from milkyway_stacker.deconv import fwhm, richardson_lucy

    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    star = np.exp(-((xx - 48) ** 2 + (yy - 48) ** 2) / (2 * 3.0 ** 2))
    img = (0.01 + 0.5 * star)[..., None].repeat(3, axis=2).astype(np.float32)
    before = fwhm(img)
    sharp = richardson_lucy(img, sigma=3.0, iterations=12)
    after = fwhm(sharp)
    assert after < before * 0.9, (before, after)
    # flux is preserved (within 3 %) and nothing is negative
    assert abs(float(sharp.sum()) - float(img.sum())) / float(img.sum()) < 0.03
    assert float(sharp.min()) >= 0.0
    # amount 0 is exactly the identity
    same = richardson_lucy(img, sigma=3.0, iterations=12, amount=0.0)
    assert np.allclose(same, img, atol=1e-6)
    print(f"deconvolution sharpens: FWHM {before:.2f} -> {after:.2f} px")


def test_star_white_balance():
    from milkyway_stacker.develop import star_colour_gains, star_white_balance

    rng = np.random.default_rng(11)
    h, w = 220, 260
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    colours = np.array([0.6, 0.3, 0.15], np.float32)
    img = np.zeros((h, w, 3), np.float32)
    spots = rng.uniform(12, min(h, w) - 12, size=(40, 2))
    for cx, cy in spots:
        star = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.4 ** 2))
        img += (star[..., None] * colours.reshape(1, 1, 3)).astype(np.float32)
    gains = star_colour_gains(img, max_stars=40)
    assert abs(float(gains[0]) - 0.5) < 0.08, gains
    assert abs(float(gains[1]) - 1.0) < 1e-6, gains
    assert abs(float(gains[2]) - 2.0) < 0.35, gains
    balanced = star_white_balance(img, max_stars=40)
    after = star_colour_gains(balanced, max_stars=40)
    assert abs(float(after[0]) - 1.0) < 0.06, after
    assert abs(float(after[2]) - 1.0) < 0.06, after
    print(f"star white balance: gains {gains.round(3)} -> {after.round(3)}")


def test_mad_bias_recovers_sigma():
    """The measured MAD table must recover the single-frame sigma."""
    from milkyway_stacker.stack import _mad_correction

    rng = np.random.default_rng(21)
    n = 60  # frames per stack
    pixels = 400_000
    for groups in (2, 3, 7, 12, 20):
        per_group = n / groups
        group_noise = 1.0 / math.sqrt(per_group)
        means = rng.normal(0.0, group_noise, (groups, pixels)).astype(np.float32)
        med = np.median(means, axis=0)
        mad = np.median(np.abs(means - med), axis=0)
        estimate = (1.4826 * _mad_correction(groups) * math.sqrt(per_group)
                    * float(np.median(mad)))
        assert abs(estimate - 1.0) < 0.02, (groups, estimate)
    print("MAD bias table recovers sigma within 2%: ok")


if __name__ == "__main__":
    test_master_clips_cosmic_ray()
    test_master_flat_normalises()
    test_dark_scaling()
    test_hot_pixels_and_cosmetic()
    test_hot_columns_and_rows()
    test_fits_roundtrip()
    test_stretches()
    test_scaled_dark_application()
    test_deconvolution_sharpens_linear()
    test_star_white_balance()
    test_mad_bias_recovers_sigma()
    print("ALL DSO TESTS PASSED")
