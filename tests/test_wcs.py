"""Synthetic checks for FITS WCS parsing and seeded alignment.

Run with:  .venv/bin/python tests/test_wcs.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.align import estimate_alignment
from milkyway_stacker.wcs import Wcs, homography

HEIGHT = 1400
WIDTH = 2000
SCALE = 0.001                       # degrees per pixel (3.6 arcsec)
CRVAL = (100.0, 30.0)
CRPIX = (1000.5, 700.5)             # FITS 1-based


def base_wcs() -> Wcs:
    return Wcs(
        crpix=CRPIX,
        crval=CRVAL,
        cd=np.array([[SCALE, 0.0], [0.0, SCALE]], np.float64),
    )


def header(wcs: Wcs, mode: str = "cd") -> dict:
    head = {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": wcs.crpix[0],
        "CRPIX2": wcs.crpix[1],
        "CRVAL1": wcs.crval[0],
        "CRVAL2": wcs.crval[1],
        "CUNIT1": "deg",
        "CUNIT2": "deg",
    }
    if mode == "cd":
        head.update({
            "CD1_1": wcs.cd[0, 0], "CD1_2": wcs.cd[0, 1],
            "CD2_1": wcs.cd[1, 0], "CD2_2": wcs.cd[1, 1],
        })
    elif mode == "pc":
        head.update({"CDELT1": SCALE, "CDELT2": SCALE,
                     "PC1_1": 1.0, "PC1_2": 0.0,
                     "PC2_1": 0.0, "PC2_2": 1.0})
    return head


def test_round_trip():
    wcs = base_wcs()
    for x, y in ((0.0, 0.0), (WIDTH - 1.0, HEIGHT - 1.0),
                 (432.25, 987.75), (999.5, 699.5)):
        ra, dec = wcs.pixel_to_sky(x, y)
        bx, by = wcs.sky_to_pixel(ra, dec)
        err = math.hypot(bx - x, by - y)
        assert err < 1e-6, (x, y, ra, dec, bx, by, err)
    print("pixel <-> sky round trip ok")


def test_header_round_trip():
    """``to_header`` must describe the same geometry ``from_header`` reads."""
    wcs = base_wcs().scaled(0.5, 0.75)
    back = Wcs.from_header(wcs.to_header())
    assert back is not None
    assert np.allclose(back.cd, wcs.cd, rtol=0, atol=1e-15)
    assert np.allclose(back.crpix, wcs.crpix)
    assert np.allclose(back.crval, wcs.crval)
    assert back.ctype == wcs.ctype
    for x, y in ((0.0, 0.0), (500.25, 450.75)):
        assert np.allclose(back.pixel_to_sky(x, y), wcs.pixel_to_sky(x, y),
                           atol=1e-12)
    print("to_header round trip ok")


def test_pipeline_writes_wcs_to_fits():
    """A stacked FITS must carry the reference frame's sky solution."""
    import tempfile

    from milkyway_stacker.config import StackSettings
    from milkyway_stacker.fitsio import read_fits, write_fits
    from milkyway_stacker.pipeline import StackJob, run_job
    from tests.test_core import render_stars

    frame_h, frame_w = 600, 800
    base = render_stars(frame_h, frame_w, seed=77, n=240)
    wcs = base_wcs().scaled(frame_w / WIDTH, frame_h / HEIGHT)
    shifts = ((0, 0), (12, 7), (-9, 11))
    paths = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (dx, dy) in enumerate(shifts):
            frame = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
            # The star pattern of a frame shifted by (dx, dy) lands on the
            # same sky when its reference pixel moves the other way.
            shifted = Wcs(crpix=(wcs.crpix[0] - dx, wcs.crpix[1] - dy),
                          crval=wcs.crval, cd=wcs.cd, ctype=wcs.ctype)
            path = os.path.join(tmp, f"frame_{i}.fits")
            write_fits(path, frame, header=shifted.to_header(), float32=True)
            paths.append(path)

        out = os.path.join(tmp, "stack.fits")
        job = StackJob(
            star_paths=paths, base_index=0, output_path=out,
            settings=StackSettings(mode="stars", method="accumulate",
                                   output_format="fits", wcs_align=True,
                                   auto_segment=False),
        )
        result = run_job(job)
        assert os.path.isfile(out), result.stats
        _data, header = read_fits(out)
        written = Wcs.from_header(header)
        assert written is not None, sorted(header)
        assert np.allclose(written.crval, wcs.crval, atol=1e-9)
        assert np.allclose(written.crpix, wcs.crpix, atol=1e-6)
        assert np.allclose(written.cd, wcs.cd, rtol=0, atol=1e-12)
        assert result.wcs is not None
    print("pipeline writes WCS to FITS: ok")


def test_scaled():
    wcs = base_wcs()
    small = wcs.scaled(0.5)
    for x, y in ((0.0, 0.0), (1000.0, 700.0), (1999.0, 1399.0)):
        ra, dec = wcs.pixel_to_sky(x, y)
        nx = 0.5 * (x + 0.5) - 0.5
        ny = 0.5 * (y + 0.5) - 0.5
        ra2, dec2 = small.pixel_to_sky(nx, ny)
        assert abs(ra - ra2) < 1e-9 and abs(dec - dec2) < 1e-9, (
            (x, y), (nx, ny), (ra, dec), (ra2, dec2))
    print("scaled solution ok")


def test_header_parsing():
    wcs = base_wcs()
    parsed = Wcs.from_header(header(wcs, "cd"))
    assert parsed is not None
    assert np.allclose(parsed.cd, wcs.cd)
    assert parsed.crpix == wcs.crpix

    pc = Wcs.from_header(header(wcs, "pc"))
    assert pc is not None and np.allclose(pc.cd, wcs.cd)

    # CROTA2 is the AIPS convention: CD = [[s cos, -s sin], [s sin, s cos]].
    angle = 30.0
    head = header(wcs)
    for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        head.pop(key)
    head.update({"CDELT1": SCALE, "CDELT2": SCALE, "CROTA2": angle})
    rot = Wcs.from_header(head)
    assert rot is not None
    truth = SCALE * np.array([
        [math.cos(math.radians(angle)), -math.sin(math.radians(angle))],
        [math.sin(math.radians(angle)), math.cos(math.radians(angle))],
    ])
    assert np.allclose(rot.cd, truth)

    bad = header(wcs)
    bad["CTYPE1"] = "RA---SIN"
    assert Wcs.from_header(bad) is None
    bad = header(wcs)
    bad.pop("CRVAL1")
    assert Wcs.from_header(bad) is None
    assert Wcs.from_header(None) is None
    print("header parsing ok")


def test_homography():
    src = base_wcs()
    angle = math.radians(4.0)
    zoom = 1.01
    M = zoom * np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    tx, ty = 37.0, -21.0
    c1 = np.array([src.crpix[0] - 1.0, src.crpix[1] - 1.0])
    c2 = c1 + np.array([tx, ty])
    dst = Wcs(
        crpix=(c2[0] + 1.0, c2[1] + 1.0),
        crval=src.crval,
        cd=src.cd @ np.linalg.inv(M),
    )
    H = homography(src, dst, (HEIGHT, WIDTH))
    assert H is not None
    # Compose the mapping explicitly: p2 = c2 + M (p1 - c1).
    truth = np.array([
        [M[0, 0], M[0, 1], c2[0] - (M[0, 0] * c1[0] + M[0, 1] * c1[1])],
        [M[1, 0], M[1, 1], c2[1] - (M[1, 0] * c1[0] + M[1, 1] * c1[1])],
        [0.0, 0.0, 1.0],
    ])
    for x, y in ((0.0, 0.0), (1999.0, 1399.0), (640.5, 820.25)):
        got = H @ np.array([x, y, 1.0])
        got = got[:2] / got[2]
        want = truth @ np.array([x, y, 1.0])
        want = want[:2] / want[2]
        assert np.allclose(got, want, atol=1e-6), (x, y, got, want)
    print("WCS homography ok")


def _stars(count: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xy = np.stack([
        rng.uniform(60.0, WIDTH - 60.0, count),
        rng.uniform(60.0, HEIGHT - 60.0, count),
    ], axis=1)
    flux = rng.uniform(0.1, 1.0, count)
    return np.concatenate([xy, flux[:, None]], axis=1).astype(np.float32)


def _map(stars: np.ndarray, H: np.ndarray, noise: float = 0.1) -> np.ndarray:
    rng = np.random.default_rng(5)
    pts = np.concatenate([stars[:, :2], np.ones((len(stars), 1))], axis=1)
    out = pts @ H.T
    out = out[:, :2] / out[:, 2:3]
    out += rng.normal(0.0, noise, out.shape)
    return np.concatenate([out, stars[:, 2:3]], axis=1).astype(np.float32)


def test_seeded_alignment():
    angle = math.radians(6.0)
    M = np.array([[math.cos(angle), -math.sin(angle)],
                  [math.sin(angle), math.cos(angle)]])
    c = np.array([WIDTH / 2.0, HEIGHT / 2.0])
    H = np.array([[M[0, 0], M[0, 1], c[0] - M[0, 0] * c[0] - M[0, 1] * c[1]],
                  [M[1, 0], M[1, 1], c[1] - M[1, 0] * c[0] - M[1, 1] * c[1]],
                  [0.0, 0.0, 1.0]])

    ref = _stars(250)
    img = _map(ref, H)
    al = estimate_alignment(ref, img, (HEIGHT, WIDTH), (HEIGHT, WIDTH),
                            mode="rotation", seed_H=H)
    assert al.success, al.note
    assert al.rms < 0.5, al.rms
    truth = _map(ref, H, noise=0.0)
    got = al.map_points(ref[:, :2])
    err = np.linalg.norm(got - truth[:, :2], axis=1)
    assert float(np.median(err)) < 1.0, float(np.median(err))
    print(f"seeded 6 deg rotation recovered (rms {al.rms:.2f}px)")

    # Sparse lists: a seed is what makes these tractable.
    ref_small = _stars(12, seed=3)
    img_small = _map(ref_small, H)
    al_small = estimate_alignment(
        ref_small, img_small, (HEIGHT, WIDTH), (HEIGHT, WIDTH),
        mode="rotation", seed_H=H)
    assert al_small.success, al_small.note
    assert al_small.rms < 0.6, al_small.rms
    print(f"seeded sparse field ok ({al_small.inliers} stars, "
          f"rms {al_small.rms:.2f}px)")

    # A hopeless seed must not poison the normal path.
    bad_seed = np.array([[1.0, 0.0, 1500.0], [0.0, 1.0, 1200.0], [0.0, 0.0, 1.0]])
    al_bad = estimate_alignment(
        ref, img, (HEIGHT, WIDTH), (HEIGHT, WIDTH),
        mode="rotation", seed_H=bad_seed)
    assert al_bad.success, al_bad.note
    assert al_bad.rms < 0.6, al_bad.rms
    print("bad seed falls back to triangle matching")


def main():
    test_round_trip()
    test_header_round_trip()
    test_pipeline_writes_wcs_to_fits()
    test_scaled()
    test_header_parsing()
    test_homography()
    test_seeded_alignment()
    print("\nALL WCS TESTS PASSED")


if __name__ == "__main__":
    main()
