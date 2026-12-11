"""Synthetic check for the fixed-tripod rotation alignment model.

Run with:  .venv/bin/python tests/test_align_rotation.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.align import _rodrigues, estimate_alignment


WIDTH = 2000
HEIGHT = 1400
FOCAL = 1800.0
ROTVEC = (
    math.radians(1.0),
    math.radians(-1.2),
    math.radians(3.7),
)
TX, TY = 8.0, -6.0


def rotation_homography(
    f: float,
    rotvec: tuple[float, float, float],
    cx: float,
    cy: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    """``q = pi(K R K^-1 p) + (tx, ty)`` as a 3x3 matrix."""
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    Kinv = np.array([[1.0 / f, 0.0, -cx / f], [0.0, 1.0 / f, -cy / f],
                     [0.0, 0.0, 1.0]])
    T = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])
    return T @ (K @ _rodrigues(*rotvec) @ Kinv)


def make_stars(seed: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts = np.stack([
        rng.uniform(80.0, WIDTH - 80.0, 250),
        rng.uniform(80.0, HEIGHT - 80.0, 250),
    ], axis=1)
    H = rotation_homography(FOCAL, ROTVEC, WIDTH / 2.0, HEIGHT / 2.0, TX, TY)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    mapped = hom @ H.T
    mapped = mapped[:, :2] / mapped[:, 2:3]
    mapped += rng.normal(0.0, 0.15, mapped.shape)

    flux = rng.uniform(0.05, 1.0, len(pts))
    order = np.argsort(flux)[::-1]
    ref = np.concatenate([pts[order], flux[order, None]], axis=1).astype(np.float32)
    img = np.concatenate([mapped[order], flux[order, None]], axis=1).astype(np.float32)
    return ref, img, H


def test_rotation_recovery():
    ref, img, truth_H = make_stars()
    al = estimate_alignment(ref, img, (HEIGHT, WIDTH), (HEIGHT, WIDTH),
                            mode="rotation")
    print("rotation:", al.summary())
    assert al.success, al.note
    assert al.kind == "rotation", al.kind
    assert al.rms < 0.6, f"RMS {al.rms:.3f}px"

    truth_angle = math.degrees(math.sqrt(sum(v * v for v in ROTVEC)))
    got_angle = math.degrees(math.sqrt(sum(v * v for v in al.rotvec)))
    print(f"rotation angle: {got_angle:.4f}° (true {truth_angle:.4f}°)")
    assert abs(got_angle - truth_angle) < 0.1, (got_angle, truth_angle)
    print(f"focal: {al.focal:.1f}px (true {FOCAL:.1f}px)")
    assert abs(al.focal - FOCAL) / FOCAL < 0.05

    err = np.linalg.norm(al.map_points(ref[:, :2]) - img[:, :2], axis=1)
    print(f"reprojection: max {err.max():.3f}px, mean {err.mean():.3f}px")
    assert err.max() < 1.0, err.max()
    return al


def test_rotation_matches_truth():
    ref, _img, truth_H = make_stars(seed=11)
    al = estimate_alignment(ref, _img, (HEIGHT, WIDTH), (HEIGHT, WIDTH),
                            mode="rotation")
    assert al.success, al.note
    hom = np.concatenate([ref[:, :2], np.ones((len(ref), 1))], axis=1)
    expected = hom @ truth_H.T
    expected = expected[:, :2] / expected[:, 2:3]
    err = np.linalg.norm(al.map_points(ref[:, :2]) - expected, axis=1)
    print(f"truth reprojection: max {err.max():.3f}px")
    assert err.max() < 1.0, err.max()


def test_radial_inverse_round_trip():
    from milkyway_stacker.align import Alignment

    # The lens normalisation puts the frame corners at s <= 1; inside that
    # range the inverse must recover the original coordinate exactly.
    for k1 in (-0.05, -0.20, -0.28, 0.15):
        al = Alignment(kind="similarity", k1=k1, cx=1000.0, cy=700.0,
                       rn=1600.0)
        x = np.array([300.0, 1700.0, 300.0, 1700.0, 1000.0, 1300.0])
        y = np.array([200.0, 200.0, 1200.0, 1200.0, 700.0, 900.0])
        fx, fy = al._radial(x, y, inverse=False)
        bx, by = al._radial(fx, fy, inverse=True)
        error = float(np.max(np.hypot(bx - x, by - y)))
        assert error < 1e-6, f"k1={k1}: radial inverse error {error:.6f}px"
        assert np.all(np.isfinite(bx)) and np.all(np.isfinite(by))

    # Beyond the fold there is no inverse; it must still return finite values
    # instead of flying off to a nonsense corner.
    al = Alignment(kind="similarity", k1=-0.28, cx=3000.0, cy=2000.0,
                   rn=1800.0)
    fx, fy = al._radial(np.array([0.0]), np.array([0.0]), inverse=False)
    bx, by = al._radial(fx, fy, inverse=True)
    assert np.all(np.isfinite(bx)) and np.all(np.isfinite(by))
    assert float(np.hypot(bx[0] - 3000.0, by[0] - 2000.0)) < 2200.0


def main():
    test_rotation_recovery()
    test_rotation_matches_truth()
    test_radial_inverse_round_trip()
    print("\nALL ROTATION ALIGNMENT TESTS PASSED")


if __name__ == "__main__":
    main()
