"""Synthetic end-to-end checks for the stacking engine.

Run with:  .venv/bin/python tests/test_core.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from milkyway_stacker.align import estimate_alignment, identity_alignment
from milkyway_stacker.config import StackSettings
from milkyway_stacker.mask import SkyMask
from milkyway_stacker.stars import detect_stars
from milkyway_stacker.stack import stack_images
from milkyway_stacker.enhance import apply_enhancements


def render_stars(h: int, w: int, seed: int = 3, n: int = 260) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # a soft Milky Way band
    band_y = 0.55 * h + 0.12 * h * np.sin(xx[0] / w * math.pi * 1.2)
    band = np.exp(-((yy - band_y[None, :]) ** 2) / (2 * (0.16 * h) ** 2))
    img += (band[..., None] * np.array([0.035, 0.032, 0.045], np.float32))
    for _ in range(n):
        x = rng.uniform(8, w - 9)
        y = rng.uniform(8, h - 9)
        flux = rng.uniform(0.05, 0.9) ** 2.2
        sigma = rng.uniform(0.8, 1.9)
        amp = flux * 3.0
        x0, x1 = max(0, int(x - 6)), min(w, int(x + 7))
        y0, y1 = max(0, int(y - 6)), min(h, int(y + 7))
        gx = np.exp(-((xx[y0:y1, x0:x1] - x) ** 2) / (2 * sigma ** 2))
        gy = np.exp(-((yy[y0:y1, x0:x1] - y) ** 2) / (2 * sigma ** 2))
        color = np.array([1.0, rng.uniform(0.85, 1.0), rng.uniform(0.75, 0.98)], np.float32)
        img[y0:y1, x0:x1] += (gx * gy * amp)[..., None] * color
    img *= 0.9
    img += rng.normal(0, 0.004, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def to_u16(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 65535 + 0.5, 0, 65535).astype(np.uint16)


def known_similarity(base: np.ndarray, angle_deg: float, tx: float, ty: float,
                     scale: float, seed: int) -> np.ndarray:
    h, w = base.shape[:2]
    c = (w / 2, h / 2)
    a = scale * math.cos(math.radians(angle_deg))
    b = scale * math.sin(math.radians(angle_deg))
    M = np.array([
        [a, -b, c[0] - a * c[0] + b * c[1] + tx],
        [b, a, c[1] - b * c[0] - a * c[1] + ty],
    ], np.float32)
    out = cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rng = np.random.default_rng(seed)
    out = out + rng.normal(0, 0.004, out.shape).astype(np.float32)
    return np.clip(out, 0, 1)


def radial_model(shape, angle_deg: float, tx: float, ty: float,
                 scale: float, k1: float):
    """Forward map ``q = a * D(p) + t`` used by the lens test."""
    h, w = shape[:2]
    cx, cy = w / 2.0, h / 2.0
    rn = 0.5 * math.hypot(w, h)
    ang = math.radians(angle_deg)
    a = scale * complex(math.cos(ang), math.sin(ang))
    t = complex(tx, ty)

    def apply(p: np.ndarray) -> np.ndarray:
        dx = p[:, 0] - cx
        dy = p[:, 1] - cy
        f = 1.0 + k1 * (dx * dx + dy * dy) / (rn * rn)
        q = a * (cx + dx * f + 1j * (cy + dy * f)) + t
        return np.stack([q.real, q.imag], axis=1)

    return apply


def known_radial(base: np.ndarray, angle_deg: float, tx: float, ty: float,
                 scale: float, k1: float, seed: int) -> np.ndarray:
    """Warped image whose stars follow ``q = a * D(p) + t`` (barrel/pincushion)."""
    h, w = base.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    rn = 0.5 * math.hypot(w, h)
    ang = math.radians(angle_deg)
    a = scale * complex(math.cos(ang), math.sin(ang))
    t = complex(tx, ty)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    q = np.stack([xx.ravel(), yy.ravel()], axis=1)
    u = (q[:, 0] + 1j * q[:, 1] - t) / a
    vx, vy = u.real - cx, u.imag - cy
    # fixed-point inversion of v = d * (1 + k1 * |d|^2 / rn^2)
    dx, dy = vx.copy(), vy.copy()
    for _ in range(12):
        f = 1.0 + k1 * (dx * dx + dy * dy) / (rn * rn)
        dx, dy = vx / f, vy / f
    map_x = (cx + dx).reshape(h, w).astype(np.float32)
    map_y = (cy + dy).reshape(h, w).astype(np.float32)
    out = cv2.remap(base, map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rng = np.random.default_rng(seed)
    out = out + rng.normal(0, 0.004, out.shape).astype(np.float32)
    return np.clip(out, 0, 1)


def test_detection():
    base = render_stars(700, 1000)
    stars = detect_stars(to_u16(base), max_stars=400)
    print(f"detected stars: {len(stars)}")
    assert len(stars) > 40, "star detection failed"
    return base


def test_star_helpers():
    """Vectorised centroid / stratify must match the per-star loops."""
    from milkyway_stacker.stars import GRID_X, GRID_Y, _centroids, _stratify

    rng = np.random.default_rng(4)
    h, w = 60, 80
    res = rng.normal(0.0, 0.01, (h, w)).astype(np.float32)
    ys = rng.integers(0, h, 400)
    xs = rng.integers(0, w, 400)
    res[ys, xs] += rng.uniform(0.05, 0.6, 400)

    got = _centroids(res, ys, xs)
    offs = np.arange(-2, 3, dtype=np.float32)
    ref = []
    for y, x in zip(ys, xs):
        if y < 2 or x < 2 or y >= h - 2 or x >= w - 2:
            continue
        win = res[y - 2:y + 3, x - 2:x + 3]
        wt = np.clip(win, 0.0, None)
        total = float(wt.sum())
        if total <= 0:
            continue
        ref.append((x + float((wt * offs[None, :]).sum() / total),
                    y + float((wt * offs[:, None]).sum() / total), total))
    ref = np.asarray(ref, np.float32)
    assert ref.shape == got.shape, (ref.shape, got.shape)
    assert np.allclose(got, ref, atol=1e-5), float(np.abs(got - ref).max())

    cand = np.stack(
        [rng.uniform(0, w, 500), rng.uniform(0, h, 500),
         rng.uniform(0.01, 1.0, 500)], axis=1).astype(np.float32)
    cand = cand[np.argsort(cand[:, 2])[::-1]]
    for n in (40, 400):
        got = _stratify(cand, w, h, n)
        per_cell = max(3, n // (GRID_X * GRID_Y) + 2)
        gx = np.clip((cand[:, 0] * (GRID_X / w)).astype(int), 0, GRID_X - 1)
        gy = np.clip((cand[:, 1] * (GRID_Y / h)).astype(int), 0, GRID_Y - 1)
        counts = np.zeros(GRID_X * GRID_Y, int)
        keep = np.zeros(len(cand), bool)
        for i in range(len(cand)):
            key = gy[i] * GRID_X + gx[i]
            if counts[key] < per_cell:
                counts[key] += 1
                keep[i] = True
        ref = cand[keep][:n]
        assert ref.shape == got.shape, (n, ref.shape, got.shape)
        assert np.array_equal(ref, got), n
    print("centroid/stratify parity: ok")


def test_similarity(base):
    target = known_similarity(base, angle_deg=1.6, tx=18, ty=-11, scale=1.006, seed=10)
    ref_stars = detect_stars(to_u16(base), max_stars=400)
    tgt_stars = detect_stars(to_u16(target), max_stars=400)
    al = estimate_alignment(ref_stars, tgt_stars, base.shape[:2], target.shape[:2])
    print("similarity:", al.summary())
    assert al.success, al.note
    # predicted mapping of center
    c = np.array([[base.shape[1] / 2, base.shape[0] / 2]])
    pred = al.map_points(c)[0]
    expected = complex(base.shape[1] / 2 + 18, base.shape[0] / 2 - 11)
    print("center error px:", abs(complex(pred[0], pred[1]) - expected))
    assert abs(complex(pred[0], pred[1]) - expected) < 3.0
    assert al.rms < 2.0
    return target, al


def test_complex(base):
    h, w = base.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    dst = np.array([[30, 12], [w - 5, 40], [w - 45, h - 8], [10, h - 35]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    target = cv2.warpPerspective(base, H, (w, h), flags=cv2.INTER_LINEAR)
    target = np.clip(target + np.random.default_rng(12).normal(0, 0.004, target.shape), 0, 1)
    ref_stars = detect_stars(to_u16(base), max_stars=400)
    tgt_stars = detect_stars(to_u16(target), max_stars=400)
    al = estimate_alignment(ref_stars, tgt_stars, base.shape[:2], target.shape[:2],
                            mode="complex")
    print("complex:", al.summary())
    assert al.success, al.note
    pred = al.map_points(np.array([[w * 0.3, h * 0.4]]))[0]
    exp = cv2.perspectiveTransform(np.array([[[w * 0.3, h * 0.4]]], np.float32), H)[0, 0]
    err = float(np.linalg.norm(pred - exp))
    print("homography point error px:", err)
    assert err < 3.0


def test_lens(base):
    h, w = base.shape[:2]
    k1_true = 0.10
    target = known_radial(base, angle_deg=-1.3, tx=14, ty=-9,
                          scale=1.002, k1=k1_true, seed=13)
    ref_stars = detect_stars(to_u16(base), max_stars=400)
    tgt_stars = detect_stars(to_u16(target), max_stars=400)
    al = estimate_alignment(ref_stars, tgt_stars, base.shape[:2],
                            target.shape[:2], mode="lens")
    print("lens:", al.summary(), "k1", round(al.k1, 4))
    assert al.success, al.note
    assert abs(al.k1 - k1_true) < 0.015, f"k1 {al.k1:.4f} != {k1_true}"
    forward = radial_model(base.shape, -1.3, 14, -9, 1.002, k1_true)
    corners = np.array([[20, 20], [w - 20, 20], [w - 20, h - 20],
                        [20, h - 20], [w / 2, h / 2]], np.float64)
    err = np.linalg.norm(al.map_points(corners) - forward(corners), axis=1)
    print("lens corner error px:", np.round(err, 2))
    assert err.max() < 2.0


def test_stack(base):
    frames = []
    for i in range(6):
        ang = (i - 2.5) * 0.8
        tx = (i - 2.5) * 7
        ty = (i - 2.5) * 4
        frames.append(known_similarity(base, ang, tx, ty, 1.0, seed=20 + i))
    arrays = [to_u16(f) for f in frames]
    ref_stars = detect_stars(arrays[0], max_stars=400)
    transforms = [identity_alignment()]
    for i in range(1, len(arrays)):
        tgt = detect_stars(arrays[i], max_stars=400)
        al = estimate_alignment(ref_stars, tgt, base.shape[:2], base.shape[:2])
        assert al.success, (i, al.note)
        transforms.append(al)
    alpha = SkyMask().alpha(base.shape[0], base.shape[1])
    for method in ("accumulate", "select"):
        settings = StackSettings(method=method, auto_brightness=False, hdr=False)
        out, valid, stats = stack_images(arrays, transforms, settings, alpha)
        print(method, "valid", round(float(valid.mean()), 3), "range",
              round(float(out.min()), 4), round(float(out.max()), 4))
        assert valid.mean() > 0.8
        assert out.shape == arrays[0].shape
    return arrays, transforms, alpha


def test_freeze_and_enhance(arrays, transforms, alpha):
    settings = StackSettings(method="freeze", auto_brightness=True, hdr=True,
                             light_pollution="uneven", light_pollution_strength=0.5,
                             enhance_stars=True, enhance_strength=0.5)
    out, valid, stats = stack_images(arrays, transforms, settings, alpha)
    out = apply_enhancements(out, valid, alpha, settings)
    print("freeze+enhance", out.shape, float(out.min()), float(out.max()))
    assert np.isfinite(out).all()
    assert out.max() > 0.1
    assert out.min() >= 0.0


def test_trails(arrays, alpha):
    settings = StackSettings(mode="trails", trail_blend="lighten",
                             trail_comet=True, trail_tail=40,
                             gap_fill=True, gap_auto=True, gap_length=9,
                             auto_brightness=False, hdr=False)
    tr = [identity_alignment() for _ in arrays]
    out, valid, stats = stack_images(arrays, tr, settings, alpha)
    print("trails", out.shape, float(out.max()), stats.get("blend"))
    assert out.max() > 0
    assert stats.get("blend") == "lighten"

    for blend in ("darken", "average", "add", "multiply", "subtract"):
        blend_settings = StackSettings(
            mode="trails", trail_blend=blend,
            auto_brightness=False, hdr=False)
        out, valid, _ = stack_images(arrays[:4], tr[:4], blend_settings, alpha)
        assert np.isfinite(out).all() and out.max() > 0, blend

def main():
    base = test_detection()
    test_star_helpers()
    test_similarity(base)
    test_complex(base)
    test_lens(base)
    arrays, transforms, alpha = test_stack(base)
    test_freeze_and_enhance(arrays, transforms, alpha)
    test_trails(arrays, alpha)
    print("\nALL CORE TESTS PASSED")


if __name__ == "__main__":
    main()
