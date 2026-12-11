"""Numerical checks for local sky-background normalisation.

Run with:  .venv/bin/python tests/test_localnorm.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.align import Alignment
from milkyway_stacker.config import StackSettings
from milkyway_stacker.imageops import luma
from milkyway_stacker.localnorm import (
    MAX_OFFSET,
    _tile_percentiles,
    fit_corrections,
)
from milkyway_stacker.stack import (
    _apply_correction_band,
    stack_images,
)

H, W = 300, 400


def _scene(rng, stars=True, nebula=False, background=0.02):
    img = np.full((H, W, 3), background, np.float32)
    img += rng.normal(0, 0.0012, img.shape).astype(np.float32)
    if stars:
        for _ in range(60):
            x = int(rng.integers(6, W - 6))
            y = int(rng.integers(6, H - 6))
            img[y - 1:y + 2, x - 1:x + 2] += rng.uniform(0.25, 0.65)
    if nebula:
        yy, xx = np.mgrid[0:H, 0:W]
        glow = np.exp(-(((xx - 210) / 55) ** 2 + ((yy - 150) / 38) ** 2))
        img += (glow * 0.055)[..., None]
    return np.clip(img, 0.0, 1.0)


def _gradient(ax, ay, base=0.0):
    yy, xx = np.mgrid[0:H, 0:W]
    return (base + ax * xx / W + ay * yy / H).astype(np.float32)


def _coarse_background(image, n=8):
    """20th percentile of each tile, on a coarse grid."""
    y = luma(image)
    out = np.zeros((n, n), np.float32)
    for gy in range(n):
        for gx in range(n):
            tile = y[gy * H // n:(gy + 1) * H // n,
                     gx * W // n:(gx + 1) * W // n]
            out[gy, gx] = np.percentile(tile, 20)
    return out


def _plane_gradient(coarse):
    """Magnitude of the best-fit plane slope across the coarse map."""
    yy, xx = np.mgrid[0:coarse.shape[0], 0:coarse.shape[1]]
    A = np.stack([np.ones(coarse.size), xx.ravel(), yy.ravel()], axis=1)
    coef, *_ = np.linalg.lstsq(A, coarse.ravel(), rcond=None)
    return float(np.hypot(coef[1], coef[2]))


def _star_flux(image, x, y, r=2):
    """Flux above the local background in a small box around a star."""
    L = luma(image)
    patch = L[y - r:y + r + 1, x - r:x + r + 1]
    ring = np.concatenate([
        L[y - r - 6:y - r, x - r:x + r + 1].ravel(),
        L[y + r + 1:y + r + 7, x - r:x + r + 1].ravel(),
    ])
    return float(patch.sum() - np.median(ring) * patch.size)


def test_gradient_is_removed():
    rng = np.random.default_rng(11)
    base = _scene(rng)
    f1 = np.clip(base + _gradient(0.012, -0.009, 0.010)[..., None], 0, 1)
    f2 = np.clip(base + _gradient(-0.007, 0.012, 0.006)[..., None], 0, 1)
    arrays = [base, f1, f2]
    transforms = [Alignment() for _ in arrays]
    alpha = np.ones((H, W), np.float32)

    settings = StackSettings(method="accumulate", mode="stars")
    raw, _, _ = stack_images(arrays, transforms, settings, alpha)
    corrections = fit_corrections(arrays, transforms, alpha, 0)
    assert corrections[0] is None, "the reference must stay untouched"
    assert all(c is not None for c in corrections[1:]), corrections

    fixed, _, _ = stack_images(arrays, transforms, settings, alpha,
                               corrections=corrections)

    raw_bg = _coarse_background(raw)
    fixed_bg = _coarse_background(fixed)
    raw_spread = float(np.std(raw_bg))
    fixed_spread = float(np.std(fixed_bg))
    raw_grad = _plane_gradient(raw_bg)
    fixed_grad = _plane_gradient(fixed_bg)
    assert fixed_spread < 0.5 * raw_spread, (fixed_spread, raw_spread)
    assert fixed_grad < 0.2 * raw_grad, (fixed_grad, raw_grad)
    # The corrected background should sit on the reference's level.
    assert abs(float(np.median(fixed_bg)) - float(np.median(_coarse_background(base)))) < 3e-4

    # No visible step between the left and right half (a seam in one frame).
    raw_step = abs(float(np.percentile(luma(raw)[:, :W // 2], 20))
                   - float(np.percentile(luma(raw)[:, W // 2:], 20)))
    fixed_step = abs(float(np.percentile(luma(fixed)[:, :W // 2], 20))
                     - float(np.percentile(luma(fixed)[:, W // 2:], 20)))
    assert fixed_step < 1.0 / 255.0, fixed_step
    assert fixed_step < raw_step, (fixed_step, raw_step)
    print(f"gradient removed: background spread {raw_spread:.2e} -> "
          f"{fixed_spread:.2e}, plane slope {raw_grad:.2e} -> {fixed_grad:.2e}, "
          f"half step {raw_step:.2e} -> {fixed_step:.2e}")


def test_star_flux_is_preserved():
    rng = np.random.default_rng(12)
    base = _scene(rng)
    f1 = np.clip(base + _gradient(0.010, 0.008, 0.008)[..., None], 0, 1)
    arrays = [base, f1]
    transforms = [Alignment(), Alignment()]
    alpha = np.ones((H, W), np.float32)
    settings = StackSettings(method="accumulate", mode="stars")

    raw, _, _ = stack_images(arrays, transforms, settings, alpha)
    corrections = fit_corrections(arrays, transforms, alpha, 0)
    fixed, _, _ = stack_images(arrays, transforms, settings, alpha,
                               corrections=corrections)

    L = luma(base)
    spots = []
    for _ in range(2000):
        y = int(rng.integers(10, H - 10))
        x = int(rng.integers(10, W - 10))
        if L[y, x] > 0.35:
            spots.append((x, y))
        if len(spots) == 5:
            break
    assert len(spots) == 5
    for x, y in spots:
        before = _star_flux(raw, x, y)
        after = _star_flux(fixed, x, y)
        rel = abs(after - before) / max(before, 1e-9)
        assert rel < 0.01, (x, y, before, after, rel)
    print("star flux preserved within 1%")


def test_nebula_survives():
    rng = np.random.default_rng(13)
    base = _scene(rng, nebula=True)
    # Same scene, slightly different sky level: no real gradient shape.
    f1 = np.clip(base + 0.004, 0, 1)
    arrays = [base, f1]
    transforms = [Alignment(), Alignment()]
    alpha = np.ones((H, W), np.float32)
    settings = StackSettings(method="accumulate", mode="stars")

    corrections = fit_corrections(arrays, transforms, alpha, 0)
    fixed, _, _ = stack_images(arrays, transforms, settings, alpha,
                               corrections=corrections)

    yy, xx = np.mgrid[0:H, 0:W]
    glow = np.exp(-(((xx - 210) / 55) ** 2 + ((yy - 150) / 38) ** 2))
    core = (glow > 0.8) & (luma(base) < 0.12)
    rim = (glow > 0.05) & (glow < 0.15) & (luma(base) < 0.12)
    before = float(luma(base)[core].mean())
    after = float(luma(fixed)[core].mean())
    assert abs(after - before) / before < 0.01, (before, after)
    # The nebula's contrast above the surrounding sky must survive too.
    def contrast(image):
        return float(luma(image)[core].mean() - luma(image)[rim].mean())
    base_contrast = contrast(base)
    fixed_contrast = contrast(fixed)
    assert abs(fixed_contrast - base_contrast) / base_contrast < 0.02, (
        base_contrast, fixed_contrast)
    print(f"nebula core preserved: {before:.5f} -> {after:.5f}, "
          f"contrast {base_contrast:.5f} -> {fixed_contrast:.5f}")


def test_identical_frames_are_identity():
    rng = np.random.default_rng(14)
    base = _scene(rng, nebula=True)
    arrays = [base.copy(), base.copy(), base.copy()]
    corrections = fit_corrections([a.copy() for a in arrays],
                                 [Alignment() for _ in arrays],
                                 np.ones((H, W), np.float32), 0)
    for correction in corrections[1:]:
        assert correction is not None
        assert float(np.abs(correction.offset).max()) < 1e-6
        assert correction.span < 1e-6
    print("identical frames give an identity correction")


def test_foreground_is_not_corrected():
    rng = np.random.default_rng(15)
    arrays = [_scene(rng), _scene(rng)]
    transforms = [Alignment(), Alignment()]
    alpha = np.ones((H, W), np.float32)
    alpha[200:, :] = 0.0                     # bottom third is foreground
    corrections = fit_corrections(arrays, transforms, alpha, 0)
    assert corrections[1] is not None
    # A constant, non-zero correction must fade out where alpha is zero.
    map_ = np.full((12, 16), 0.02, np.float32)
    from types import SimpleNamespace
    band = np.full((H, W, 3), 0.1, np.float32)
    _apply_correction_band(band, SimpleNamespace(offset=map_), alpha, 0, H, H)
    assert np.allclose(band[200:], 0.1, atol=1e-6), "foreground moved"
    assert np.isclose(float(band[:190].mean()), 0.12, atol=1e-4)
    print("foreground alpha keeps its brightness")


def test_alignment_is_honoured():
    """A shifted frame must be compared in reference coordinates."""
    rng = np.random.default_rng(16)
    base = _scene(rng, stars=False)
    shift = (7, -9)
    shifted = np.roll(base, shift, axis=(0, 1))
    shifted += _gradient(0.010, 0.008, 0.004)[..., None]
    arrays = [base, np.clip(shifted, 0, 1)]
    Hmat = np.array([[1.0, 0.0, shift[1]],
                     [0.0, 1.0, shift[0]],
                     [0.0, 0.0, 1.0]], np.float64)
    transforms = [Alignment(), Alignment(H=Hmat)]
    alpha = np.ones((H, W), np.float32)
    alpha[:16, :] = 0.0                       # hide the wrapped border
    alpha[:, :16] = 0.0
    corrections = fit_corrections(arrays, transforms, alpha, 0)
    assert corrections[1] is not None
    assert corrections[1].median_offset < 0.0, (
        "a frame with an added positive gradient must be darkened")

    settings = StackSettings(method="accumulate", mode="stars")
    fixed, _, _ = stack_images(arrays, transforms, settings, alpha,
                               corrections=corrections)
    ref = float(np.percentile(luma(base)[40:-40, 40:-40], 20))
    got = float(np.percentile(luma(fixed)[40:-40, 40:-40], 20))
    assert abs(got - ref) < 5e-4, (got, ref)
    print(f"shifted frame corrected in reference coordinates "
          f"({ref:.5f} -> {got:.5f})")


def test_band_rows_are_sampled_correctly():
    """A band must sample its own rows of the map, not squeeze the whole map."""
    import cv2
    from types import SimpleNamespace

    frame_h, w = 600, 40
    map_ = np.tile(np.arange(12, dtype=np.float32)[:, None], (1, 16)) * 0.001
    full = cv2.resize(map_, (w, frame_h), interpolation=cv2.INTER_LINEAR)
    for y0, y1 in ((0, 40), (250, 300), (400, 450), (560, 600)):
        band = np.zeros((y1 - y0, w, 3), np.float32)
        _apply_correction_band(
            band, SimpleNamespace(offset=map_), None, y0, y1, frame_h)
        expected = full[y0:y1]
        assert np.allclose(band[..., 0], expected, atol=5e-5), (
            y0, y1, float(np.abs(band[..., 0] - expected).max()))
    print("band rows sampled correctly")


def test_alpha_makes_a_tile_unusable():
    rng = np.random.default_rng(17)
    image = _scene(rng)
    valid = np.zeros((H, W), bool)
    valid[: H // 2] = True
    p20, p80 = _tile_percentiles(luma(image), valid, (8, 8))
    assert np.all(np.isfinite(p20[:4]))
    assert np.all(np.isnan(p20[4:])), "foreground tiles must be rejected"
    print("masked tiles rejected")


def test_limits_and_gating():
    rng = np.random.default_rng(18)
    base = _scene(rng)
    # A gradient far beyond the clamp must not produce a wild correction.
    extreme = np.clip(base + _gradient(0.4, 0.4)[..., None], 0, 1)
    corrections = fit_corrections(
        [base, extreme], [Alignment(), Alignment()],
        np.ones((H, W), np.float32), 0)
    assert corrections[1] is not None
    assert float(np.abs(corrections[1].offset).max()) <= MAX_OFFSET + 1e-6

    # Too few frames: nothing to do.
    assert fit_corrections([base], [Alignment()],
                           np.ones((H, W), np.float32), 0) == [None]

    # Frames outside the aligned set are left alone.
    arrays = [base, _scene(rng), _scene(rng)]
    corrections = fit_corrections(
        arrays, [Alignment() for _ in arrays],
        np.ones((H, W), np.float32), 0, indices=[0, 1])
    assert corrections[1] is not None
    assert corrections[2] is None

    for settings, needle in (
        (StackSettings(mode="trails", local_norm=True), "star trails"),
        (StackSettings(method="align_only", local_norm=True), "Align only"),
        (StackSettings(timelapse=True, local_norm=True), "time-lapse"),
    ):
        assert any(needle in problem for problem in settings.validate()), (
            settings, settings.validate())
    assert StackSettings(local_norm=True).validate() == []
    print("clamps, empty inputs and gating ok")


def main():
    test_gradient_is_removed()
    test_star_flux_is_preserved()
    test_nebula_survives()
    test_identical_frames_are_identity()
    test_foreground_is_not_corrected()
    test_alignment_is_honoured()
    test_band_rows_are_sampled_correctly()
    test_alpha_makes_a_tile_unusable()
    test_limits_and_gating()
    print("\nALL LOCAL-NORMALISATION TESTS PASSED")


if __name__ == "__main__":
    main()
