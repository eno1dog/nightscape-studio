"""Frame-weighting checks: inverse-variance math and integration plumbing.

Run with:  .venv/bin/python tests/test_weighting.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.align import Alignment
from milkyway_stacker.config import StackSettings
from milkyway_stacker.pipeline import _frame_weights
from milkyway_stacker.stack import stack_images

H, W = 96, 96
TRUTH = np.full((H, W, 3), 0.12, np.float32)
ALPHA = np.ones((H, W), np.float32)


def _frames(sigmas: np.ndarray, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [TRUTH + rng.normal(0.0, s, TRUTH.shape).astype(np.float32)
            for s in sigmas]


def _stack(frames, weights=None, **overrides):
    settings = StackSettings(method="select", mode="stars", **overrides)
    out, valid, stats = stack_images(
        frames, [Alignment() for _ in frames], settings, ALPHA,
        weights=weights,
    )
    return out, valid, stats


def _rms(image: np.ndarray, valid: np.ndarray) -> float:
    err = (image[..., 0] - TRUTH[..., 0])[valid]
    return float(np.sqrt(np.mean(err * err)))


def test_weights_follow_inverse_variance():
    sigmas = np.array([0.010, 0.020, 0.005, 0.010, 0.080])
    w = _frame_weights(list(sigmas), list(range(len(sigmas))))
    assert w is not None
    w = np.asarray(w)
    # The median frame (σ 0.010) is the reference, so it weighs exactly 1.
    assert abs(np.median(w) - 1.0) < 1e-6, np.median(w)
    # σ 0.005 must weigh four times σ 0.010 (1/σ²).
    assert abs(w[2] / w[0] - 4.0) < 0.02, w
    # The 0.080 outlier is capped: four times noisier than the clean frame
    # would be 1/16 of its weight, and that is exactly where the clip lands.
    assert abs(w[0] / w[4] - 4.0) < 0.05, w
    assert w.min() >= 0.2 and w.max() <= 4.0 + 1e-6
    print("inverse-variance weights reference the median frame and cap at 16:1")


def test_weights_track_indices():
    noise = [0.01, 0.02, 0.04, 0.01]
    w = _frame_weights(noise, [0, 2])
    assert w is not None and len(w) == 2
    # Frame 2 is four times as noisy as frame 0, so its variance is 16×.
    assert abs(w[0] / w[1] - 16.0) < 0.2, w
    assert w[0] > w[1]
    print("weights are built from the frames actually integrated")


def test_degenerate_inputs():
    assert _frame_weights([], []) is None
    assert _frame_weights([0.0, 0.0], [0, 1]) is None
    assert _frame_weights([0.01, 0.02], [0]) is None
    uniform = [0.0123] * 8
    assert _frame_weights(uniform, list(range(8))) is None
    print("uniform or unmeasurable noise falls back to no weighting")


def test_star_fwhm_matches_a_gaussian():
    """The measured FWHM must track a known Gaussian width."""
    from milkyway_stacker.stars import _refine_full, star_fwhm

    size = 61
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for sigma in (1.0, 1.5, 2.0):
        img = np.exp(-((xx - 30.0) ** 2 + (yy - 30.0) ** 2)
                     / (2.0 * sigma * sigma))[..., None].repeat(3, axis=2)
        img = np.clip(img + 0.01, 0, 1).astype(np.float32)
        stars = np.array([[30.0, 30.0, 1.0]], np.float32)
        out = _refine_full(img, stars, 1.0, with_shape=True)
        assert out.shape == (1, 4), out.shape
        measured = float(out[0, 3])
        want = 2.3548 * sigma
        assert abs(measured - want) / want < 0.10, (sigma, measured, want)
        assert abs(star_fwhm(out, minimum=1) - measured) < 1e-6
    # Without the flag the shape is unchanged, so existing callers are safe.
    plain = _refine_full(img, stars.copy(), 1.0)
    assert plain.shape == (1, 3), plain.shape
    print("star FWHM matches known Gaussian widths")


def test_shape_weighting_downweights_soft_frames():
    uniform = [0.010] * 4
    soft = _frame_weights(uniform, [0, 1, 2, 3],
                          [2.0, 4.0, 2.0, 2.0])
    assert soft is not None
    soft = np.asarray(soft)
    # Twice the FWHM means a quarter of the weight; the median stays 1.
    assert abs(soft[1] - 0.25) < 0.02, soft
    assert abs(np.median(soft) - 1.0) < 1e-6, soft
    # A missing or degenerate shape measurement is neutral, not a revision.
    assert _frame_weights(uniform, [0, 1, 2, 3],
                          [None, 3.0, None, 3.0]) is None
    assert _frame_weights(uniform, [0, 1], [1e-9, 0.0]) is None
    print("star-size weighting down-weights soft frames only")


def test_weighted_mean_beats_plain_mean():
    # A mixed-exposure night: σ falls with the square root of exposure time,
    # so every frame is legitimate but they are not equally informative.
    n = 16
    sigmas = 0.010 * np.sqrt(8.0 / np.linspace(8.0, 32.0, n))
    frames = _frames(sigmas, seed=11)
    weights = _frame_weights(list(sigmas), list(range(n)))
    assert weights is not None

    plain, valid, _ = _stack(frames)
    weighted, wvalid, stats = _stack(frames, weights=weights)
    plain_rms, weighted_rms = _rms(plain, valid), _rms(weighted, wvalid)
    ideal = 1.0 / np.sqrt(np.sum(1.0 / sigmas ** 2))

    assert weighted_rms < plain_rms * 0.97, (weighted_rms, plain_rms)
    assert abs(weighted_rms - ideal) < abs(plain_rms - ideal), (
        weighted_rms, plain_rms, ideal)
    assert stats.get("weighted") is True
    assert 0.0 < stats["weight_min"] < stats["weight_max"]
    print(f"weighted rms {weighted_rms:.5f} < plain {plain_rms:.5f} "
          f"(ideal {ideal:.5f})")


def test_equal_weights_are_a_no_op():
    frames = _frames(np.full(9, 0.01), seed=5)
    plain, pvalid, pstats = _stack(frames)
    same, svalid, sstats = _stack(frames, weights=[1.0] * len(frames))
    assert np.array_equal(plain, same)
    assert np.array_equal(pvalid, svalid)
    assert not sstats.get("weighted")
    assert not pstats.get("weighted")
    print("all-ones weights reproduce the unweighted stack exactly")


def test_weight_length_is_checked():
    frames = _frames(np.full(4, 0.01), seed=2)
    try:
        _stack(frames, weights=[1.0, 2.0])
    except ValueError as exc:
        assert "per frame" in str(exc)
    else:
        raise AssertionError("a short weight list should be rejected")
    print("weight count is validated")


def test_every_integration_method_uses_the_weights():
    n = 10
    sigmas = 0.010 * np.sqrt(8.0 / np.linspace(8.0, 32.0, n))
    frames = _frames(sigmas, seed=13)
    weights = _frame_weights(list(sigmas), list(range(n)))
    for method in ("select", "freeze", "accumulate"):
        settings = StackSettings(method=method, mode="stars")
        _out, _valid, stats = stack_images(
            frames, [Alignment() for _ in range(n)], settings, ALPHA,
            weights=weights,
        )
        assert stats.get("weighted") is True, (method, stats)
        assert stats["weight_max"] > stats["weight_min"], (method, stats)
    print("select, freeze and accumulate all weight the integration")


def main():
    test_weights_follow_inverse_variance()
    test_weights_track_indices()
    test_star_fwhm_matches_a_gaussian()
    test_shape_weighting_downweights_soft_frames()
    test_degenerate_inputs()
    test_weighted_mean_beats_plain_mean()
    test_every_integration_method_uses_the_weights()
    test_equal_weights_are_a_no_op()
    test_weight_length_is_checked()
    print("\nALL WEIGHTING TESTS PASSED")


if __name__ == "__main__":
    main()
