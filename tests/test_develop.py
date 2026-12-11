"""Standalone tests for the non-destructive develop engine.

Run with::

    .venv/bin/python tests/test_develop.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from milkyway_stacker.config import DevelopSettings  # noqa: E402
from milkyway_stacker.develop import (  # noqa: E402
    PRESETS,
    apply_crop,
    auto_stretch_params,
    fit_background,
    histogram,
    neutralize_sky,
    prepare_develop_linear,
    preset_settings,
    render_develop,
    render_preview,
    srgb_encode,
    subtract_background,
)


def _random_linear(height: int = 48, width: int = 64,
                   seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.05, 0.55, (height, width, 3)).astype(np.float32)


def _base_settings() -> DevelopSettings:
    settings = DevelopSettings()
    settings.segmentation = True
    settings.edge = 25.0
    return settings


def test_neutral_is_unchanged() -> None:
    linear = _random_linear()
    rendered = render_develop(linear, DevelopSettings())
    expected = srgb_encode(linear)
    error = float(np.max(np.abs(rendered - expected)))
    assert error < 1e-3, f"neutral render changed image by {error:.6f}"
    assert rendered.shape == linear.shape
    assert rendered.dtype == np.float32


def test_exposure_contrast_and_white_balance() -> None:
    linear = _random_linear()

    neutral = render_develop(linear, DevelopSettings())
    bright = DevelopSettings()
    bright.whole.exposure = 1.0
    brighter = render_develop(linear, bright)
    assert float(brighter.mean()) > float(neutral.mean()) + 0.05, \
        "positive exposure did not brighten the image"

    spread = DevelopSettings()
    spread.whole.contrast = 60.0
    contrasted = render_develop(linear, spread)
    assert float(contrasted.std()) > float(neutral.std()), \
        "positive contrast did not increase tonal spread"

    # A coloured sky background plus a few bright stars.
    height, width = 80, 96
    rng = np.random.default_rng(11)
    sky = np.empty((height, width, 3), dtype=np.float32)
    sky[..., 0] = 0.06
    sky[..., 1] = 0.15
    sky[..., 2] = 0.09
    stars = rng.random((height, width)) > 0.99
    sky[stars] = 1.0

    gains = neutralize_sky(sky)
    assert len(gains) == 3
    balanced = sky * np.asarray(gains, dtype=np.float32)[None, None, :]
    medians = np.median(balanced.reshape(-1, 3), axis=0)
    ratio = float(medians.max() / max(medians.min(), 1e-9))
    assert ratio < 1.02, f"sky was not neutralised (ratio {ratio:.4f})"


def test_histogram() -> None:
    linear = _random_linear()
    preview = render_preview(linear, DevelopSettings(), max_dim=128)
    assert preview.dtype == np.uint8
    hist = histogram(preview, bins=256)
    assert set(hist.keys()) == {"r", "g", "b", "luma"}
    for key, values in hist.items():
        assert isinstance(values, np.ndarray), f"{key} is not an array"
        assert values.shape == (256,), f"{key} has shape {values.shape}"
        assert np.all(np.isfinite(values)), f"{key} contains non-finite values"
        assert float(values.max()) <= 1.0 + 1e-6
        assert float(values.max()) > 0.9, f"{key} was not normalised"
        assert float(values.sum()) > 0.0


def test_crop_and_rotation() -> None:
    # Synthetic image: left half red, right half blue.
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[:, :100, 0] = 255
    image[:, 100:, 2] = 255

    cropped = apply_crop(image, [0.5, 0.0, 1.0, 1.0], 0.0)
    assert cropped.shape == (100, 100, 3), cropped.shape
    assert float(cropped[..., 2].mean()) > 250.0
    assert float(cropped[..., 0].mean()) < 5.0

    rotated = apply_crop(image, None, 30.0)
    # Rotation insets to the largest real-pixel rectangle instead of
    # mirroring the border, so the frame gets smaller.
    assert rotated.shape[:2] != image.shape[:2], rotated.shape
    assert rotated.shape[0] <= image.shape[0]
    assert rotated.shape[1] <= image.shape[1]
    assert rotated.shape[2] == 3

    linear = _random_linear(64, 80)
    settings = DevelopSettings()
    settings.rotation = 15.0
    settings.crop = [0.25, 0.25, 0.75, 0.75]
    rendered = render_develop(linear, settings)
    assert rendered.shape[:2] == (32, 40), rendered.shape


def test_per_part_sky_adjustment() -> None:
    linear = _random_linear(64, 64, seed=3)
    alpha = np.zeros((64, 64), dtype=np.float32)
    alpha[:, 32:] = 1.0

    base = render_develop(linear, _base_settings(), sky_alpha=alpha)

    settings = _base_settings()
    settings.sky.exposure = 1.0
    per_part = render_develop(linear, settings, sky_alpha=alpha)

    left_diff = float(np.max(np.abs(per_part[:, :32] - base[:, :32])))
    right_diff = float(np.max(np.abs(per_part[:, 32:] - base[:, 32:])))
    assert left_diff < 1e-3, f"foreground changed by {left_diff:.6f}"
    assert right_diff > 0.05, f"sky did not change (max {right_diff:.6f})"

    # With a neutral part adjustment the blend must reproduce the base.
    neutral_parts = render_develop(linear, _base_settings(), sky_alpha=alpha)
    assert np.array_equal(neutral_parts, base)


def test_presets() -> None:
    assert set(PRESETS.keys()) == {
        "Neutral", "Milky Way", "Star Trails", "Deep Sky"
    }
    linear = _random_linear(48, 64, seed=21)
    for name in PRESETS:
        settings = preset_settings(name)
        assert isinstance(settings, DevelopSettings)
        assert settings.preset == name
        rendered = render_develop(linear, settings)
        assert rendered.shape == linear.shape, name
        assert np.all(np.isfinite(rendered)), f"{name} produced non-finite data"
        assert float(rendered.min()) >= 0.0, name
        assert float(rendered.max()) <= 1.0, name

    first = preset_settings("Milky Way")
    second = preset_settings("Milky Way")
    assert first is not second
    assert first.whole is not second.whole
    original = second.whole.exposure
    first.whole.exposure = original + 4.0
    assert second.whole.exposure == original
    assert PRESETS["Milky Way"].whole.exposure == original

    neutral = preset_settings("does-not-exist")
    assert neutral.whole.is_neutral()


def test_shared_background_model() -> None:
    linear = _random_linear(64, 96, seed=13)
    yy, xx = np.mgrid[0:64, 0:96].astype(np.float32)
    linear = linear + 0.08 * (xx / 96.0)[..., None]
    model = fit_background(linear)
    assert model is not None
    first = subtract_background(linear, model=model)
    second = subtract_background(linear, model=model)
    assert np.array_equal(first, second), "the shared model is not deterministic"

    # Pre-processing once and rendering the prepared image must reproduce the
    # normal path, which is what keeps a time-lapse's stretch honest.
    settings = preset_settings("Deep Sky")
    settings.auto_stretch = True
    normal = render_develop(
        linear, settings,
        background=True, neutralize=True, scnr=True, repair_cores=True,
    )
    ready, alpha = prepare_develop_linear(linear, settings)
    params = auto_stretch_params(ready, None, alpha)
    fast = render_develop(
        ready, settings, preprocessed=True, stretch_params=params,
    )
    error = float(np.max(np.abs(normal - fast)))
    assert error < 1e-3, f"prepared path differs by {error:.6f}"


def test_integer_input_is_normalised_not_clipped() -> None:
    data = np.full((16, 16, 3), 3000, np.uint16)
    rendered = render_develop(data, DevelopSettings())
    # 3000/65535 = 0.0458 linear, about 0.235 after the sRGB encode.
    value = float(np.median(rendered))
    assert 0.15 < value < 0.35, f"uint16 input rendered at {value:.3f}"
    byte = np.full((16, 16, 3), 128, np.uint8)
    value = float(np.median(render_develop(byte, DevelopSettings())))
    assert 0.70 < value < 0.78, f"uint8 input rendered at {value:.3f}"


def main() -> None:
    test_neutral_is_unchanged()
    test_exposure_contrast_and_white_balance()
    test_histogram()
    test_crop_and_rotation()
    test_per_part_sky_adjustment()
    test_presets()
    test_shared_background_model()
    test_integer_input_is_normalised_not_clipped()
    print("ALL DEVELOP TESTS PASSED")


if __name__ == "__main__":
    main()
