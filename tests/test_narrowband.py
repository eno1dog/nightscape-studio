"""Narrowband channel combination: registration, balance and palettes."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.narrowband import (  # noqa: E402
    PALETTES,
    CombineError,
    combine_narrowband,
)


def _star_field(shape=(420, 520), sky=0.05, seed=4, shift=(0.0, 0.0),
                scale=1.0, n_stars=28):
    """A noisy sky with round Gaussian stars, shifted and scaled."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w), sky, np.float32)
    img += rng.normal(0.0, 0.004, (h, w)).astype(np.float32)
    for _ in range(n_stars):
        x = rng.uniform(25, w - 25)
        y = rng.uniform(25, h - 25)
        amp = rng.uniform(0.25, 0.9)
        sigma = 1.6
        cx = scale * (x - w / 2) + w / 2 + shift[0]
        cy = scale * (y - h / 2) + h / 2 + shift[1]
        img += amp * np.exp(
            -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return np.repeat(np.clip(img, 0, 1)[..., None], 3, axis=2)


def _centroid(img, x, y, radius=6):
    h, w = img.shape[:2]
    x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius + 1)
    y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius + 1)
    patch = img[y0:y1, x0:x1, 0].astype(np.float64)
    patch = np.clip(patch - np.median(patch), 0, None)
    if patch.sum() <= 0:
        return float("nan"), float("nan")
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return (float((xs * patch).sum() / patch.sum()),
            float((ys * patch).sum() / patch.sum()))


def test_palettes_map_the_expected_channels():
    ha = np.full((64, 64, 3), 0.20, np.float32)
    o3 = np.full((64, 64, 3), 0.10, np.float32)
    sii = np.full((64, 64, 3), 0.30, np.float32)
    hoo, _ = combine_narrowband(ha, o3, None, palette="hoo", normalize=False,
                                align=False)
    sho, _ = combine_narrowband(ha, o3, sii, palette="sho", normalize=False,
                                align=False)
    hso, _ = combine_narrowband(ha, o3, sii, palette="hso", normalize=False,
                                align=False)
    assert np.allclose(hoo[0, 0], [0.20, 0.10, 0.10], atol=1e-3), hoo[0, 0]
    assert np.allclose(sho[0, 0], [0.30, 0.20, 0.10], atol=1e-3), sho[0, 0]
    assert np.allclose(hso[0, 0], [0.20, 0.30, 0.10], atol=1e-3), hso[0, 0]
    # HOO must not process or log a gain for SII.
    _, info = combine_narrowband(ha, o3, sii, palette="hoo",
                                 normalize=True, align=False)
    assert "sii" not in info.gains, info.to_dict()
    assert set(PALETTES) == {"hoo", "sho", "hso"}
    print("palettes map SII/Hα/OIII onto RGB correctly")


def test_channels_are_registered():
    ha = _star_field(sky=0.05, seed=7)
    o3 = _star_field(sky=0.05, seed=7, shift=(4.0, 2.5), scale=1.002)
    rgb, info = combine_narrowband(ha, o3, None, palette="hoo",
                                   normalize=True, align=True)
    assert info.aligned.get("o3") is True, info.to_dict()
    assert info.rms["o3"] < 1.0, info.to_dict()
    # Compare one bright star's position in the R and G planes.
    peak = np.unravel_index(int(np.argmax(ha[..., 0])), ha.shape[:2])
    x0, y0 = _centroid(ha, peak[1], peak[0])
    x1, y1 = _centroid(rgb, peak[1], peak[0])
    assert abs(x1 - x0) < 1.2 and abs(y1 - y0) < 1.2, (x0, y0, x1, y1)
    print(f"OIII registered onto Hα (RMS {info.rms['o3']:.2f} px)")


def test_normalisation_levels_the_sky():
    ha = _star_field(sky=0.05, seed=11)
    o3 = _star_field(sky=0.015, seed=11)
    raw, _ = combine_narrowband(ha, o3, None, palette="hoo",
                                normalize=False, align=False)
    balanced, info = combine_narrowband(ha, o3, None, palette="hoo",
                                        normalize=True, align=False)
    # HOO puts OIII in G and B; the sky medians must agree after balancing.
    sky_raw = np.median(raw[::8, ::8].reshape(-1, 3), axis=0)
    sky_bal = np.median(balanced[::8, ::8].reshape(-1, 3), axis=0)
    assert abs(float(sky_bal[1]) - float(sky_bal[0])) < 0.004, sky_bal
    assert abs(float(sky_bal[2]) - float(sky_bal[0])) < 0.004, sky_bal
    assert abs(float(sky_raw[1]) - float(sky_raw[0])) > 0.02, sky_raw
    assert 2.5 < info.gains["o3"] < 4.0, info.to_dict()
    print("channel balance neutralises a weak OIII sky")


def test_missing_channel_and_bad_palette_are_reported():
    ha = np.full((16, 16, 3), 0.1, np.float32)
    o3 = np.full((16, 16, 3), 0.1, np.float32)
    try:
        combine_narrowband(ha, None, None, palette="hoo")
    except CombineError as exc:
        assert "OIII" in str(exc), exc
    else:
        raise AssertionError("HOO without OIII should fail")
    try:
        combine_narrowband(ha, o3, None, palette="cmyk")
    except CombineError as exc:
        assert "Unknown palette" in str(exc), exc
    else:
        raise AssertionError("an unknown palette should fail")
    print("missing channels and unknown palettes are rejected")


def main():
    test_palettes_map_the_expected_channels()
    test_channels_are_registered()
    test_normalisation_levels_the_sky()
    test_missing_channel_and_bad_palette_are_reported()
    print("\nALL NARROWBAND TESTS PASSED")


if __name__ == "__main__":
    main()
