"""Standalone checks for star-trail processing and segmentation.

Run with:  .venv/bin/python tests/test_trails.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from milkyway_stacker.config import StackSettings
from milkyway_stacker.imageops import luma, to_float
from milkyway_stacker.mask import SkyMask
from milkyway_stacker.segmentation import auto_sky_alpha, segmentation_overlay
from milkyway_stacker.trails import (
    estimate_gap_length,
    fill_gaps,
    remove_streaks,
    stack_trails,
)


def to_u16(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 65535.0 + 0.5, 0, 65535).astype(np.uint16)


def stamp(img: np.ndarray, cx: float, cy: float, value: float,
          sigma: float = 1.4) -> None:
    """Add a small gaussian blob (a star/dot) to an RGB float image."""
    h, w = img.shape[:2]
    r = int(math.ceil(3.0 * sigma))
    x0 = max(0, int(cx) - r)
    x1 = min(w, int(cx) + r + 1)
    y0 = max(0, int(cy) - r)
    y1 = min(h, int(cy) + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
    patch = value * g[..., None]
    np.maximum(img[y0:y1, x0:x1], patch, out=img[y0:y1, x0:x1])


def make_blend_frames(n: int = 12, h: int = 240, w: int = 320):
    frames = []
    for i in range(n):
        f = np.full((h, w, 3), 0.02, np.float32)
        for sx, sy, val in ((40, 40, 0.35), (280, 60, 0.40), (250, 140, 0.30)):
            stamp(f, sx, sy, val)
        f[180:232, 40:282] = 0.15          # static foreground
        stamp(f, 20.0 + 6.0 * i, 100.0, 0.90, sigma=1.3)  # moving dot
        frames.append(to_u16(f))
    return frames


def make_moving_frames(n: int = 12, h: int = 240, w: int = 320,
                       shift: float = 6.0):
    frames = []
    for i in range(n):
        f = np.full((h, w, 3), 0.02, np.float32)
        for k in range(40):
            x = 18.0 + (k % 8) * 36.0 + i * shift
            y = 20.0 + (k // 8) * 40.0
            if 2 <= x < w - 2 and 2 <= y < h - 2:
                stamp(f, x, y, 0.90, sigma=1.2)
        frames.append(to_u16(f))
    return frames


# ---------------------------------------------------------------------------
def test_blend_modes(frames):
    h, w = frames[0].shape[:2]
    alpha = np.ones((h, w), np.float32)
    arrs = [to_float(a) for a in frames]
    stack = np.stack(arrs, axis=0)

    expected = {
        "lighten": np.max(stack, axis=0),
        "darken": np.min(stack, axis=0),
        "average": np.mean(stack, axis=0),
        "add": np.clip(np.sum(stack, axis=0), 0.0, 1.0),
        "multiply": np.clip(np.prod(stack, axis=0), 0.0, 1.0),
    }
    sub_stack = arrs[0].copy()
    for a in arrs[1:]:
        sub_stack -= a
    expected["subtract"] = np.clip(sub_stack, 0.0, 1.0)

    for mode, exp in expected.items():
        settings = StackSettings(mode="trails", trail_blend=mode,
                                 trail_comet=False)
        out, valid, stats = stack_trails(frames, settings, alpha)
        assert out.shape == (h, w, 3), (mode, out.shape)
        assert out.dtype == np.float32
        assert stats["method"] == "trails"
        assert stats["blend"] == mode
        assert stats["frames"] == len(frames)
        assert "valid_fraction" in stats and "tile_height" in stats
        err = float(np.max(np.abs(out - exp)))
        assert err < 2e-3, (mode, err)
        assert valid.all()
        print(f"  blend {mode:<8} max error {err:.5f}")


def test_comet(frames):
    h, w = frames[0].shape[:2]
    alpha = np.ones((h, w), np.float32)
    settings = StackSettings(mode="trails", trail_blend="lighten",
                             trail_comet=True, trail_tail=50.0,
                             trail_fade="end")
    out, valid, stats = stack_trails(frames, settings, alpha)
    assert stats["comet"] is True
    assert np.isfinite(out).all()

    n_tail = max(1.0, 0.5 * len(frames))
    w0 = max(0.02, math.exp(-(len(frames) - 1) / n_tail))
    early = float(out[100, 20].mean())          # only frame 0 has this dot
    head = float(out[100, 20 + 6 * (len(frames) - 1)].mean())
    assert early < head * 0.9, (early, head)
    assert abs(early - 0.90 * w0) < 5e-3, (early, 0.90 * w0)
    assert abs(head - 0.90) < 5e-3, head
    print(f"  comet early {early:.3f} < head {head:.3f} (w0={w0:.3f})")


def test_keep_foreground():
    frames = make_blend_frames()
    h, w = frames[0].shape[:2]
    # A light-painting stroke in the foreground, only in the first frame.
    f0 = to_float(frames[0]).copy()
    stamp(f0, 150.0, 205.0, 0.80, sigma=1.4)
    frames[0] = to_u16(f0)

    alpha = np.ones((h, w), np.float32)
    alpha[int(0.7 * h):] = 0.0

    settings = StackSettings(mode="trails", trail_blend="lighten",
                             trail_comet=True, trail_tail=50.0,
                             trail_fade="end")
    out, _, _ = stack_trails(frames, settings, alpha)
    plain_settings = StackSettings(mode="trails", trail_blend="lighten",
                                   trail_comet=False)
    plain_out, _, _ = stack_trails(frames, plain_settings,
                                   np.ones((h, w), np.float32))
    comet_out, _, _ = stack_trails(frames, settings,
                                   np.ones((h, w), np.float32))

    plain = float(plain_out[205, 150].mean())
    kept = float(out[205, 150].mean())
    assert abs(plain - 0.80) < 5e-3, plain
    assert abs(kept - plain) < 2e-3, (kept, plain)
    assert plain > float(comet_out[205, 150].mean()) * 2.0
    print(f"  foreground kept {kept:.3f} (plain {plain:.3f})")


def test_fill_gaps():
    h, w = 200, 260
    img = np.full((h, w, 3), 0.02, np.float32)
    line = np.zeros((h, w), np.uint8)

    # A 45-degree dotted trail: 12 px drawn, 5 px dark gap.
    seg, gap = 12, 5
    x0, y0 = 25, 20
    length = 150
    gap_centers = []
    s = 0
    while s < length:
        e = min(s + seg, length)
        cv2.line(line, (x0 + s, y0 + s), (x0 + e, y0 + e), 255, 3)
        if e + gap < length:
            g = s + seg + gap // 2
            gap_centers.append((x0 + g, y0 + g))
        s += seg + gap
    img[line > 0] = 0.80

    alpha = np.ones((h, w), np.float32)
    filled, trail_mask = fill_gaps(img, alpha, gap_length=9,
                                   sensitivity=50.0, amount=100.0)
    assert filled.shape == img.shape and filled.dtype == np.float32
    assert trail_mask.dtype == np.uint8
    assert trail_mask.max() == 255 and trail_mask.min() == 0

    before = luma(img)
    after = luma(filled)
    holes_before = sum(1 for (x, y) in gap_centers if before[y, x] < 0.2)
    holes_after = sum(1 for (x, y) in gap_centers if after[y, x] < 0.2)
    assert holes_before >= 5, holes_before
    assert holes_after <= max(1, int(0.25 * holes_before)), (holes_before, holes_after)

    mask_before = before > 0.2
    mask_after = after > 0.2
    rows = np.nonzero(mask_before.any(axis=1))[0]
    widths_before = [int(np.count_nonzero(mask_before[y])) for y in rows]
    widths_after = [int(np.count_nonzero(mask_after[y])) for y in rows]
    width_b = float(np.median(widths_before))
    width_a = float(np.median(widths_after))
    assert width_a <= width_b + 3.0, (width_b, width_a)
    print(f"  gaps {holes_before} -> {holes_after}, "
          f"width {width_b:.1f} -> {width_a:.1f}")


def _make_streak_set(moving: bool, n: int = 10, h: int = 200, w: int = 260):
    rng = np.random.default_rng(5)
    base = np.full((h, w, 3), 0.04, np.float32)
    cv2.line(base, (20, 70), (240, 70), (0.75, 0.75, 0.75), 2)
    stamp(base, 60.0, 120.0, 0.60, sigma=1.5)

    frames = []
    union = np.zeros((h, w), np.uint8)
    for i in range(n):
        f = np.clip(base + rng.normal(0.0, 0.003, (h, w, 3)), 0.0, 1.0)
        f = f.astype(np.float32)
        line = np.zeros((h, w), np.uint8)
        draw = True
        if moving:
            off = 4 * i
            cv2.line(line, (15, 20 + off), (245, 150 + off), 255, 2)
        elif i == 4:
            cv2.line(line, (15, 25), (245, 175), 255, 2)
        else:
            draw = False
        if draw:
            f[line > 0] = 0.95
            union = np.maximum(union, line)
        frames.append(f)
    stroke = cv2.dilate(union, np.ones((5, 5), np.uint8))
    return frames, stroke


def test_remove_streaks():
    h = 200

    # --- single-frame airplane -------------------------------------------
    frames, stroke = _make_streak_set(moving=False)
    arrays = [to_u16(f) for f in frames]
    changed = remove_streaks(arrays, stroke)
    assert changed == 1, changed
    out = to_float(arrays[4])
    line_px = float(out[100, 130].mean())
    trail_px = float(out[70, 100].mean())
    star_px = float(out[120, 60].mean())
    assert line_px < 0.20, line_px
    assert trail_px > 0.60, trail_px
    assert star_px > 0.45, star_px

    # --- airplane that moves every frame ---------------------------------
    frames, stroke = _make_streak_set(moving=True)
    arrays = [to_u16(f) for f in frames]
    changed = remove_streaks(arrays, stroke)
    assert changed >= len(frames) - 1, changed
    for i in range(len(frames)):
        off = 4 * i
        out = to_float(arrays[i])
        samples = []
        for t in (0.15, 0.35, 0.85):
            x = int(round(15 + t * 230))
            y = int(round(20 + off + t * 130))
            if 0 <= y < h:
                samples.append(float(out[y, x].mean()))
        assert np.median(samples) < 0.20, (i, samples)
        assert float(out[70, 130].mean()) > 0.55, (i, out[70, 130].mean())
    print(f"  streak frames changed {changed}, single-frame line -> {line_px:.3f}")


def make_segmentation_frames(n: int = 8, h: int = 240, w: int = 320):
    rng = np.random.default_rng(11)
    fg = np.zeros((h, w, 3), np.float32)
    fg[144:] = 0.18
    fg[150:170, 30:90] = 0.30
    fg[180:230, 180:260] = 0.28

    frames = []
    for i in range(n):
        f = np.full((h, w, 3), 0.02, np.float32)
        f[:144] += rng.normal(0.0, 0.004, (144, w, 3)).astype(np.float32)
        for k in range(80):
            x = (k * 53 + i * 5) % w
            y = 10 + (k * 37) % 120
            stamp(f, float(x), float(y), 0.85, sigma=1.1)
        f[144:] = fg[144:]
        frames.append(to_u16(f))
    return frames


def test_segmentation():
    frames = make_segmentation_frames()
    h, w = frames[0].shape[:2]
    alpha = auto_sky_alpha(frames, SkyMask())
    assert alpha.shape == (h, w) and alpha.dtype == np.float32
    assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0
    top = float(alpha[:60].mean())
    bottom = float(alpha[190:].mean())
    assert top > 0.8, top
    assert bottom < 0.2, bottom

    manual = SkyMask(kind="boundary", line=0.5, gradient=0.0)
    manual_alpha = auto_sky_alpha(frames, manual)
    ref = manual.alpha(h, w)
    assert np.allclose(manual_alpha, ref, atol=1e-6)

    overlay = segmentation_overlay(alpha)
    assert overlay.shape == (h, w, 4) and overlay.dtype == np.uint8
    assert int(overlay[..., 3].min()) == 255
    sky_rgb = overlay[30, 30, :3].astype(int)
    fg_rgb = overlay[220, 150, :3].astype(int)
    assert sky_rgb[2] > sky_rgb[0], sky_rgb
    assert fg_rgb[0] > fg_rgb[2], fg_rgb
    print(f"  sky alpha top {top:.3f} bottom {bottom:.3f}")


def test_estimate_gap():
    frames = make_moving_frames()
    h, w = frames[0].shape[:2]
    gap = estimate_gap_length(frames, np.ones((h, w), np.float32))
    assert 3 <= gap <= 101, gap
    print(f"  estimated gap length {gap}px")


def main():
    print("Building synthetic frames…")
    frames = make_blend_frames()
    print("1. Blend modes")
    test_blend_modes(frames)
    print("2. Comet fade")
    test_comet(frames)
    print("3. Keep foreground")
    test_keep_foreground()
    print("4. Gap filling")
    test_fill_gaps()
    print("5. Streak removal")
    test_remove_streaks()
    print("6. Segmentation")
    test_segmentation()
    print("7. Gap length estimate")
    test_estimate_gap()
    print("\nALL TRAILS TESTS PASSED")


if __name__ == "__main__":
    main()
