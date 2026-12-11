"""Directional gap filling and per-frame streak removal checks.

Run with:  .venv/bin/python tests/test_trails_gap.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from milkyway_stacker.imageops import luma
from milkyway_stacker.trails import (
    detect_streaks,
    fill_gaps,
    remove_streaks,
    remove_streaks_auto,
    remove_streaks_frames,
    replace_streaks,
)


def _gap_stack(h: int = 120, w: int = 200, n: int = 5) -> tuple[np.ndarray, list]:
    """Five frames with a 45-degree trail and a deliberate 6-px gap."""
    base = np.full((h, w, 3), 0.02, np.float32)
    trail = np.zeros((h, w), np.uint8)
    # The two halves of the trail; the break between them is 6 px along y=x.
    cv2.line(trail, (15, 5), (68, 58), 255, 3)
    cv2.line(trail, (74, 64), (125, 115), 255, 3)
    base[trail > 0] = 0.85
    frames = [base.copy() for _ in range(n)]
    stack = np.max(np.stack(frames, axis=0), axis=0)
    return stack.astype(np.float32), frames


def test_gap_fill_directional():
    h, w = 120, 200
    stack, _frames = _gap_stack(h, w)
    before = luma(stack)

    # Unique background pixels on the ideal trail line inside the break.
    gap_core = []
    for t in np.linspace(0.0, 1.0, 200):
        x = int(round(68 + 6 * t))
        y = int(round(58 + 6 * t))
        if before[y, x] < 0.2:
            gap_core.append((y, x))
    gap_core = list(dict.fromkeys(gap_core))
    assert len(gap_core) >= 3, gap_core
    gap_before = float(before[[y for y, _ in gap_core], [x for _, x in gap_core]].mean())

    alpha = np.ones((h, w), np.float32)
    filled, trail_mask = fill_gaps(stack, alpha)
    after = luma(filled)

    # (a) The gap is bridged along the diagonal.
    gap_after = float(after[[y for y, _ in gap_core], [x for _, x in gap_core]].mean())
    assert gap_before < 0.10, gap_before
    assert gap_after > 0.30, gap_after
    assert gap_after > gap_before + 0.25, (gap_before, gap_after)

    # (b) A perpendicular cut through a solid part of the trail does not widen.
    for y in (40, 100):
        width_before = int(np.count_nonzero(before[y] > 0.2))
        width_after = int(np.count_nonzero(after[y] > 0.2))
        assert width_before > 0, y
        assert width_after <= width_before + 1, (y, width_before, width_after)
    for x in (40, 100):
        width_before = int(np.count_nonzero(before[:, x] > 0.2))
        width_after = int(np.count_nonzero(after[:, x] > 0.2))
        assert width_before > 0, x
        assert width_after <= width_before + 1, (x, width_before, width_after)

    # (c) Gap filling never lowers a value, and (d) produces no NaNs.
    assert float(np.min(filled - stack)) >= -1e-6
    assert np.isfinite(filled).all()
    assert trail_mask.dtype == np.uint8
    assert int(trail_mask.max()) == 255 and int(trail_mask.min()) == 0
    print(f"  gap mean {gap_before:.3f} -> {gap_after:.3f}, width unchanged")


def test_gap_fill_dense_field():
    """A dense field of long trails must still be segmented and filled.

    Real long-exposure stacks put far more than a third of the sky above the
    median, which used to trip a fallback whose threshold landed on the
    saturated value: the trail mask came out empty and gap filling silently
    did nothing.
    """
    h, w = 160, 240
    stack = np.full((h, w, 3), 0.03, np.float32)
    cuts = []
    for k in range(11):
        y0 = 6 + k * 14
        cv2.line(stack, (8, y0), (w - 8, y0 - 62), (0.9, 0.9, 0.9), 7)
        cy = int(round(y0 - 62 * (120 - 8) / (w - 16)))
        cv2.line(stack, (120, cy - 10), (120, cy + 10), (0.03, 0.03, 0.03), 7)
        cuts.append(cy)
    trail_fraction = float((luma(stack) > 0.3).mean())
    assert trail_fraction > 0.35, trail_fraction

    alpha = np.ones((h, w), np.float32)
    filled, trail_mask = fill_gaps(stack, alpha, gap_length=12)
    assert int(np.count_nonzero(trail_mask)) > 0, "dense field lost its mask"

    before = float(luma(stack)[cuts, 120].mean())
    after = float(luma(filled)[cuts, 120].mean())
    assert before < 0.15, before
    assert after > before + 0.2, (before, after)
    assert float(np.min(filled - stack)) >= -1e-6
    print(f"  dense field {trail_fraction:.2f} of sky, dash {before:.3f} -> {after:.3f}")


def _streak_set(h: int = 120, w: int = 200, n: int = 12):
    rng = np.random.default_rng(7)
    star = np.full((h, w, 3), 0.03, np.float32)
    for sx, sy in ((30, 25), (80, 30), (150, 70), (60, 90), (170, 20)):
        cv2.circle(star, (sx, sy), 1, (0.8, 0.8, 0.8), -1)

    line = np.zeros((h, w), np.uint8)
    cv2.line(line, (15, 20), (185, 105), 255, 2)

    frames = []
    for i in range(n):
        frame = star + rng.normal(0.0, 0.002, (h, w, 3)).astype(np.float32)
        if i == 5:
            frame[line > 0] = 0.95
        frames.append(np.clip(frame, 0.0, 1.0).astype(np.float32))
    roi = cv2.dilate(line, np.ones((9, 9), np.uint8)) > 0
    return frames, line, roi


def test_remove_streaks_per_frame():
    frames, line, roi = _streak_set()
    masks = remove_streaks_frames(
        frames, roi=roi, k=6.0, min_length=50, max_width=4)
    assert len(masks) == len(frames)

    # The per-frame mask covers the satellite line and only that frame.
    coverage = float(masks[5][line > 0].mean())
    assert coverage > 0.90, coverage
    changed_frames = sum(1 for mask in masks if mask.any())
    assert changed_frames == 1, changed_frames

    # The final lighten stack no longer contains the line.
    stack = np.max(np.stack(frames, axis=0), axis=0)
    out = luma(stack)
    assert float(out[line > 0].mean()) < 0.15, float(out[line > 0].mean())
    assert float(out[line > 0].max()) < 0.25, float(out[line > 0].max())
    # Static stars survive the median replacement.
    assert float(out[25, 30]) > 0.50, float(out[25, 30])
    assert float(out[90, 60]) > 0.50, float(out[90, 60])

    # The public entry point wires the per-frame path when an ROI is given.
    fresh, _line, _roi = _streak_set()
    assert remove_streaks(fresh, roi=roi) == 1
    print(f"  streak coverage {coverage:.2f}, changed frames {changed_frames}")


def test_auto_streak_detection():
    """A line found on a reduced copy must be removable at full resolution."""
    frames, line, roi = _streak_set()
    h, w = line.shape
    # Force the reduction path with a detection cap below the frame size.
    masks = detect_streaks(frames, roi=roi, max_dim=max(h, w) // 2)
    assert len(masks) == len(frames)
    coverage = float(masks[5][line > 0].mean())
    assert coverage > 0.85, coverage
    assert sum(1 for mask in masks if mask.any()) == 1
    assert masks[5].shape == (h, w)

    # Detection alone must not touch a pixel.
    untouched = [frame.copy() for frame in frames]
    detect_streaks(untouched, roi=roi, max_dim=max(h, w) // 2)
    assert all(np.array_equal(a, b) for a, b in zip(untouched, frames))

    changed = replace_streaks(frames, masks)
    assert changed == 1, changed
    out = luma(np.max(np.stack(frames, axis=0), axis=0))
    assert float(out[line > 0].mean()) < 0.15, float(out[line > 0].mean())
    assert float(out[line > 0].max()) < 0.25, float(out[line > 0].max())
    # Pixels outside the mask are untouched, including the static stars.
    outside = ~masks[5]
    assert np.array_equal(frames[5][outside], _streak_set()[0][5][outside])

    # The one-call entry point reports the frame and returns the same kind of
    # mask for a caller that wants to show what it found.
    fresh, _line, _roi = _streak_set()
    count, found = remove_streaks_auto(
        fresh, roi=_roi, max_dim=max(h, w) // 2)
    assert count == 1, count
    assert sum(1 for mask in found if mask.any()) == 1
    print(f"  auto streak coverage {coverage:.2f}")


def main():
    print("1. Directional gap filling")
    test_gap_fill_directional()
    print("2. Dense trail field")
    test_gap_fill_dense_field()
    print("3. Per-frame streak removal")
    test_remove_streaks_per_frame()
    print("4. Automatic streak detection")
    test_auto_streak_detection()
    print("\nALL TRAILS GAP TESTS PASSED")


if __name__ == "__main__":
    main()
