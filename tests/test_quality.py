"""Frame quality screening tests."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.quality import screen_detections, summarize


def _stars(n: int, flux: float) -> np.ndarray:
    out = np.zeros((n, 3), np.float32)
    out[:, 0] = np.linspace(10, 200, n)
    out[:, 1] = np.linspace(10, 150, n)
    out[:, 2] = flux
    return out


def test_screen_basic():
    detections = [_stars(120, 100.0) for _ in range(8)]
    detections[3] = _stars(120, 50.0)      # thin cloud: dim stars
    detections[5] = _stars(12, 100.0)      # mostly clouded out
    usable, scores = screen_detections(detections, base=0)
    assert len(scores) == 8
    assert 3 not in usable, scores[3]
    assert 5 not in usable, scores[5]
    assert usable == [0, 1, 2, 4, 6, 7], usable
    assert scores[3].status == "skip"
    assert "flux" in scores[3].reason
    info = summarize(scores)
    assert info["skipped"] == 2


def test_marginal_frame_warns_but_is_kept():
    detections = [_stars(100, 100.0) for _ in range(6)]
    detections[2] = _stars(100, 75.0)
    usable, scores = screen_detections(detections, base=0)
    assert 2 in usable
    assert scores[2].status == "warn"
    assert scores[2].reason


def test_empty_and_single():
    usable, scores = screen_detections([], 0)
    assert usable == [] and scores == []
    usable, scores = screen_detections([_stars(40, 10.0)], 0)
    assert usable == [0]
    assert scores[0].status == "ok"


if __name__ == "__main__":
    test_screen_basic()
    test_marginal_frame_warns_but_is_kept()
    test_empty_and_single()
    print("quality tests passed")
