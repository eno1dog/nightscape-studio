"""Streaming select stack: trail rejection, validity and stats.

Run with:  .venv/bin/python tests/test_stack_stream.py
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from milkyway_stacker.align import Alignment
from milkyway_stacker.config import StackSettings
from milkyway_stacker.stack import stack_images

H, W = 120, 160
N = 12
TRAIL = (118.0, 60.0)          # (x, y) in reference coordinates
TRAIL_FRAME = 6


def to_u16(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 65535.0 + 0.5, 0, 65535).astype(np.uint16)


def stamp(img: np.ndarray, cx: float, cy: float, value: float,
          sigma: float = 1.3) -> None:
    r = int(math.ceil(3.0 * sigma))
    x0, x1 = max(0, int(cx) - r), min(W, int(cx) + r + 1)
    y0, y1 = max(0, int(cy) - r), min(H, int(cy) + r + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
    img[y0:y1, x0:x1] += (value * g)[..., None] * np.array(
        [1.0, 0.92, 0.85], np.float32)


def make_base() -> np.ndarray:
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    band = np.exp(-((yy - 0.62 * H) ** 2) / (2.0 * (0.18 * H) ** 2))
    lum = 0.018 + 0.02 * band
    img = np.repeat(lum[..., None], 3, axis=2).astype(np.float32)
    for _ in range(45):
        x = rng.uniform(10, W - 10)
        y = rng.uniform(10, H - 10)
        if math.hypot(x - TRAIL[0], y - TRAIL[1]) < 12.0:
            continue
        stamp(img, x, y, rng.uniform(0.04, 0.45) ** 1.6,
              sigma=rng.uniform(0.8, 1.5))
    return img


def make_frames() -> tuple[list[np.ndarray], list[Alignment]]:
    base = make_base()
    rng = np.random.default_rng(23)
    frames: list[np.ndarray] = []
    transforms: list[Alignment] = []
    for i in range(N):
        scene = base.copy()
        if i == TRAIL_FRAME:
            stamp(scene, TRAIL[0], TRAIL[1], 0.95, sigma=1.4)
        d = (i % 3) - 1                       # small translation: -1, 0, +1
        M = np.array([[1.0, 0.0, d], [0.0, 1.0, d]], np.float32)
        src = cv2.warpAffine(scene, M, (W, H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        src = src + rng.normal(0, 0.006, src.shape).astype(np.float32)
        src[20, 24] = 0.95                    # fixed sensor hot pixel
        frames.append(to_u16(np.clip(src, 0.0, 1.0)))
        Hm = np.array([[1.0, 0.0, d], [0.0, 1.0, d], [0.0, 0.0, 1.0]],
                      np.float64)
        transforms.append(Alignment(H=Hm, kind="similarity"))
    return frames, transforms


def test_select():
    frames, transforms = make_frames()
    alpha = np.ones((H, W), np.float32)
    settings = StackSettings(method="select", auto_brightness=False, hdr=False)
    out, valid, stats = stack_images(
        frames, transforms, settings, alpha, log=None)

    assert out.shape == (H, W, 3), out.shape
    assert out.dtype == np.float32, out.dtype
    assert np.isfinite(out).all(), "non-finite output"
    assert out.min() >= 0.0 and out.max() <= 1.0, (out.min(), out.max())
    assert valid.mean() > 0.95, float(valid.mean())

    assert stats["method"] == "select", stats
    assert stats.get("streaming") is True, stats
    assert stats["frames"] == N
    assert stats["groups"] in (5, 7)
    assert 0.0 <= stats["rejected_fraction"] <= 1.0
    assert stats["rejected_fraction"] > 0.0, "nothing was rejected"
    assert abs(stats["valid_fraction"] - float(valid.mean())) < 1e-6

    # The trail must be gone: centre within a few local sigma of its neighbours.
    tx, ty = int(TRAIL[0]), int(TRAIL[1])
    patch = out[ty - 4:ty + 5, tx - 4:tx + 5].reshape(-1, 3)
    keep = np.ones(len(patch), bool)
    keep[4 * 9 + 4] = False                  # drop the centre pixel itself
    neigh = patch[keep]
    med = np.median(neigh, axis=0)
    local_sigma = 1.4826 * np.median(np.abs(neigh - med), axis=0) + 1e-4
    err = np.abs(out[ty, tx] - med)
    print("trail centre", np.round(out[ty, tx], 4),
          "neighbours", np.round(med, 4),
          "err/sigma", np.round(err / local_sigma, 2))
    assert err.max() < max(3.0 * float(local_sigma.max()), 0.02), (
        out[ty, tx], med, local_sigma)
    assert float(out[ty, tx].max()) < 0.15, "trail is still visible"


def test_median_network():
    """The sorting network must be a true median for every group count."""
    from milkyway_stacker.stack import _median_network, _median_planes

    for m in range(1, 13):
        net = _median_network(m)
        for bits in itertools.product((0, 1), repeat=m):
            a = list(bits)
            for i, j in net:
                if a[i] > a[j]:
                    a[i], a[j] = a[j], a[i]
            assert a == sorted(bits), (m, bits, a)

    rng = np.random.default_rng(5)
    for m in (1, 2, 3, 4, 5, 6, 7, 9, 11, 12):
        planes = [rng.random((7, 9), dtype=np.float32) for _ in range(m)]
        got = _median_planes([p.copy() for p in planes])
        want = np.median(np.stack(planes), axis=0).astype(np.float32)
        assert np.allclose(got, want, atol=1e-6), (m, float(np.abs(got - want).max()))


def test_sigma_missing_groups():
    """Empty groups must contribute a zero deviation.

    A group that never covered a pixel has no deviation to report, so sigma
    there falls to the global sky floor instead of blowing up.  When the
    deviation array was median-partitioned in place, the empty mask no longer
    matched the reordered group axis and sigma at the frame border came out
    inflated, which let those pixels keep frames the estimate did not support.
    """
    from milkyway_stacker.stack import _group_median

    n = 7
    rng = np.random.default_rng(9)
    base = rng.random((40, 60, 3), dtype=np.float32) * 0.05
    frames, transforms = [], []
    for i in range(n):
        scene = base + rng.normal(0, 0.004, base.shape).astype(np.float32)
        t = -2.0 * i          # every frame but the first misses the origin
        Hm = np.array([[1.0, 0.0, t], [0.0, 1.0, t], [0.0, 0.0, 1.0]])
        frames.append(to_u16(np.clip(scene, 0.0, 1.0)))
        transforms.append(Alignment(H=Hm, kind="similarity"))

    alpha = np.ones((40, 60), np.float32)
    centre, sigma = _group_median(
        frames, transforms, n, compute_sigma=True, sky_alpha=alpha,
        progress=None, cancel=None, p0=0, p1=1, label="x")
    assert sigma is not None
    glob = float(np.median(sigma[::4, ::4]))
    corner = sigma[0, 0]
    print("single-group corner sigma", np.round(corner, 6), "global", round(glob, 6))
    assert float(corner.max()) <= glob * 1.001 + 1e-6, (corner, glob)


def test_warp_mask_and_border():
    """A shifted frame must report its half-covered border as invalid.

    The mask is built by warping a plate of 255s with the same interpolant as
    the image.  A nearest-neighbour mask would accept a pixel whose value is
    half black border, and the rejection dilation would then spread that
    border inward before the validity mask was applied.
    """
    from milkyway_stacker.stack import _warp_frame_u16

    h, w = 40, 50
    flat = to_u16(np.full((h, w, 3), 0.2, np.float32))
    Hm = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    warped, mask = _warp_frame_u16(flat, Alignment(H=Hm, kind="similarity"))
    assert mask is not None
    # Exactly three source columns fall outside an integer 3 px shift.
    assert int((mask == 0).sum()) == 3 * h, int((mask == 0).sum())
    # The optimisation in `_group_median` relies on this invariant.
    assert not warped[mask == 0].any(), "warp wrote data outside its mask"
    assert warped[mask == 255].min() > 0, "valid pixels were zeroed"

    # An identity frame needs no mask at all.
    _, none_mask = _warp_frame_u16(flat, Alignment())
    assert none_mask is None
    print("warp border mask: ok")


def test_memmap_warp_is_bit_exact():
    """Warping a RAM copy of a memory-mapped frame must not change a pixel."""
    from milkyway_stacker.stack import _warp_frame_u16

    rng = np.random.default_rng(3)
    h, w = 48, 64
    frame = (rng.random((h, w, 3)) * 65535).astype(np.uint16)
    Hm = np.array([[1.0, 0.0, 1.5], [0.0, 1.0, -0.8], [0.0, 0.0, 1.0]])
    al = Alignment(H=Hm, kind="similarity")

    ram, ram_mask = _warp_frame_u16(frame, al)
    with tempfile.TemporaryDirectory() as tmp:
        mm = np.memmap(os.path.join(tmp, "f.dat"), dtype=np.uint16,
                       mode="w+", shape=frame.shape)
        mm[:] = frame
        mm.flush()
        mapped, mapped_mask = _warp_frame_u16(mm, al)
        del mm
    assert np.array_equal(ram, mapped), "memmap path changed pixels"
    assert np.array_equal(ram_mask, mapped_mask)
    print("memmap warp bit-exact: ok")


def test_uint8_frames():
    """8-bit input must be expanded, not saturated to white."""
    frames, transforms = make_frames()
    alpha = np.ones((H, W), np.float32)
    settings = StackSettings(method="select", auto_brightness=False, hdr=False)

    frames8 = [
        np.clip(f.astype(np.float32) * (255.0 / 65535.0) + 0.5, 0, 255)
        .astype(np.uint8)
        for f in frames
    ]
    out8, _, _ = stack_images(frames8, transforms, settings, alpha)
    out16, _, _ = stack_images(frames, transforms, settings, alpha)
    assert out8.max() < 0.5, float(out8.max())      # would be ~1.0 if saturating
    assert abs(float(out8.mean()) - float(out16.mean())) < 1e-3, (
        float(out8.mean()), float(out16.mean()))
    print("uint8 frames: ok")


def test_freeze_valid_tracks_sky_coverage():
    """The freeze mask must report rotated-in sky corners as invalid."""
    frames, _ = make_frames()
    transforms = [
        Alignment(H=np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 0.0],
                              [0.0, 0.0, 1.0]], np.float64), kind="similarity")
        for _ in range(N)
    ]
    alpha = np.ones((H, W), np.float32)
    settings = StackSettings(method="freeze", auto_brightness=False, hdr=False)
    out, valid, stats = stack_images(frames, transforms, settings, alpha)
    assert out.shape == (H, W, 3) and np.isfinite(out).all()
    assert valid.mean() < 0.999, float(valid.mean())
    assert abs(stats["valid_fraction"] - float(valid.mean())) < 1e-6
    assert not valid[:, -1].any(), "still reporting the shifted border as valid"
    assert valid[:, 0].all(), "valid interior was masked out"
    print("freeze valid mask: ok")


def test_freeze_smoke():
    frames, transforms = make_frames()
    yy = np.arange(H, dtype=np.float32)[:, None]
    alpha = np.clip((0.55 * H - yy) / (0.12 * H), 0.0, 1.0)
    alpha = np.broadcast_to(alpha, (H, W)).astype(np.float32)
    settings = StackSettings(method="freeze", auto_brightness=False, hdr=False)
    out, valid, stats = stack_images(frames, transforms, settings, alpha)
    assert out.shape == (H, W, 3) and np.isfinite(out).all()
    assert stats["method"] == "freeze"
    assert stats.get("streaming") is True


def test_live_preview():
    frames, transforms = make_frames()
    alpha = np.ones((H, W), np.float32)
    settings = StackSettings(method="select", auto_brightness=False, hdr=False)
    shots: list[np.ndarray] = []
    out, valid, stats = stack_images(
        frames, transforms, settings, alpha, on_preview=shots.append)

    assert 1 <= len(shots) <= 16, len(shots)
    for shot in shots:
        assert shot.dtype == np.float32, shot.dtype
        assert shot.ndim == 3 and shot.shape[2] == 3, shot.shape
        assert max(shot.shape[:2]) <= 640, shot.shape
        assert np.isfinite(shot).all()
    # A running mean of the same frames the stack integrates should look like a
    # dimmed copy of the result, not a black or saturated frame.
    assert float(shots[-1].max()) > 0.0
    print("live preview: ok")


def main():
    test_select()
    test_median_network()
    test_sigma_missing_groups()
    test_warp_mask_and_border()
    test_memmap_warp_is_bit_exact()
    test_uint8_frames()
    test_freeze_valid_tracks_sky_coverage()
    test_freeze_smoke()
    test_live_preview()
    print("\nALL STREAMING STACK TESTS PASSED")


if __name__ == "__main__":
    main()
