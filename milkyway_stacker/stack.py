"""Image stacking: accumulation, sigma clipping, freeze ground, star trails."""

from __future__ import annotations

import math
import time
import warnings
from typing import Callable

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .align import Alignment, warp_tile
from .imageops import gaussian_blur, to_float, to_u16

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]
PreviewFn = Callable[[np.ndarray], None]


class _LivePreview:
    """A tiny running mean of the aligned frames, for the canvas.

    The full-resolution stack owns several gigabytes, so this helper never
    keeps or copies a full frame: it decimates before resizing, accumulates in
    float32 at roughly 640 px, and reports at most ~16 times per stack.
    """

    def __init__(self, callback: PreviewFn | None, n: int,
                 max_dim: int = 640, every: int | None = None,
                 max_updates: int = 16):
        self._callback = callback
        self._every = int(every or max(1, math.ceil(max(1, n) / 16)))
        self._max_dim = int(max_dim)
        self._max_updates = int(max_updates)
        self._sum: np.ndarray | None = None
        self._count = 0
        self._seen = 0
        self._emitted = 0
        self._last_emit = 0.0

    def feed(self, warped: np.ndarray):
        if self._callback is None or warped is None:
            return
        self._seen += 1
        h, w = warped.shape[:2]
        if h < 2 or w < 2:
            return
        # Sample first: a strided read over a memmap touches only the pages it
        # needs, and a 60 MP frame becomes a ~2 MB array instead of a 100 ms
        # full-frame resize.
        step = max(1, min(h, w) // 450)
        sub = np.ascontiguousarray(warped[::step, ::step])
        scale = min(1.0, self._max_dim / float(max(sub.shape[:2])))
        pw = max(1, int(round(sub.shape[1] * scale)))
        ph = max(1, int(round(sub.shape[0] * scale)))
        try:
            if cv2 is not None and (pw, ph) != (sub.shape[1], sub.shape[0]):
                small = cv2.resize(sub, (pw, ph), interpolation=cv2.INTER_AREA)
            else:
                small = sub
            frame = to_float(small)
        except Exception:
            return
        if self._sum is None or self._sum.shape != frame.shape:
            self._sum = np.zeros_like(frame)
            self._count = 0
        self._sum += frame
        self._count += 1

        now = time.monotonic()
        due = (self._seen == 1
               or self._seen % self._every == 0
               or now - self._last_emit >= 0.5)
        if not due or self._emitted >= self._max_updates:
            return
        self._emitted += 1
        self._last_emit = now
        try:
            self._callback(
                (self._sum / float(self._count)).astype(np.float32))
        except Exception:
            # A preview must never take the stack down with it.
            pass


# Transform kinds that can be applied to a whole frame with cv2.warpPerspective.
_WHOLE_FRAME_KINDS = frozenset(
    {"identity", "similarity", "homography", "rotation"}
)

# The median absolute deviation *about the sample median* is biased low for a
# small number of group means.  These are the exact bias corrections for the
# code's convention (median of G planes), measured by Monte Carlo at 1 Mpixel
# per group count: MAD * 1.4826 * sqrt(n / G) * correction estimates the
# single-frame sigma without bias.  The old single factor 1.45 was a guess and
# made a nominal 3-sigma window behave as 3.6 sigma at G = 7.
_MAD_BIAS = {
    2: 1.4131, 3: 1.8690, 4: 1.4881, 5: 1.3405, 6: 1.2643,
    7: 1.2078, 8: 1.1784, 9: 1.1506, 10: 1.1338, 11: 1.1184,
    12: 1.1070, 13: 1.0952, 14: 1.0895, 15: 1.0821, 16: 1.0773,
    17: 1.0710, 18: 1.0671, 19: 1.0631, 20: 1.0600,
}


def _mad_correction(groups: int) -> float:
    return float(_MAD_BIAS.get(int(groups), 1.0))


def _check_cancel(cancel: CancelFn | None):
    if cancel is not None and cancel():
        raise InterruptedError("Stacking cancelled.")


def _tile_height(n: int, width: int, budget_bytes: float, multiplier: int = 1) -> int:
    per_row = max(1, n) * width * 3 * 4 * multiplier
    th = int(budget_bytes / per_row)
    return int(np.clip(th, 8, 512))


def _clipped_mean(stack: np.ndarray, sigma: float, iterations: int = 3) -> np.ndarray:
    """Sigma-clipped mean along axis 0, ignoring NaNs.

    Kept for the tile fallback and external callers; the streaming select path
    uses group medians instead.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(stack, axis=0)
        for _ in range(max(1, iterations) - 1):
            dev = stack - mean[None, ...]
            std = np.nanstd(dev, axis=0)
            keep = np.abs(dev) <= sigma * (std + 1e-7)
            clipped = np.where(keep, stack, np.nan)
            new_mean = np.nanmean(clipped, axis=0)
            mean = np.where(np.isfinite(new_mean), new_mean, mean)
    return np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)


def _valid_count(stack: np.ndarray) -> np.ndarray:
    return np.sum(np.isfinite(stack[..., 0]), axis=0)


# ---------------------------------------------------------------------------
# Whole-frame warping
# ---------------------------------------------------------------------------
def _warp_frame(src: np.ndarray, al: Alignment) -> tuple[np.ndarray, np.ndarray]:
    """Warp one full frame into the reference frame.

    Returns ``(float32 RGB in 0..1, valid_mask)``. Similarity/affine/homography
    transforms are applied in one ``cv2.warpPerspective`` call; transforms with
    radial distortion (or unknown kinds) fall back to the tile assembler.
    """
    h, w = src.shape[:2]
    if al.is_identity():
        return to_float(src), np.ones((h, w), bool)

    if (
        cv2 is not None
        and al.k1 == 0.0
        and getattr(al, "inner", None) is None
        and al.kind in _WHOLE_FRAME_KINDS
        and al.H is not None
    ):
        H = np.asarray(al.H, np.float64)
        # ``H`` maps reference pixels -> source pixels. WARP_INVERSE_MAP makes
        # dst(ref) = src(H * ref), which is exactly warp_tile's remap order.
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        warped = cv2.warpPerspective(
            src, H, (w, h), flags=flags,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        img = to_float(warped)
        del warped
        ones = np.ones((h, w), np.uint8)
        mask = cv2.warpPerspective(
            ones, H, (w, h),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        del ones
        valid = mask > 0
        del mask
        return img, valid

    # Fallback: assemble the frame tile by tile (handles k1 and odd kinds).
    th = _tile_height(1, w, 320e6, 1)
    img = np.empty((h, w, 3), np.float32)
    valid = np.zeros((h, w), bool)
    for y0 in range(0, h, th):
        hh = min(th, h - y0)
        tile, ok = warp_tile(src, al, 0, y0, w, hh)
        img[y0:y0 + hh] = tile
        valid[y0:y0 + hh] = ok
        del tile, ok
    return img, valid


_RAM_FRAME: np.ndarray | None = None


def _ram_frame(src: np.ndarray) -> np.ndarray:
    """Copy a memory-mapped frame into a reusable RAM buffer.

    ``cv2.warpPerspective`` samples the source through an inverse homography,
    so it walks a rotated, non-sequential pattern through the frame.  Handed a
    read-only memory map that pattern defeats the kernel's readahead and costs
    ~3x the bandwidth of a plain sequential read.  One contiguous copy first,
    then warping the copy, is much faster (measured 0.81 -> 2.82 GB/s on a
    20 MP plate) and gives bit-identical results.
    """
    global _RAM_FRAME
    if not isinstance(src, np.memmap):
        return src
    buf = _RAM_FRAME
    if buf is None or buf.shape != src.shape or buf.dtype != src.dtype:
        buf = np.empty(src.shape, src.dtype)
        _RAM_FRAME = buf
    buf[:] = src
    return buf


def _release_ram_frame() -> None:
    global _RAM_FRAME
    _RAM_FRAME = None


def _warp_frame_u16(
    src: np.ndarray, al: Alignment
) -> tuple[np.ndarray, np.ndarray | None]:
    """Warp one frame into the reference frame, staying in 16-bit.

    Returns ``(uint16 RGB, valid_mask)``.  ``valid_mask`` is ``None`` when the
    transform covers the whole frame (the common case), which lets callers use
    the unmasked fast paths.  Warping 16-bit data instead of float32 halves
    both the memory traffic and the peak footprint of a 60 MP frame.
    """
    h, w = src.shape[:2]
    if src.dtype != np.uint16:
        src = to_u16(src)

    if al.is_identity():
        return src, None

    if (
        cv2 is not None
        and al.k1 == 0.0
        and getattr(al, "inner", None) is None
        and al.kind in _WHOLE_FRAME_KINDS
        and al.H is not None
    ):
        H = np.asarray(al.H, np.float64)
        src = _ram_frame(src)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        warped = cv2.warpPerspective(
            src, H, (w, h), flags=flags,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        # The validity mask has to use the same interpolant as the image warp:
        # a nearest-neighbour mask would call a half-black edge pixel valid,
        # because bilinear sampling mixed in the zero border there.  Fill with
        # 255 (not 1) so the mask composes with bitwise_and on 0/255 buffers.
        ones = np.full((h, w), 255, np.uint8)
        mask = cv2.warpPerspective(
            ones, H, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        del ones
        # Only fully covered pixels are trustworthy.
        cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY, mask)
        if mask.all():
            return warped, None
        return warped, mask

    img, ok = _warp_frame(src, al)
    return to_u16(img), (None if ok.all() else ok.astype(np.uint8) * 255)


# Pixels per horizontal band.  Small enough that a band of float32 RGB stays
# in cache while it is thresholded and accumulated, large enough that cvt2's
# parallel_for still spreads the work over every core.
_BAND_PIXELS = 2_000_000


def _band_bounds(h: int, w: int, pixels: int = _BAND_PIXELS) -> list[tuple[int, int]]:
    step = max(8, int(pixels / max(1, w)))
    return [(y0, min(h, y0 + step)) for y0 in range(0, h, step)]


def _apply_correction_band(
    band: np.ndarray,
    correction,
    alpha_band: np.ndarray | None,
    y0: int,
    y1: int,
    frame_h: int,
) -> None:
    """Apply one local background correction to a float band in place.

    ``correction`` is a coarse additive map in reference coordinates.  Only the
    rows that belong to this band are sampled, so a 60 MP image never allocates
    a full-frame correction plane.  ``alpha_band`` feathers the correction out
    of the foreground.
    """
    if correction is None:
        return
    hh, w = band.shape[:2]
    offset = np.asarray(correction.offset, np.float32)
    gh, gw = offset.shape
    if cv2 is not None:
        ys = ((np.arange(y0, y0 + hh, dtype=np.float32) + 0.5)
              * (gh / float(frame_h)) - 0.5)
        xs = ((np.arange(w, dtype=np.float32) + 0.5)
              * (gw / float(w)) - 0.5)
        map_x, map_y = np.meshgrid(xs, ys)
        offset = cv2.remap(offset, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    else:  # pragma: no cover - OpenCV is a normal dependency
        ys = np.clip(((np.arange(y0, y0 + hh) + 0.5) * (gh / frame_h) - 0.5)
                     .astype(np.int32), 0, gh - 1)
        xs = np.clip(((np.arange(w) + 0.5) * (gw / w) - 0.5)
                     .astype(np.int32), 0, gw - 1)
        offset = offset[ys][:, xs]
    if alpha_band is not None:
        offset = offset * alpha_band
    band += offset[..., None]
    np.clip(band, 0.0, 1.0, out=band)


def _median_network(m: int) -> list[tuple[int, int]]:
    """Batcher odd-even mergesort network for ``m`` values.

    The network is generated for the next power of two; comparators that touch
    a padding slot are dropped because a padding slot holds +inf and those
    comparators are therefore identity operations.  Verified exhaustively by
    sorting every 0/1 input for m = 1..16 in ``tests/test_stack_stream.py``.
    """
    if m < 2:
        return []
    size = 1
    while size < m:
        size *= 2
    net: list[tuple[int, int]] = []

    def merge(lo: int, n: int, r: int) -> None:
        step = r * 2
        if step < n:
            merge(lo, n, step)
            merge(lo + r, n, step)
            for i in range(lo + r, lo + n - r, step):
                net.append((i, i + r))
        else:
            net.append((lo, lo + r))

    def sort_range(lo: int, hi: int) -> None:
        if hi - lo >= 1:
            mid = lo + (hi - lo) // 2
            sort_range(lo, mid)
            sort_range(mid + 1, hi)
            merge(lo, hi - lo + 1, 1)

    sort_range(0, size - 1)
    return [(a, b) for a, b in net if b < m]


def _median_planes(planes: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of equal-shaped float32 planes.

    A sorting network of elementwise min/max passes is 20-40x faster than
    ``np.partition`` along the group axis, which is a strided algorithm and
    dominated the whole first pass on 60 MP frames.  ``planes`` is consumed:
    the caller must hand over buffers it does not need afterwards.
    """
    m = len(planes)
    if m == 1:
        return planes[0]
    scratch = np.empty_like(planes[0])
    for i, j in _median_network(m):
        old = planes[i]
        np.minimum(old, planes[j], out=scratch)
        np.maximum(old, planes[j], out=planes[j])
        planes[i] = scratch
        scratch = old
    if m % 2:
        return planes[m // 2]
    lo, hi = planes[m // 2 - 1], planes[m // 2]
    out = lo.copy()
    out += hi
    out *= 0.5
    return out


# ---------------------------------------------------------------------------
# Group statistics
# ---------------------------------------------------------------------------
def _choose_groups(h: int, w: int, extra: int = 2) -> int:
    """Pick 7 groups, dropping to 5 for very large frames."""
    groups = 7
    if h * w * 3 * 4 * (groups + extra) > 3.5e9:
        groups = 5
    return groups


def _group_median(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    groups: int,
    *,
    compute_sigma: bool,
    sky_alpha: np.ndarray | None,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
    p0: float,
    p1: float,
    label: str,
    suffix: str = "",
    on_preview: PreviewFn | None = None,
    corrections: list | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Accumulate group means and return their per-pixel median.

    When ``compute_sigma`` is set, also return a per-frame noise estimate from
    the median absolute deviation of the group means.
    """
    n = len(arrays)
    h, w = arrays[0].shape[:2]
    groups = max(1, min(groups, n))
    # Contiguous blocks, not round-robin.  A round-robin group spans the whole
    # sequence, so every group mean carries the full star trail (dimmed) and
    # the median across groups can no longer reject it; the ground plate then
    # fills with trails.  Contiguous blocks each cover a different segment of
    # the trail, so a moving star is present in one block only and the median
    # throws it away.
    edges = np.linspace(0, n, groups + 1).round().astype(int)
    group_of = np.clip(np.searchsorted(edges, np.arange(n), side="right") - 1,
                       0, groups - 1)
    per_group = max(1, int(np.max(np.bincount(group_of, minlength=groups))))
    if per_group < 255:
        count_dtype = np.uint8
    elif per_group < 65000:
        count_dtype = np.uint16
    else:
        count_dtype = np.uint32

    sums = np.zeros((groups, h, w, 3), np.float32)
    counts = np.zeros((groups, h, w), count_dtype)
    bands = _band_bounds(h, w)
    band_buf = np.empty((max(y1 - y0 for y0, y1 in bands), w, 3), np.float32)
    unit = np.float32(1.0 / 65535.0)
    alpha_correction = None
    if corrections is not None and sky_alpha is not None:
        alpha_correction = (
            None if float(sky_alpha.min()) >= 0.999 else sky_alpha)

    for i in range(n):
        _check_cancel(cancel)
        warped, valid = _warp_frame_u16(arrays[i], transforms[i])
        g = group_of[i]
        dst, cnt = sums[g], counts[g]
        correction = corrections[i] if corrections is not None else None
        for y0, y1 in bands:
            hh = y1 - y0
            band = band_buf[:hh]
            np.multiply(warped[y0:y1], unit, out=band)
            if correction is not None:
                _apply_correction_band(
                    band, correction,
                    None if alpha_correction is None
                    else alpha_correction[y0:y1],
                    y0, y1, h)
            # Mask the add: windowed warps leave partial values in pixels the
            # validity mask marks as absent, and adding them biased every group
            # mean on the 1-2 px border ring.
            if valid is None:
                cv2.add(dst[y0:y1], band, dst[y0:y1])
            else:
                cv2.add(dst[y0:y1], band, dst[y0:y1], mask=valid[y0:y1])
            if count_dtype is np.uint32:
                # cv2.add has no unsigned 32-bit path; that many frames per
                # group is unrealistic, but keep numpy as the fallback.
                cnt[y0:y1] += 1 if valid is None else valid[y0:y1] != 0
            elif valid is None:
                cv2.add(cnt[y0:y1], 1, cnt[y0:y1])
            else:
                cv2.add(cnt[y0:y1], 1, cnt[y0:y1], mask=valid[y0:y1])
        if on_preview is not None:
            on_preview.feed(warped)
        del warped, valid
        if progress is not None:
            progress(
                p0 + (p1 - p0) * (i + 1) / n,
                f"{label} {i + 1}/{n}{suffix}",
            )

    empty = None
    if not counts.all():
        empty = counts == 0
    np.maximum(counts, 1, out=counts)
    if int(counts.min()) == int(counts.max()):
        # Every pixel saw the same number of frames: one scalar divide.
        inv = np.float32(1.0 / float(counts.max()))
        for g in range(groups):
            np.multiply(sums[g], inv, out=sums[g])
    else:
        for g in range(groups):
            np.divide(sums[g], counts[g][..., None], out=sums[g])
    del counts

    # Median (and MAD) are computed band by band so the group planes of one
    # band stay in cache while the network runs over them.
    centre = np.empty((h, w, 3), np.float32)
    sigma = np.empty((h, w, 3), np.float32) if compute_sigma else None
    factor = np.float32(
        1.4826 * _mad_correction(groups) * math.sqrt(max(1.0, n / groups))
    )
    for y0, y1 in bands:
        cur = [sums[g][y0:y1] for g in range(groups)]
        med = _median_planes([p.copy() for p in cur])
        centre[y0:y1] = med
        if not compute_sigma:
            continue
        cb = centre[y0:y1]
        dev = []
        for g, p in enumerate(cur):
            d = np.empty_like(p)
            np.subtract(p, cb, out=d)
            np.abs(d, out=d)
            if empty is not None:
                # A group that never covered a pixel contributes a deviation
                # of 0, exactly as the previous implementation did.
                miss = empty[g][y0:y1]
                if miss.any():
                    d[miss] = 0.0
            dev.append(d)
        sig = _median_planes(dev)
        np.multiply(sig, factor, out=sig)
        sigma[y0:y1] = sig
    del sums, empty

    if compute_sigma:
        # Blend with a robust global sky sigma (and floor it).
        sub = sigma[::4, ::4]
        if sky_alpha is not None:
            sky = sky_alpha[::4, ::4] > 0.5
            vals = sub[sky]
            del sky
        else:
            vals = sub.reshape(-1)
        if vals.size:
            glob = float(np.median(vals))
            if glob > 0.0:
                np.maximum(sigma, np.float32(glob), out=sigma)
        del vals, sub
        np.maximum(sigma, np.float32(1e-5), out=sigma)
    return centre, sigma


# ---------------------------------------------------------------------------
# Streaming select
# ---------------------------------------------------------------------------
def _blend_ground_plate(
    out: np.ndarray,
    valid: np.ndarray,
    sky_alpha: np.ndarray | None,
    ground_plate: np.ndarray | None,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a shared foreground plate under an aligned sky stack.

    Used by both ``freeze`` and ``select``; the plate is built without
    alignment so it stays pixel-identical, which is what a time-lapse needs.
    """
    if ground_plate is None or ground_plate.shape[:2] != (height, width):
        return out, valid
    alpha = (
        np.ones((height, width), np.float32)
        if sky_alpha is None
        else np.asarray(sky_alpha, np.float32)
    )
    if _alpha_needs_feather(alpha):
        alpha = gaussian_blur(alpha, 2.0)
        np.clip(alpha, 0.0, 1.0, out=alpha)
    if float(alpha.min()) >= 0.999:
        return out, valid
    ground = np.array(ground_plate, np.float32, copy=True)
    np.multiply(out, alpha[..., None], out=out)
    np.multiply(ground, (1.0 - alpha)[..., None], out=ground)
    np.add(out, ground, out=out)
    combined = np.ones((height, width), bool)
    np.copyto(combined, valid, where=alpha >= 0.5)
    return out, combined


def _stack_select(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    settings,
    sky_alpha: np.ndarray,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
    bad_pixels: np.ndarray | None = None,
    log: Callable[[str], None] | None = None,
    groups: int | None = None,
    p0: float = 0.05,
    p1: float = 0.98,
    weights: list[float] | None = None,
    preview: "_LivePreview | None" = None,
    ground_plate: np.ndarray | None = None,
    corrections: list | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(arrays)
    h, w = arrays[0].shape[:2]
    if groups is None:
        groups = _choose_groups(h, w)
    groups = max(1, min(groups, n))

    # Per-frame weights feed the integration mean only.  The pass-1 centre is
    # a group median, which is already a robust estimate and does not need
    # them, and weighting the coverage accumulator there would cost another
    # float plane per group.  Equal weights are treated as absent so the
    # default path keeps its exact numerics and speed.
    if weights is not None:
        weights = [float(v) for v in weights]
        if len(weights) != n:
            raise ValueError("weights must have one value per frame.")
        if max(weights) - min(weights) < 1e-3 * max(1.0, max(weights)):
            weights = None
    frame_weights = weights

    reject_low = float(getattr(settings, "reject_low", 4.0))
    reject_high = float(getattr(settings, "reject_high", 4.0))
    reject_dilate = int(getattr(settings, "reject_dilate", 1))

    p_mid = p0 + 0.806 * (p1 - p0)
    centre, sigma = _group_median(
        arrays, transforms, groups,
        compute_sigma=True, sky_alpha=sky_alpha,
        progress=progress, cancel=cancel,
        p0=p0, p1=p_mid,
        label="Integrating frame", suffix=" (pass 1)",
        on_preview=preview,
        corrections=corrections,
    )
    _check_cancel(cancel)

    # The rejection window is identical for every frame, so it is built once
    # instead of being recomputed per frame with four full-frame passes.
    lo = np.empty_like(centre)
    hi = np.empty_like(centre)
    np.multiply(sigma, np.float32(reject_low), out=lo)
    np.subtract(centre, lo, out=lo)
    np.multiply(sigma, np.float32(reject_high), out=hi)
    np.add(centre, hi, out=hi)
    np.clip(lo, 0.0, 1.0, out=lo)
    np.clip(hi, 0.0, 1.0, out=hi)
    del sigma

    acc = np.zeros((h, w, 3), np.float32)
    weight = np.zeros((h, w), np.float32)

    bands = _band_bounds(h, w)
    bh = max(y1 - y0 for y0, y1 in bands)
    band_f = np.empty((bh, w, 3), np.float32)
    good_u8 = np.empty((bh, w), np.uint8)
    bad_u8 = np.empty((bh, w), np.uint8)
    dil_u8 = np.empty((bh, w), np.uint8)
    kernel = None
    if reject_dilate > 0 and cv2 is not None:
        k = 2 * reject_dilate + 1
        kernel = np.ones((k, k), np.uint8)
    unit = np.float32(1.0 / 65535.0)

    valid_total = 0
    kept_total = 0
    alpha_correction = None
    if corrections is not None and sky_alpha is not None:
        alpha_correction = (
            None if float(sky_alpha.min()) >= 0.999 else sky_alpha)

    for i in range(n):
        _check_cancel(cancel)
        warped, valid = _warp_frame_u16(arrays[i], transforms[i])
        frame_w = 1.0 if frame_weights is None else frame_weights[i]
        correction = corrections[i] if corrections is not None else None

        for y0, y1 in bands:
            hh = y1 - y0
            band = band_f[:hh]
            np.multiply(warped[y0:y1], unit, out=band)
            if correction is not None:
                _apply_correction_band(
                    band, correction,
                    None if alpha_correction is None
                    else alpha_correction[y0:y1],
                    y0, y1, h)
            if bad_pixels is not None:
                bp = bad_pixels[y0:y1]
                if bp.any():
                    band[bp] = centre[y0:y1][bp]

            # kept = pixel within [lo, hi] on every channel, dilated rejection.
            cv2.inRange(band, lo[y0:y1], hi[y0:y1], good_u8[:hh])
            if valid is not None:
                # Out-of-frame pixels must not seed the dilation: they are not
                # evidence of a bad pixel, they are just absent.
                cv2.bitwise_and(good_u8[:hh], valid[y0:y1], good_u8[:hh])
            cv2.bitwise_not(good_u8[:hh], bad_u8[:hh])
            if kernel is not None:
                if valid is not None:
                    cv2.bitwise_and(bad_u8[:hh], valid[y0:y1], bad_u8[:hh])
                cv2.dilate(bad_u8[:hh], kernel, dil_u8[:hh])
                cv2.bitwise_not(dil_u8[:hh], good_u8[:hh])
            else:
                cv2.bitwise_not(bad_u8[:hh], good_u8[:hh])
            if valid is None:
                valid_total += hh * w
            else:
                # Dilation may spread back over the border, so exclude invalid
                # pixels once more after it.
                cv2.bitwise_and(good_u8[:hh], valid[y0:y1], good_u8[:hh])
                valid_total += int(np.count_nonzero(valid[y0:y1]))
            kept = good_u8[:hh]
            kept_total += int(np.count_nonzero(kept))
            if frame_w != 1.0:
                # Weight this frame's contribution to the integration mean.
                # The coverage accumulator takes the same scalar, so the
                # division at the end is a true weighted mean.
                np.multiply(band, frame_w, out=band)
            cv2.add(acc[y0:y1], band, acc[y0:y1], mask=kept)
            cv2.add(weight[y0:y1], frame_w, weight[y0:y1], mask=kept)
        if preview is not None:
            preview.feed(warped)
        del warped, valid
        if progress is not None:
            progress(
                p_mid + (p1 - p_mid) * (i + 1) / n,
                f"Integrating frame {i + 1}/{n} (pass 2)",
            )

    del band_f, good_u8, bad_u8, dil_u8, kernel, lo, hi

    valid = weight > 0
    weight[~valid] = 1.0
    np.divide(acc, weight[..., None], out=acc)
    # Pixels rejected in every frame must not become black holes: fall back to
    # the pass-1 centre, which is a robust estimate of the same pixels.
    if not valid.all():
        acc[~valid] = centre[~valid]
    del weight, centre
    acc, valid = _blend_ground_plate(
        acc, valid, sky_alpha, ground_plate, h, w)

    valid_fraction = float(valid.mean()) if valid.size else 0.0
    rejected_fraction = (
        float(valid_total - kept_total) / valid_total if valid_total else 0.0
    )
    stats = {
        "method": "select",
        "streaming": True,
        "groups": groups,
        "rejected_fraction": rejected_fraction,
        "frames": n,
        "valid_fraction": valid_fraction,
    }
    if frame_weights is not None:
        stats["weighted"] = True
        stats["weight_min"] = round(min(frame_weights), 4)
        stats["weight_max"] = round(max(frame_weights), 4)
    if log is not None:
        log(
            f"Stacked {n} frames with streaming select ({groups} groups, "
            f"{rejected_fraction * 100.0:.1f}% rejected)."
        )
    return acc, valid, stats


def _alpha_needs_feather(alpha: np.ndarray) -> bool:
    """True when a sky mask has hard edges (nearly binary, few mid values)."""
    lo = float(alpha.min()) if alpha.size else 0.0
    hi = float(alpha.max()) if alpha.size else 0.0
    if hi - lo < 0.02:
        return False
    mid = np.count_nonzero((alpha > 0.05) & (alpha < 0.95))
    return mid < 0.02 * alpha.size


# ---------------------------------------------------------------------------
# Freeze ground
# ---------------------------------------------------------------------------
def build_ground_plate(
    arrays: list[np.ndarray],
    centre: int | None = None,
    count: int = 3,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> np.ndarray:
    """Return a fixed, unaligned foreground plate for a freeze stack.

    A time-lapse renders many windows over the same tripod shot.  Building the
    plate once and reusing it keeps the foreground bit-identical from frame to
    frame; rebuilding it per window would make branches and rocks shimmer as
    the noise realisation changed.
    """
    n = len(arrays)
    if n == 0:
        raise ValueError("No images to build a foreground plate from.")
    h, w = arrays[0].shape[:2]
    count = max(1, min(int(count), n))
    if centre is None or not (0 <= int(centre) < n):
        centre = n // 2
    lo = max(0, min(int(centre) - count // 2, n - count))
    subset = arrays[lo:lo + count]
    groups = max(1, min(_choose_groups(h, w, extra=3), len(subset)))
    plate, _ = _group_median(
        subset, [Alignment()] * len(subset), groups,
        compute_sigma=False, sky_alpha=None,
        progress=progress, cancel=cancel,
        p0=0.0, p1=0.05,
        label="Preparing foreground",
    )
    return plate


def _stack_freeze(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    settings,
    sky_alpha: np.ndarray,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
    bad_pixels: np.ndarray | None = None,
    log: Callable[[str], None] | None = None,
    weights: list[float] | None = None,
    ground_index: int | None = None,
    ground_plate: np.ndarray | None = None,
    preview: "_LivePreview | None" = None,
    corrections: list | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(arrays)
    h, w = arrays[0].shape[:2]
    groups = max(1, min(_choose_groups(h, w, extra=3), n))

    sky, sky_valid, stats = _stack_select(
        arrays, transforms, settings, sky_alpha,
        progress, cancel, bad_pixels=bad_pixels, log=None,
        groups=groups, p0=0.05, p1=0.70, weights=weights,
        preview=preview, corrections=corrections,
    )
    _check_cancel(cancel)

    alpha = (
        np.ones((h, w), np.float32)
        if sky_alpha is None
        else np.asarray(sky_alpha, np.float32)
    )
    if _alpha_needs_feather(alpha):
        alpha = gaussian_blur(alpha, 2.0)
        np.clip(alpha, 0.0, 1.0, out=alpha)

    if float(alpha.min()) >= 0.999:
        # No foreground was found (a sky-only frame, or a manual all-sky
        # mask).  Building a ground plate would only mix an unaligned copy of
        # the stars back in at zero weight, so skip it.
        stats = dict(stats)
        stats["method"] = "freeze"
        stats["streaming"] = True
        stats["groups"] = groups
        stats["frames"] = n
        stats["valid_fraction"] = float(sky_valid.mean()) if sky_valid.size else 0.0
        return sky, sky_valid, stats

    # Ground: a short block of adjacent frames, with no alignment so the
    # treeline stays sharp.  A median over the *whole* sequence is tempting
    # but the wind moves every branch between frames, so that median is an
    # average of all their positions and reads as a ghosted double edge with
    # bright rims.  Three consecutive frames keep the silhouette crisp, still
    # reject stars drifting through the branches, and cut sensor noise by
    # about half.  A Milky Way scene anchors that block on the frame the user
    # chose as the reference, so the landscape matches the composition they
    # picked instead of whatever happens to sit in the middle of the sequence.
    identity = Alignment()
    ground_count = min(3, n)
    if ground_index is not None and 0 <= int(ground_index) < n:
        centre = int(ground_index)
        anchor = "reference"
    else:
        centre = n // 2
        anchor = "middle"
    if ground_plate is not None and ground_plate.shape[:2] == (h, w):
        ground = np.array(ground_plate, np.float32, copy=True)
        anchor = "shared plate"
        ground_count = 0
    else:
        ground_lo = max(0, min(centre - ground_count // 2, n - ground_count))
        if ground_count < n:
            ground_arrays = [arrays[i]
                             for i in range(ground_lo, ground_lo + ground_count)]
        else:
            ground_arrays = arrays
        ground, _ = _group_median(
            ground_arrays, [identity] * ground_count,
            min(groups, ground_count),
            compute_sigma=False, sky_alpha=None,
            progress=progress, cancel=cancel,
            p0=0.70, p1=0.95,
            label="Analysing foreground",
        )

    inv = 1.0 - alpha

    out = sky
    np.multiply(out, alpha[..., None], out=out)
    np.multiply(ground, inv[..., None], out=ground)
    np.add(out, ground, out=out)
    del ground, inv

    # The ground plate is built without alignment, so it covers the whole
    # frame; only the sky half can contain rotated-in black corners.  Keeping
    # those out of the mask is what makes ``valid_fraction`` and the
    # auto-stretch percentiles mean something.
    valid = np.ones((h, w), bool)
    np.copyto(valid, sky_valid, where=alpha >= 0.5)
    stats = dict(stats)
    stats["method"] = "freeze"
    stats["streaming"] = True
    stats["groups"] = groups
    stats["frames"] = n
    stats["valid_fraction"] = float(valid.mean()) if valid.size else 0.0
    if log is not None:
        if anchor == "shared plate":
            log(
                f"Froze the foreground from one shared plate "
                f"(streaming sky, {groups} groups)."
            )
        else:
            where = ("the reference frame" if anchor == "reference"
                     else "the middle of the sequence")
            log(
                f"Froze foreground from the {ground_count} frames nearest "
                f"{where} (streaming sky, {groups} groups)."
            )
    return out, valid, stats


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def stack_images(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    settings,
    sky_alpha: np.ndarray,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    log: Callable[[str], None] | None = None,
    *,
    bad_pixels: np.ndarray | None = None,
    weights: list[float] | None = None,
    ground_index: int | None = None,
    ground_plate: np.ndarray | None = None,
    on_preview: PreviewFn | None = None,
    preview_every: int | None = None,
    corrections: list | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stack ``arrays`` onto the reference frame.

    Returns ``(linear_float32_image, valid_mask, stats)``.

    ``bad_pixels`` is an optional full-resolution boolean mask of known sensor
    defects; those pixels are replaced by the pass-1 centre before rejection.
    ``weights`` are optional per-frame multipliers for the integration mean
    (all three star methods); equal weights are equivalent to none.
    """
    n = len(arrays)
    if n == 0:
        raise ValueError("No images to stack.")
    h, w = arrays[0].shape[:2]
    for i, a in enumerate(arrays):
        if a.shape[:2] != (h, w):
            raise ValueError(
                f"Image {i + 1} has a different resolution "
                f"({a.shape[1]}x{a.shape[0]} vs {w}x{h})."
            )
    if transforms is None or len(transforms) != n:
        transforms = [Alignment() for _ in range(n)]
    if sky_alpha is None:
        sky_alpha = np.ones((h, w), np.float32)
    elif sky_alpha.shape[:2] != (h, w):
        from .imageops import resize
        sky_alpha = resize(sky_alpha, w, h)
    if bad_pixels is not None:
        bad_pixels = np.asarray(bad_pixels, bool)
        if bad_pixels.shape[:2] != (h, w):
            raise ValueError("bad_pixels must have the same size as the frames.")

    method = settings.method
    mode = settings.mode
    preview = _LivePreview(on_preview, n, every=preview_every) \
        if on_preview is not None else None

    try:
        if mode == "trails":
            return _stack_trails(arrays, transforms, settings, sky_alpha,
                                 progress, cancel, log)

        if weights is not None:
            if len(weights) != n:
                raise ValueError("weights must have one value per frame.")
            if not any(abs(float(v) - 1.0) > 1e-6 for v in weights):
                weights = None

        if method == "accumulate":
            return _stack_accumulate(arrays, transforms, sky_alpha, progress,
                                     cancel, weights=weights, preview=preview,
                                     corrections=corrections)

        if method == "freeze":
            return _stack_freeze(arrays, transforms, settings, sky_alpha,
                                 progress, cancel, bad_pixels=bad_pixels, log=log,
                                 weights=weights, ground_index=ground_index,
                                 ground_plate=ground_plate, preview=preview,
                                 corrections=corrections)

        return _stack_select(arrays, transforms, settings, sky_alpha,
                             progress, cancel, bad_pixels=bad_pixels, log=log,
                             weights=weights, preview=preview,
                             ground_plate=ground_plate, corrections=corrections)
    finally:
        # One 60 MP scratch frame must not outlive the stack that needed it.
        _release_ram_frame()


# ---------------------------------------------------------------------------
# Accumulation (long-exposure average)
# ---------------------------------------------------------------------------
def _stack_accumulate(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    sky_alpha: np.ndarray,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
    weights: list[float] | None = None,
    preview: "_LivePreview | None" = None,
    corrections: list | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(arrays)
    h, w = arrays[0].shape[:2]
    acc = np.zeros((h, w, 3), np.float32)
    count = np.zeros((h, w), np.float32)

    bands = _band_bounds(h, w)
    band_buf = np.empty((max(y1 - y0 for y0, y1 in bands), w, 3), np.float32)
    unit = np.float32(1.0 / 65535.0)
    alpha_correction = None
    if corrections is not None and sky_alpha is not None:
        alpha_correction = (
            None if float(sky_alpha.min()) >= 0.999 else sky_alpha)

    for i in range(n):
        _check_cancel(cancel)
        warped, valid = _warp_frame_u16(arrays[i], transforms[i])
        frame_w = 1.0 if weights is None else weights[i]
        correction = corrections[i] if corrections is not None else None
        for y0, y1 in bands:
            hh = y1 - y0
            band = band_buf[:hh]
            np.multiply(warped[y0:y1], unit, out=band)
            if correction is not None:
                _apply_correction_band(
                    band, correction,
                    None if alpha_correction is None
                    else alpha_correction[y0:y1],
                    y0, y1, h)
            if frame_w != 1.0:
                np.multiply(band, frame_w, out=band)
            if valid is None:
                cv2.add(acc[y0:y1], band, acc[y0:y1])
                count[y0:y1] += frame_w
            else:
                v = valid[y0:y1]
                cv2.add(acc[y0:y1], band, acc[y0:y1], mask=v)
                count[y0:y1] += np.float32(frame_w) * (v != 0)
        if preview is not None:
            preview.feed(warped)
        del warped, valid
        if progress is not None:
            progress(0.05 + 0.75 * (i + 1) / n,
                     f"Accumulating frame {i + 1}/{n}")

    valid = count > 0
    count[~valid] = 1.0
    np.divide(acc, count[..., None], out=acc)
    acc[~valid] = 0.0
    del count

    stats = {
        "method": "accumulate",
        "frames": n,
        "valid_fraction": float(valid.mean()) if valid.size else 0.0,
        "streaming": True,
    }
    if weights is not None:
        stats["weighted"] = True
        stats["weight_min"] = round(min(weights), 4)
        stats["weight_max"] = round(max(weights), 4)
    return acc, valid, stats


# ---------------------------------------------------------------------------
# Trails / align-only (unchanged)
# ---------------------------------------------------------------------------
def _stack_trails(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    settings,
    sky_alpha: np.ndarray,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    from .trails import stack_trails

    if settings.trail_align:
        use_transforms = transforms
    else:
        use_transforms = None
    return stack_trails(
        arrays,
        settings,
        sky_alpha,
        use_transforms,
        progress=progress,
        cancel=cancel,
        log=log,
    )


def align_only_export(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    out_dir: str,
    names: list[str],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> list[str]:
    """Write aligned linear TIFF frames (16-bit, no tone curve)."""
    import os

    from .output import save_linear_tiff

    os.makedirs(out_dir, exist_ok=True)
    h, w = arrays[0].shape[:2]
    written: list[str] = []
    th = 512
    for idx, (arr, al, name) in enumerate(zip(arrays, transforms, names)):
        _check_cancel(cancel)
        canvas = np.zeros((h, w, 3), np.uint16)
        for y0 in range(0, h, th):
            _check_cancel(cancel)
            hh = min(th, h - y0)
            tile, ok = warp_tile(arr, al, 0, y0, w, hh)
            tile16 = np.clip(tile * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
            tile16[~ok] = 0
            canvas[y0:y0 + hh] = tile16
        stem = os.path.splitext(os.path.basename(name))[0]
        path = os.path.join(out_dir, f"{stem}_aligned.tif")
        save_linear_tiff(canvas, path)
        written.append(path)
        if progress is not None:
            progress((idx + 1) / len(arrays), f"Exported {os.path.basename(path)}")
    return written
