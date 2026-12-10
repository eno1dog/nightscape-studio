"""Image stacking: accumulation, sigma clipping, freeze ground, star trails."""

from __future__ import annotations

import math
import warnings
from typing import Callable

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .align import Alignment, warp_tile
from .imageops import gaussian_blur, to_float

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

# Transform kinds that can be applied to a whole frame with cv2.warpPerspective.
_WHOLE_FRAME_KINDS = frozenset(
    {"identity", "similarity", "homography", "rotation"}
)

# The median absolute deviation of a handful of group means is biased low for
# small group counts. This factor makes it a consistent single-frame noise
# estimate (verified for G = 5 and G = 7).
_MAD_CORRECTION = 1.45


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
    if al.kind == "identity" and al.k1 == 0.0:
        return to_float(src), np.ones((h, w), bool)

    if (
        cv2 is not None
        and al.k1 == 0.0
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


# ---------------------------------------------------------------------------
# Group statistics
# ---------------------------------------------------------------------------
def _choose_groups(h: int, w: int, extra: int = 2) -> int:
    """Pick 7 groups, dropping to 5 for very large frames."""
    groups = 7
    if h * w * 3 * 4 * (groups + extra) > 3.5e9:
        groups = 5
    return groups


def _axis0_median_inplace(arr: np.ndarray) -> np.ndarray:
    """Median along axis 0, partitioning ``arr`` in place to save memory."""
    g = arr.shape[0]
    if g == 1:
        return arr[0].copy()
    hi = g // 2
    if g % 2:
        arr.partition(hi, axis=0)
        return arr[hi].copy()
    lo = hi - 1
    arr.partition([lo, hi], axis=0)
    out = arr[lo] + arr[hi]
    out *= 0.5
    return out.astype(np.float32, copy=False)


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
    group_of = [int(np.clip(np.searchsorted(edges, i, side="right") - 1,
                            0, groups - 1)) for i in range(n)]
    per_group = max(1, int(np.max(np.bincount(group_of, minlength=groups))))
    if per_group < 255:
        count_dtype = np.uint8
    elif per_group < 65000:
        count_dtype = np.uint16
    else:
        count_dtype = np.uint32

    sums = np.zeros((groups, h, w, 3), np.float32)
    counts = np.zeros((groups, h, w), count_dtype)

    for i in range(n):
        _check_cancel(cancel)
        img, ok = _warp_frame(arrays[i], transforms[i])
        g = group_of[i]
        if ok.all():
            sums[g] += img
            counts[g] += 1
        else:
            np.add(sums[g], img, out=sums[g], where=ok[..., None])
            counts[g] += ok
        del img, ok
        if progress is not None:
            progress(
                p0 + (p1 - p0) * (i + 1) / n,
                f"{label} {i + 1}/{n}{suffix}",
            )

    empty = None
    if not counts.all():
        empty = counts == np.array(0, count_dtype)
    np.maximum(counts, 1, out=counts)
    np.divide(sums, counts[..., None], out=sums)
    del counts

    centre = _axis0_median_inplace(sums)
    sigma = None
    if compute_sigma:
        sums -= centre[None, ...]
        np.abs(sums, out=sums)
        if empty is not None:
            sums[empty] = 0.0
        # MAD of the group means estimates the *group-mean* noise. Scale it
        # back to single-frame noise so the pass-2 thresholds are meaningful.
        sigma = _axis0_median_inplace(sums)
        sigma *= np.float32(
            1.4826 * _MAD_CORRECTION * math.sqrt(max(1.0, n / groups))
        )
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
                # A per-pixel MAD from only a handful of groups is noisy; the
                # global sky value is a robust floor that prevents isolated
                # low-sigma pixels from rejecting clean frames.
                np.maximum(sigma, glob, out=sigma)
        del vals, sub
        np.maximum(sigma, 1e-5, out=sigma)
    del sums, empty
    return centre, sigma


# ---------------------------------------------------------------------------
# Streaming select
# ---------------------------------------------------------------------------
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
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(arrays)
    h, w = arrays[0].shape[:2]
    if groups is None:
        groups = _choose_groups(h, w)
    groups = max(1, min(groups, n))

    reject_low = float(getattr(settings, "reject_low", 4.0))
    reject_high = float(getattr(settings, "reject_high", 4.0))
    reject_dilate = int(getattr(settings, "reject_dilate", 1))
    weighted = bool(getattr(settings, "weighted", False))

    p_mid = p0 + 0.806 * (p1 - p0)
    centre, sigma = _group_median(
        arrays, transforms, groups,
        compute_sigma=True, sky_alpha=sky_alpha,
        progress=progress, cancel=cancel,
        p0=p0, p1=p_mid,
        label="Integrating frame", suffix=" (pass 1)",
    )
    _check_cancel(cancel)

    acc = np.zeros((h, w, 3), np.float32)
    weight = np.zeros((h, w), np.float32)

    # Rejection runs in horizontal bands so the scratch buffers stay small
    # even for 61 MP frames.
    band = min(h, max(8, int(4e6 / max(1, w))))
    zbuf = np.empty((band, w, 3), np.float32)
    bad = np.empty((band, w), bool)
    bad2 = np.empty((band, w), bool)
    bad3 = np.empty((band, w, 3), bool)
    alt3 = np.empty((band, w, 3), bool)
    kernel = None
    bad_u = None
    if reject_dilate > 0 and cv2 is not None:
        k = 2 * reject_dilate + 1
        kernel = np.ones((k, k), np.uint8)
        bad_u = np.empty((band, w), np.uint8)

    valid_total = 0
    kept_total = 0

    for i in range(n):
        _check_cancel(cancel)
        img, ok = _warp_frame(arrays[i], transforms[i])
        if bad_pixels is not None:
            # Never write into a caller-owned float32 array.
            if img is arrays[i]:
                img = img.copy()
            img[bad_pixels] = centre[bad_pixels]

        wt = 1.0
        if weighted:
            sub = img[::8, ::8] - centre[::8, ::8]
            scale = float(np.median(np.abs(sub))) * 1.4826
            del sub
            wt = 1.0 / max(scale * scale, 1e-8)

        for y0 in range(0, h, band):
            y1 = min(h, y0 + band)
            hh = y1 - y0
            sl = slice(y0, y1)
            zb = zbuf[:hh]
            b = bad[:hh]
            b2 = bad2[:hh]
            b3 = bad3[:hh]
            a3 = alt3[:hh]
            img_b = img[sl]
            sig_b = sigma[sl]
            cen_b = centre[sl]

            # b = img < centre - low*sigma  or  img > centre + high*sigma
            np.multiply(sig_b, reject_low, out=zb)
            np.subtract(cen_b, zb, out=zb)
            np.less(img_b, zb, out=b3)
            np.multiply(sig_b, reject_high, out=zb)
            np.add(cen_b, zb, out=zb)
            np.greater(img_b, zb, out=a3)
            np.logical_or(b3, a3, out=b3)
            np.any(b3, axis=2, out=b)
            if bad_u is not None:
                bu = bad_u[:hh]
                cv2.dilate(b.view(np.uint8), kernel, dst=bu)
                np.not_equal(bu, 0, out=b)

            np.logical_not(b, out=b2)
            np.logical_and(ok[sl], b2, out=b2)      # b2 now holds ``keep``

            valid_total += int(np.count_nonzero(ok[sl]))
            kept_total += int(np.count_nonzero(b2))
            if weighted:
                np.multiply(img_b, wt, out=zb)
                np.add(acc[sl], zb, out=acc[sl], where=b2[..., None])
                np.add(weight[sl], wt, out=weight[sl], where=b2)
            elif b2.all():
                acc[sl] += img_b
                weight[sl] += 1.0
            else:
                np.add(acc[sl], img_b, out=acc[sl], where=b2[..., None])
                np.add(weight[sl], 1.0, out=weight[sl], where=b2)
        del img, ok
        if progress is not None:
            progress(
                p_mid + (p1 - p_mid) * (i + 1) / n,
                f"Integrating frame {i + 1}/{n} (pass 2)",
            )

    del zbuf, bad, bad2, bad3, alt3, bad_u, kernel, sigma

    valid = weight > 0
    weight[~valid] = 1.0
    np.divide(acc, weight[..., None], out=acc)
    # Pixels rejected in every frame must not become black holes: fall back to
    # the pass-1 centre, which is a robust estimate of the same pixels.
    if not valid.all():
        acc[~valid] = centre[~valid]
    del weight, centre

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
def _stack_freeze(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    settings,
    sky_alpha: np.ndarray,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
    bad_pixels: np.ndarray | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(arrays)
    h, w = arrays[0].shape[:2]
    groups = max(1, min(_choose_groups(h, w, extra=3), n))

    sky, sky_valid, stats = _stack_select(
        arrays, transforms, settings, sky_alpha,
        progress, cancel, bad_pixels=bad_pixels, log=None,
        groups=groups, p0=0.05, p1=0.70,
    )
    _check_cancel(cancel)

    # Ground: a short block of adjacent frames, with no alignment so the
    # treeline stays sharp.  A median over the *whole* sequence is tempting
    # but the wind moves every branch between frames, so that median is an
    # average of all their positions and reads as a ghosted double edge with
    # bright rims.  Three consecutive frames keep the silhouette crisp, still
    # reject stars drifting through the branches, and cut sensor noise by
    # about half.
    identity = Alignment()
    ground_count = min(3, n)
    ground_lo = max(0, min(n // 2 - ground_count // 2, n - ground_count))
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

    alpha = (
        np.ones((h, w), np.float32)
        if sky_alpha is None
        else np.asarray(sky_alpha, np.float32)
    )
    if _alpha_needs_feather(alpha):
        alpha = gaussian_blur(alpha, 2.0)
        np.clip(alpha, 0.0, 1.0, out=alpha)
    inv = 1.0 - alpha

    out = sky
    np.multiply(out, alpha[..., None], out=out)
    np.multiply(ground, inv[..., None], out=ground)
    np.add(out, ground, out=out)
    del ground, inv

    valid = np.logical_or(sky_valid, np.ones((h, w), bool))
    stats = dict(stats)
    stats["method"] = "freeze"
    stats["streaming"] = True
    stats["groups"] = groups
    stats["frames"] = n
    stats["valid_fraction"] = float(valid.mean()) if valid.size else 0.0
    if log is not None:
        log(
            f"Froze foreground from the {ground_count} frames nearest the "
            f"middle of the sequence (streaming sky, {groups} groups)."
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
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stack ``arrays`` onto the reference frame.

    Returns ``(linear_float32_image, valid_mask, stats)``.

    ``bad_pixels`` is an optional full-resolution boolean mask of known sensor
    defects; those pixels are replaced by the pass-1 centre before rejection.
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

    if mode == "trails":
        return _stack_trails(arrays, transforms, settings, sky_alpha,
                             progress, cancel, log)

    if method == "accumulate":
        return _stack_accumulate(arrays, transforms, sky_alpha, progress, cancel)

    if method == "freeze":
        return _stack_freeze(arrays, transforms, settings, sky_alpha,
                             progress, cancel, bad_pixels=bad_pixels, log=log)

    return _stack_select(arrays, transforms, settings, sky_alpha,
                         progress, cancel, bad_pixels=bad_pixels, log=log)


# ---------------------------------------------------------------------------
# Accumulation (long-exposure average)
# ---------------------------------------------------------------------------
def _stack_accumulate(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    sky_alpha: np.ndarray,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(arrays)
    h, w = arrays[0].shape[:2]
    acc = np.zeros((h, w, 3), np.float32)
    count = np.zeros((h, w), np.float32)

    for i in range(n):
        _check_cancel(cancel)
        img, ok = _warp_frame(arrays[i], transforms[i])
        if ok.all():
            acc += img
            count += 1.0
        else:
            np.add(acc, img, out=acc, where=ok[..., None])
            np.add(count, 1.0, out=count, where=ok)
        del img, ok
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
