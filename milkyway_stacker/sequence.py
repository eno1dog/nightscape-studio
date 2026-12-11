"""Frame generators for sequence and video export.

Star-trail movies show the trail building up frame by frame, which is what
StarStaX users expect.  Deep-sky movies show the source frames with the current
develop treatment.  Frames are rendered one at a time so memory stays flat.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

from .align import estimate_alignment, warp_tile
from .config import StackSettings
from .develop import render_preview
from .imageops import gaussian_blur, to_float
from .mask import SkyMask
from .rawio import decode_image
from .stars import detect_stars
from .trails import comet_weights, estimate_gap_length, fill_gaps

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


def _develop_flags(settings) -> dict:
    return {
        "background": bool(getattr(settings, "background", False)),
        "neutralize": bool(getattr(settings, "neutralize", False)),
        "scnr": bool(getattr(settings, "scnr", False)),
        "repair_cores": bool(getattr(settings, "repair_cores", False)),
    }


def _check(cancel: CancelFn | None):
    if cancel is not None and cancel():
        raise InterruptedError("Export cancelled.")


def _blend(accumulator: np.ndarray, frame: np.ndarray, mode: str,
           count: int = 1) -> np.ndarray:
    if mode == "darken":
        return np.minimum(accumulator, frame)
    if mode == "average":
        # A true running mean; ``(a + frame) * 0.5`` is an exponential average
        # where the last frame dominates, so an averaged movie did not match
        # the averaged stack.
        return accumulator + (frame - accumulator) / max(int(count), 1)
    if mode == "add":
        return np.clip(accumulator + frame, 0.0, 1.0)
    if mode == "multiply":
        return accumulator * frame
    if mode == "subtract":
        return np.clip(accumulator - frame, 0.0, 1.0)
    return np.maximum(accumulator, frame)


def iter_trail_buildup(
    paths: list[str],
    stack: StackSettings,
    mask: SkyMask | None,
    develop,
    max_dim: int = 1920,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> Iterator[np.ndarray]:
    """Yield the cumulative trail image after each source frame.

    The movie follows the same order of operations as the still stack
    (:func:`trails.stack_trails`): segmentation, optional alignment, comet
    weighting, then blending.  Gap filling runs on the final frame only -- it is
    a property of the finished trail, and running the directional search on all
    200 intermediate frames would multiply the export time for a result nobody
    can see.
    """
    if not paths:
        return
    total = len(paths)
    accumulator: np.ndarray | None = None
    plain: np.ndarray | None = None
    previous: np.ndarray | None = None
    alpha: np.ndarray | None = None
    mode = stack.trail_blend
    comet = bool(stack.trail_comet and mode == "lighten")
    # The still stack applies these weights with a per-frame maximum.  Compute
    # the same weights up front instead of decaying the accumulator step by
    # step: the old "end" path lost the 0.02 floor, so old frames vanished far
    # faster in the movie than in the saved stack.
    weights = (comet_weights(total, stack.trail_tail, stack.trail_fade)
               if comet else None)
    align = bool(getattr(stack, "trail_align", False))
    align_mode = str(getattr(stack, "align_model", "rotation"))
    ref_stars: np.ndarray | None = None

    for index, path in enumerate(paths):
        _check(cancel)
        # No half-size decode: an exported sequence keeps the source
        # resolution, and a video is resized from the full frame rather than
        # from a demosaiced half frame.
        arr, _ = decode_image(path, max_dim=max_dim)
        frame = to_float(arr)
        if frame.ndim == 2:
            frame = np.repeat(frame[..., None], 3, axis=2)
        h, w = frame.shape[:2]
        if alpha is None or alpha.shape[:2] != (h, w):
            alpha = (mask.alpha(h, w) if mask is not None
                     else np.ones((h, w), np.float32))
            if not np.all(alpha > 0.999):
                sigma = max(1.0, 0.002 * min(h, w))
                alpha = np.clip(gaussian_blur(alpha, sigma), 0.0, 1.0)
        # Keep the unwarped frame for gap estimation: alignment below may
        # replace ``frame`` with a warped version, and the gap is the motion of
        # the stars between two *consecutive* frames.
        raw = frame

        if align and w > 8 and h > 8:
            try:
                stars = detect_stars(frame, alpha, max_stars=400, max_dim=1200)
                if ref_stars is None:
                    ref_stars = stars
                elif len(stars) >= 6 and len(ref_stars) >= 6:
                    al = estimate_alignment(
                        ref_stars, stars, (h, w), (h, w), mode=align_mode)
                    if al.success and al.rms <= 6.0:
                        warped, ok = warp_tile(frame, al, 0, 0, w, h)
                        # Keep the original frame outside the warped area so
                        # the foreground is not black in the movie.
                        frame = np.where(ok[..., None], warped, frame)
            except Exception:
                # A frame the matcher cannot solve simply stays unwarped,
                # exactly like the still stack's alignment fallback.
                pass

        if comet:
            weight = float(weights[index])
            weighted = frame if weight >= 1.0 else frame * weight
        else:
            weighted = frame

        if accumulator is None:
            accumulator = weighted.copy()
            count = 1
        elif comet:
            np.maximum(accumulator, weighted, out=accumulator)
            count += 1
        else:
            count += 1
            accumulator = _blend(accumulator, weighted, mode, count)

        # Keep foreground in the comet look exactly as the still stack does:
        # the plain (unweighted) maximum, not the first frame, or the movie
        # would end up darker on the foreground than the stack.
        use_plain = comet and not np.all(alpha > 0.999)
        if use_plain:
            if plain is None:
                plain = frame.copy()
            else:
                np.maximum(plain, frame, out=plain)

        output = accumulator
        if use_plain and plain is not None:
            a = alpha[..., None]
            output = accumulator * a + plain * (1.0 - a)

        if index == total - 1 and stack.gap_fill:
            gap = int(stack.gap_length)
            if stack.gap_auto and previous is not None:
                try:
                    # ``estimate_gap_length`` measures the displacement between
                    # its two inputs, so it must see *consecutive* frames.  The
                    # first and last frames span the whole sequence (total
                    # motion, clamped to 101 px), not the one-frame step a gap
                    # has to bridge -- that is what the still stack measures.
                    gap = estimate_gap_length(
                        [previous, raw], alpha, max_dim=900)
                except Exception:
                    gap = int(stack.gap_length)
            output, _mask = fill_gaps(
                output, alpha, gap,
                float(stack.gap_sensitivity),
                float(stack.gap_amount),
                auto=False,
                cancel=cancel,
            )

        previous = raw

        display = render_preview(
            output.astype(np.float32), develop, sky_alpha=alpha, max_dim=max_dim,
            **_develop_flags(develop))
        if progress is not None:
            progress((index + 1) / total,
                     f"Building trail frame {index + 1}/{total}")
        yield display


def iter_input_frames(
    paths: list[str],
    mask: SkyMask | None,
    develop,
    max_dim: int = 1920,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> Iterator[np.ndarray]:
    """Yield each source frame with the current develop treatment."""
    total = max(1, len(paths))
    for index, path in enumerate(paths):
        _check(cancel)
        arr, _ = decode_image(path, max_dim=max_dim)
        linear = to_float(arr)
        if linear.ndim == 2:
            linear = np.repeat(linear[..., None], 3, axis=2)
        h, w = linear.shape[:2]
        alpha = (mask.alpha(h, w) if mask is not None
                 else np.ones((h, w), np.float32))
        display = render_preview(
            linear, develop, sky_alpha=alpha, max_dim=max_dim,
            **_develop_flags(develop))
        if progress is not None:
            progress((index + 1) / total,
                     f"Rendering frame {index + 1}/{total}")
        yield display


def iter_sequence(
    paths: list[str],
    stack: StackSettings,
    mask: SkyMask | None,
    develop,
    max_dim: int = 1920,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> Iterator[np.ndarray]:
    """Pick the right generator for the current stacking mode."""
    if stack.mode == "trails":
        return iter_trail_buildup(
            paths, stack, mask, develop, max_dim=max_dim,
            progress=progress, cancel=cancel)
    return iter_input_frames(
        paths, mask, develop, max_dim=max_dim,
        progress=progress, cancel=cancel)
