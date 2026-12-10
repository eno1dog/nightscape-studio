"""Frame generators for sequence and video export.

Star-trail movies show the trail building up frame by frame, which is what
StarStaX users expect.  Deep-sky movies show the source frames with the current
develop treatment.  Frames are rendered one at a time so memory stays flat.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

from .config import StackSettings
from .develop import render_preview
from .imageops import to_float
from .mask import SkyMask
from .rawio import decode_image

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


def _blend(accumulator: np.ndarray, frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "darken":
        return np.minimum(accumulator, frame)
    if mode == "average":
        return (accumulator + frame) * 0.5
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
    """Yield the cumulative trail image after each source frame."""
    if not paths:
        return
    total = len(paths)
    accumulator: np.ndarray | None = None
    first_linear: np.ndarray | None = None
    alpha: np.ndarray | None = None
    n_tail = max(1.0, float(stack.trail_tail) / 100.0 * total)
    mode = stack.trail_blend
    comet = bool(stack.trail_comet and mode == "lighten")
    for index, path in enumerate(paths):
        _check(cancel)
        arr, _ = decode_image(path, half_size=True, max_dim=max_dim)
        frame = to_float(arr)
        if frame.ndim == 2:
            frame = np.repeat(frame[..., None], 3, axis=2)
        h, w = frame.shape[:2]
        if alpha is None or alpha.shape[:2] != (h, w):
            alpha = (mask.alpha(h, w) if mask is not None
                     else np.ones((h, w), np.float32))
        if first_linear is None:
            first_linear = frame.copy()

        weight = 1.0
        if comet:
            if stack.trail_fade == "start":
                weight = float(max(0.02, np.exp(-index / n_tail)))
            elif stack.trail_fade == "both":
                centre = (total - 1) / 2.0
                weight = float(max(0.02, np.exp(-abs(index - centre) / n_tail)))
        weighted = frame if weight >= 1.0 else frame * weight

        if accumulator is None:
            accumulator = weighted.copy()
        elif comet and stack.trail_fade == "end":
            decay = float(max(0.02, np.exp(-1.0 / n_tail)))
            accumulator = np.maximum(accumulator * decay, weighted)
        elif comet:
            accumulator = np.maximum(accumulator, weighted)
        else:
            accumulator = _blend(accumulator, weighted, mode)

        if alpha is not None and first_linear is not None and \
                not np.all(alpha > 0.999):
            output = accumulator * alpha[..., None] + \
                first_linear * (1.0 - alpha[..., None])
        else:
            output = accumulator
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
        arr, _ = decode_image(path, half_size=True, max_dim=max_dim)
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
