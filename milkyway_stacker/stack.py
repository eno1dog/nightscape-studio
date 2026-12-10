"""Image stacking: accumulation, sigma clipping, freeze ground, star trails."""

from __future__ import annotations

import math
import warnings
from typing import Callable

import numpy as np

from .align import Alignment, warp_tile
from .imageops import gaussian_blur, to_float

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


def _check_cancel(cancel: CancelFn | None):
    if cancel is not None and cancel():
        raise InterruptedError("Stacking cancelled.")


def _tile_height(n: int, width: int, budget_bytes: float, multiplier: int = 1) -> int:
    per_row = max(1, n) * width * 3 * 4 * multiplier
    th = int(budget_bytes / per_row)
    return int(np.clip(th, 8, 512))


def _clipped_mean(stack: np.ndarray, sigma: float, iterations: int = 3) -> np.ndarray:
    """Sigma-clipped mean along axis 0, ignoring NaNs."""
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


def stack_images(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    settings,
    sky_alpha: np.ndarray,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stack ``arrays`` onto the reference frame.

    Returns ``(linear_float32_image, valid_mask, stats)``.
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

    method = settings.method
    mode = settings.mode

    if mode == "trails":
        return _stack_trails(arrays, transforms, settings, sky_alpha,
                             progress, cancel, log)

    if method == "accumulate":
        return _stack_accumulate(arrays, transforms, sky_alpha, progress, cancel)

    multiplier = 2 if method == "freeze" else 1
    th = _tile_height(n, w, 320e6, multiplier)
    out = np.zeros((h, w, 3), np.float32)
    valid = np.zeros((h, w), bool)
    ntiles = math.ceil(h / th)
    total = ntiles * n
    done = 0

    for t, y0 in enumerate(range(0, h, th)):
        _check_cancel(cancel)
        th_tile = min(th, h - y0)
        stack = np.empty((n, th_tile, w, 3), np.float32)
        for i in range(n):
            _check_cancel(cancel)
            tile, ok = warp_tile(arrays[i], transforms[i], 0, y0, w, th_tile)
            tile[~ok] = np.nan
            stack[i] = tile
            done += 1
            if progress is not None:
                progress(0.05 + 0.75 * done / total,
                         f"Stacking tile {t + 1}/{ntiles} · frame {i + 1}/{n}")

        if method == "freeze":
            stack_u = np.empty_like(stack)
            for i in range(n):
                _check_cancel(cancel)
                tile = to_float(arrays[i][y0:y0 + th_tile, :, :])
                stack_u[i] = tile
                done += 1
                if progress is not None:
                    progress(0.05 + 0.75 * min(1.0, done / (total * 2)),
                             f"Analysing foreground · frame {i + 1}/{n}")

            a_mean = _clipped_mean(stack, settings.sigma)
            u_mean = _clipped_mean(stack_u, settings.sigma)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                var_a = np.nanvar(stack, axis=0).mean(axis=2)
                var_u = np.nanvar(stack_u, axis=0).mean(axis=2)
            ratio = (var_a - var_u) / (var_a + var_u + 1e-7)
            fg_auto = np.clip(ratio * 1.8, 0.0, 1.0)
            fg_auto = gaussian_blur(fg_auto, 2.0)
            alpha_tile = sky_alpha[y0:y0 + th_tile]
            fg = np.maximum(1.0 - alpha_tile, fg_auto * 0.92)
            fg = np.clip(gaussian_blur(fg, 1.5), 0.0, 1.0)[..., None]
            combined = a_mean * (1.0 - fg) + u_mean * fg
            out[y0:y0 + th_tile] = combined
            valid[y0:y0 + th_tile] = _valid_count(stack_u) > 0
        else:
            mean = _clipped_mean(stack, settings.sigma)
            out[y0:y0 + th_tile] = mean
            valid[y0:y0 + th_tile] = _valid_count(stack) > 0

    frac = float(valid.mean()) if valid.size else 0.0
    stats = {
        "method": method,
        "frames": n,
        "valid_fraction": frac,
        "tile_height": th,
    }
    if log is not None:
        log(f"Stacked {n} frames with {method} (sigma {settings.sigma:.1f}).")
    return out, valid, stats


def _stack_accumulate(
    arrays: list[np.ndarray],
    transforms: list[Alignment],
    sky_alpha: np.ndarray,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(arrays)
    h, w = arrays[0].shape[:2]
    th = 512
    ntiles = math.ceil(h / th)
    total = ntiles * n
    done = 0
    acc = np.zeros((h, w, 3), np.float32)
    count = np.zeros((h, w), np.float32)

    for t, y0 in enumerate(range(0, h, th)):
        _check_cancel(cancel)
        hh = min(th, h - y0)
        tile_sum = np.zeros((hh, w, 3), np.float32)
        tile_count = np.zeros((hh, w), np.float32)
        for i in range(n):
            _check_cancel(cancel)
            tile, ok = warp_tile(arrays[i], transforms[i], 0, y0, w, hh)
            tile_sum += tile
            tile_count += ok
            done += 1
            if progress is not None:
                progress(0.05 + 0.75 * done / total,
                         f"Accumulating tile {t + 1}/{ntiles} · frame {i + 1}/{n}")
        cnt = np.maximum(tile_count, 1.0)
        acc[y0:y0 + hh] = tile_sum / cnt[..., None]
        count[y0:y0 + hh] = tile_count

    valid = count > 0
    acc[~valid] = 0.0
    stats = {
        "method": "accumulate",
        "frames": n,
        "valid_fraction": float(valid.mean()),
        "tile_height": th,
    }
    return acc, valid, stats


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
