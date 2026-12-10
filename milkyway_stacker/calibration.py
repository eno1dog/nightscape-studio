"""Dark-frame and flat-field calibration."""

from __future__ import annotations

import os

import numpy as np

from .imageops import gaussian_blur, to_float
from .rawio import decode_image


class CalibrationError(RuntimeError):
    pass


def _average_frames(paths: list[str], progress=None, cancel=None,
                    label: str = "calibration frames",
                    max_dim: int | None = None,
                    half_size: bool = False) -> np.ndarray:
    if not paths:
        raise CalibrationError(f"No {label} were provided.")
    acc: np.ndarray | None = None
    n = 0
    for i, path in enumerate(paths):
        if cancel is not None and cancel():
            raise CalibrationError("Cancelled.")
        arr, _info = decode_image(path, half_size=half_size, max_dim=max_dim)
        x = to_float(arr).astype(np.float32)
        if acc is None:
            acc = np.zeros_like(x)
        if x.shape != acc.shape:
            raise CalibrationError(
                "Calibration frames must have the same resolution as the star "
                f"images.\n\n{x.shape[1]}x{x.shape[0]} vs {acc.shape[1]}x{acc.shape[0]}\n"
                f"{os.path.basename(path)}"
            )
        acc += x
        n += 1
        if progress is not None:
            progress((i + 1) / len(paths), f"Loading {label} {i + 1}/{len(paths)}")
    if acc is None or n == 0:
        raise CalibrationError(f"No usable {label}.")
    return acc / float(n)


def build_master_dark(paths: list[str], progress=None, cancel=None,
                      max_dim: int | None = None, half_size: bool = False) -> np.ndarray:
    """Average dark frames into a master dark (float32, linear 0..1)."""
    if not paths:
        return None  # type: ignore[return-value]
    return _average_frames(paths, progress=progress, cancel=cancel,
                           label="dark frames", max_dim=max_dim, half_size=half_size)


def build_master_flat(
    paths: list[str],
    homogenize: bool = True,
    progress=None,
    cancel=None,
    max_dim: int | None = None,
    half_size: bool = False,
) -> np.ndarray:
    """Average and normalise flat frames into a master flat (float32)."""
    if not paths:
        return None  # type: ignore[return-value]
    flat = _average_frames(paths, progress=progress, cancel=cancel,
                           label="flat frames", max_dim=max_dim, half_size=half_size)
    flat = np.clip(flat, 1e-6, None)
    if homogenize:
        f0 = flat
        f1 = flat[:, ::-1, :]
        f2 = flat[::-1, :, :]
        f3 = flat[::-1, ::-1, :]
        flat = (f0 + f1 + f2 + f3) * 0.25
        sigma = max(1.0, min(flat.shape[:2]) * 0.0015)
        flat = gaussian_blur(flat, sigma)
    # normalise each channel independently so the flat does not tint the result
    for c in range(flat.shape[2]):
        med = float(np.median(flat[..., c]))
        if med <= 1e-8:
            raise CalibrationError("A flat frame appears to be completely black.")
        flat[..., c] /= med
    return flat.astype(np.float32)


def apply_calibration(
    arr: np.ndarray,
    dark: np.ndarray | None,
    flat: np.ndarray | None,
    dark_scale: float = 1.0,
) -> np.ndarray:
    """Apply dark subtraction and flat division to a uint16 RGB frame."""
    if dark is None and flat is None:
        return arr
    x = to_float(arr).astype(np.float32)
    if dark is not None:
        d = dark * float(dark_scale)
        if d.shape != x.shape:
            raise CalibrationError(
                "Dark frames do not match the star image resolution."
            )
        x -= d
    if flat is not None:
        if flat.shape != x.shape:
            raise CalibrationError(
                "Flat frames do not match the star image resolution."
            )
        x /= np.maximum(flat, 0.05)
    x = np.clip(x, 0.0, 1.0)
    return np.clip(x * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
