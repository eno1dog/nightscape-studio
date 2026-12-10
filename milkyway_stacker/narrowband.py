"""Narrowband channel combination (HOO, SHO, HSO).

Deep-sky imagers shoot the same field through several filters and combine the
masters into one colour image.  The two things that make that non-trivial are
registration (a filter wheel moves the sensor by a few pixels, and refocusing
changes the focal length slightly) and channel balance (Hα is often several
times stronger than SII, so an unnormalised combination is red with no
structure in the other channels).

This module aligns the channels with the same star matcher the stacker uses,
levels each channel's sky to a common value, and maps the filters onto RGB.
Everything stays scene-linear: the develop pipeline applies the stretch later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .align import estimate_alignment
from .imageops import luma, to_float, to_u16
from .stars import detect_stars


class CombineError(ValueError):
    """A channel set cannot be combined (missing channel, unreadable data)."""


@dataclass(frozen=True)
class Palette:
    key: str
    name: str
    #: Which filter feeds red, green and blue.
    channels: tuple[str, str, str]
    summary: str
    required: tuple[str, ...] = ("ha", "o3")


PALETTES: dict[str, Palette] = {
    "hoo": Palette(
        "hoo", "HOO",
        ("ha", "o3", "o3"),
        "Hα in red, OIII in green and blue. The classic two-filter palette.",
        ("ha", "o3"),
    ),
    "sho": Palette(
        "sho", "SHO (Hubble)",
        ("sii", "ha", "o3"),
        "SII in red, Hα in green, OIII in blue. The Hubble palette.",
        ("ha", "o3", "sii"),
    ),
    "hso": Palette(
        "hso", "HSO",
        ("ha", "sii", "o3"),
        "Hα in red, SII in green, OIII in blue. A warmer Hubble variant.",
        ("ha", "o3", "sii"),
    ),
}

CHANNEL_NAMES = {"ha": "Hα", "o3": "OIII", "sii": "SII"}


@dataclass
class CombineInfo:
    palette: str = ""
    gains: dict[str, float] = field(default_factory=dict)
    rms: dict[str, float] = field(default_factory=dict)
    aligned: dict[str, bool] = field(default_factory=dict)
    sky: dict[str, float] = field(default_factory=dict)
    shape: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict:
        return {
            "palette": self.palette,
            "gains": {k: round(v, 4) for k, v in self.gains.items()},
            "rms": {k: round(v, 3) for k, v in self.rms.items()},
            "aligned": dict(self.aligned),
            "sky": {k: round(v, 6) for k, v in self.sky.items()},
            "shape": list(self.shape),
        }


def _rgb(arr: np.ndarray) -> np.ndarray:
    """Any channel master as a contiguous float32 RGB image in 0..1."""
    out = np.asarray(arr)
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=2)
    elif out.ndim == 3 and out.shape[2] == 1:
        out = np.repeat(out, 3, axis=2)
    elif out.ndim == 3 and out.shape[2] >= 3:
        out = out[..., :3]
    else:
        raise CombineError("A channel must be a 2-D or RGB image.")
    return np.ascontiguousarray(to_float(out), dtype=np.float32)


def _fit_shape(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Centre-crop or zero-pad a channel so it matches the reference."""
    h, w = shape
    ch, cw = arr.shape[:2]
    out = np.zeros((h, w, 3), np.float32)
    y0 = max(0, (ch - h) // 2)
    x0 = max(0, (cw - w) // 2)
    sy = max(0, (h - ch) // 2)
    sx = max(0, (w - cw) // 2)
    hh = min(h, ch)
    ww = min(w, cw)
    out[sy:sy + hh, sx:sx + ww] = arr[y0:y0 + hh, x0:x0 + ww]
    return out


def _align_channel(
    ref: np.ndarray,
    channel: np.ndarray,
    name: str,
    info: CombineInfo,
    log,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Warp ``channel`` onto ``ref`` and return it plus its valid mask."""
    if channel.shape[:2] == ref.shape[:2]:
        same_shape = True
    else:
        same_shape = False

    ref_stars = detect_stars(ref, mask=None, max_stars=400)
    stars = detect_stars(channel, mask=None, max_stars=400)
    enough = (ref_stars is not None and len(ref_stars) >= 6
              and stars is not None and len(stars) >= 6)
    if not enough:
        if same_shape:
            if log is not None:
                log(f"{CHANNEL_NAMES.get(name, name)}: too few matching stars "
                    "to solve; using the channel as shot.")
            info.aligned[name] = False
            return channel, None
        if log is not None:
            log(f"{CHANNEL_NAMES.get(name, name)}: too few stars to align and "
                "the frame size differs; centring it instead.")
        info.aligned[name] = False
        return _fit_shape(channel, ref.shape[:2]), None

    al = estimate_alignment(
        ref_stars, stars, ref.shape[:2], channel.shape[:2], mode="off")
    info.rms[name] = float(al.rms)
    if not al.success or (al.rms and al.rms > 4.0):
        if log is not None:
            log(f"{CHANNEL_NAMES.get(name, name)}: star fit was weak "
                f"({al.note or 'large residual'}); using it as shot.")
        info.aligned[name] = False
        return _fit_shape(channel, ref.shape[:2]), None

    # Reuse the stacker's 16-bit warp: it is the fastest path for a whole
    # frame, and 16 bits are more than enough for a channel master.
    from .stack import _warp_frame_u16

    warped, valid = _warp_frame_u16(to_u16(channel), al)
    out = warped.astype(np.float32) * (1.0 / 65535.0)
    del warped
    mask = None if valid is None else valid > 0
    info.aligned[name] = True
    if log is not None:
        log(f"{CHANNEL_NAMES.get(name, name)}: aligned to the reference "
            f"({al.inliers} stars, RMS {al.rms:.2f} px).")
    return out, mask


def _sky_level(channel: np.ndarray, mask: np.ndarray | None) -> float:
    vals = luma(channel)
    if mask is not None:
        vals = vals[mask]
    if vals.size == 0:
        return 0.0
    return float(np.median(vals[:: max(1, vals.size // 400000)]))


def combine_narrowband(
    ha: np.ndarray,
    o3: np.ndarray | None = None,
    sii: np.ndarray | None = None,
    palette: str = "hoo",
    normalize: bool = True,
    align: bool = True,
    log=None,
) -> tuple[np.ndarray, CombineInfo]:
    """Combine narrowband masters into a linear RGB image.

    ``ha`` is the reference channel.  Missing channels raise
    :class:`CombineError` when the selected palette needs them.  With
    ``normalize`` each channel's sky median is scaled to the median of the
    channel skies, so the background is neutral and a weak SII channel still
    shows structure.  ``align`` runs star matching; turn it off when the
    channels were already registered.
    """
    key = str(palette or "hoo").lower()
    if key not in PALETTES:
        raise CombineError(
            f"Unknown palette '{palette}'. Choose "
            + ", ".join(sorted(PALETTES)) + ".")
    spec = PALETTES[key]
    supplied = {"ha": ha, "o3": o3, "sii": sii}
    missing = [c for c in spec.required if supplied.get(c) is None]
    if missing:
        names = ", ".join(CHANNEL_NAMES.get(c, c) for c in missing)
        raise CombineError(f"{spec.name} needs the {names} channel(s).")

    ref = _rgb(ha)
    channels: dict[str, np.ndarray] = {"ha": ref}
    masks: dict[str, np.ndarray | None] = {"ha": None}
    info = CombineInfo(palette=spec.key, shape=tuple(ref.shape[:2]))

    for name in ("o3", "sii"):
        if name not in spec.channels:
            # HOO ignores SII even if a path was supplied; do not log a gain
            # for a channel that does not reach the output.
            continue
        arr = supplied.get(name)
        if arr is None:
            continue
        chan = _rgb(arr)
        if align:
            chan, mask = _align_channel(ref, chan, name, info, log)
        else:
            chan = _fit_shape(chan, ref.shape[:2])
            mask = None
            info.aligned[name] = False
        channels[name] = chan
        masks[name] = mask

    sky = {name: _sky_level(chan, masks[name])
           for name, chan in channels.items()}
    if normalize:
        # Hα is the reference channel, so leave its level alone and lift or
        # lower the others to match its sky.  Faint SII is the channel that
        # usually needs the largest correction.
        target = sky.get("ha", 0.0)
        if target <= 1e-7:
            usable = [v for v in sky.values() if v > 1e-7]
            target = float(np.median(usable)) if usable else 1.0
        for name, chan in channels.items():
            level = sky.get(name, 0.0)
            gain = target / level if level > 1e-7 else 1.0
            gain = float(np.clip(gain, 1.0 / 16.0, 16.0))
            info.gains[name] = gain
            if abs(gain - 1.0) > 1e-4:
                channels[name] = chan * gain
        # A warped channel's black border is not sky; filling it with the
        # normalised sky keeps the edge neutral instead of a black fringe.
        for name, mask in masks.items():
            if mask is not None and not mask.all():
                fill = float(target)
                channels[name][~mask] = fill

    info.sky = sky
    if log is not None and info.gains:
        parts = ", ".join(
            f"{CHANNEL_NAMES.get(k, k)} ×{v:.2f}"
            for k, v in info.gains.items() if abs(v - 1.0) > 1e-3)
        if parts:
            log("Channel balance: " + parts + ".")

    planes = [luma(channels[c]) for c in spec.channels]
    rgb = np.stack(planes, axis=2)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32), info


def preview_of(img: np.ndarray, max_dim: int = 1500) -> np.ndarray:
    """Fit a combined image into the preview size used by the stacker."""
    from .imageops import resize_to_max
    small, _ = resize_to_max(img, max_dim, area=True)
    return small
