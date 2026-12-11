"""Local sky-background normalisation across frames.

A twilight gradient, moonlit sky or changing transparency leaves each frame
with a slightly different background surface.  Sigma clipping then treats that
surface as signal, so the stack keeps a broad gradient and, when frames are
stitched, shows a seam between panels.

The correction is measured on a coarse grid in the reference frame's aligned
coordinates:

* the reference and the aligned frame are reduced to ~1000 px, which makes the
  grid cheap and averages most star noise away;
* each tile measures the median sky level, which ignores stars (they cover
  only a few percent of a tile) and, for a linear gradient, is unbiased in
  space; the 80th percentile is used only to reject a tile that is mostly
  nebula or a bright star cluster;
* tiles with too little sky, saturated pixels or a very steep surface are
  rejected, then a MAD test drops outlier tiles and the remaining grid is
  smoothed;
* the correction is clamped so a bad tile cannot become a visible patch.

The correction is deliberately additive: it matches the dark-sky level tile by
tile and leaves everything above that level alone.  A multiplicative (gain)
model was tried and dropped -- with real star fields the percentile spread is
dominated by stars and noise, so the fitted gain collapsed onto its clamp and
dimmed the frames' faint stars.  Additive matching removes the gradient and the
seam without touching star or nebula flux above the background.

The correction is applied band by band while stacking, never to the source
arrays, and the sky mask feathers it out of a frozen foreground.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .align import warp_tile
from .imageops import luma, resize, to_float

try:
    import cv2
except Exception:  # pragma: no cover - OpenCV is a normal dependency
    cv2 = None

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

GRID = (16, 12)
MAX_DIM = 1000
MIN_COVERAGE = 0.20
MAX_SPREAD_RATIO = 4.0
MAX_OFFSET = 0.03       # 3% of full scale, in linear 0..1 units
MIN_TILES = 8
SATURATED = 0.98
SMOOTH_SIGMA = 1.0      # blurs the dark level before tiling; see _dark_level


@dataclass
class Correction:
    """A smooth additive background map in the reference frame's coordinates."""

    offset: np.ndarray      # (grid_h, grid_w), float32, 0..1 units

    @property
    def median_offset(self) -> float:
        return float(np.median(self.offset)) if self.offset.size else 0.0

    @property
    def span(self) -> float:
        """Peak-to-peak correction, as a fraction of full scale."""
        if not self.offset.size:
            return 0.0
        return float(self.offset.max() - self.offset.min())


def _check_cancel(cancel: CancelFn | None):
    if cancel is not None and cancel():
        raise InterruptedError("Normalising cancelled.")


def _dark_level(luma_image: np.ndarray) -> np.ndarray:
    """Blur before tiling so resampling does not bias the dark level.

    Warping a frame to the reference grid resamples it with bilinear
    interpolation, which smooths faint pixel-to-pixel noise and raises the 20th
    percentile by a few percent of the sky level.  Comparing an interpolated
    frame against an untouched reference would therefore darken every frame.
    Blurring both sides with the same kernel makes that difference negligible.
    """
    if cv2 is not None:
        return cv2.GaussianBlur(
            np.asarray(luma_image, np.float32), (0, 0),
            sigmaX=SMOOTH_SIGMA, sigmaY=SMOOTH_SIGMA,
            borderType=cv2.BORDER_REPLICATE)
    # Small box average, enough to suppress the interpolation bias.
    img = np.asarray(luma_image, np.float32)
    padded = np.pad(img, 1, mode="edge")
    return (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
        + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    ) / 9.0


def _tile_percentiles(
    image: np.ndarray,
    valid: np.ndarray,
    grid: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (level, p80) for every tile, NaN where the tile is not sky.

    The level is the tile median: a star occupies a few percent of a tile at
    most, so the median is the background, and unlike a low percentile it is
    not offset from the tile centre when the background is a linear ramp.
    """
    gh, gw = grid
    h, w = image.shape[:2]
    p20 = np.full((gh, gw), np.nan, np.float32)
    p80 = np.full((gh, gw), np.nan, np.float32)
    for gy in range(gh):
        y0 = int(round(gy * h / gh))
        y1 = int(round((gy + 1) * h / gh))
        if y1 <= y0:
            continue
        for gx in range(gw):
            x0 = int(round(gx * w / gw))
            x1 = int(round((gx + 1) * w / gw))
            if x1 <= x0:
                continue
            mask = valid[y0:y1, x0:x1]
            if float(mask.mean()) < MIN_COVERAGE:
                continue
            values = image[y0:y1, x0:x1][mask]
            if values.size < 64:
                continue
            if (np.count_nonzero(values >= SATURATED)
                    > 0.05 * values.size):
                continue
            lo, hi = np.percentile(values, (50.0, 80.0))
            if not np.isfinite(lo) or not np.isfinite(hi):
                continue
            if lo <= 1e-5 or hi <= lo:
                continue
            if hi / lo > MAX_SPREAD_RATIO:
                continue
            p20[gy, gx] = lo
            p80[gy, gx] = hi
    return p20, p80


def _fill_from_neighbours(
    values: np.ndarray,
    usable: np.ndarray,
    fallback: float,
) -> np.ndarray:
    """Fill rejected tiles by diffusing in the known neighbours.

    A rejected tile filled with the global median would leave a step that the
    light smoothing cannot hide.  Diffusing from the four neighbours instead
    extrapolates the surrounding surface, so a bright nebula tile that was
    rejected does not dent the correction.
    """
    out = np.where(usable, values, np.float32(fallback)).astype(np.float32,
                                                                copy=True)
    known = usable.copy()
    gh, gw = known.shape
    for _ in range(gh + gw):
        if bool(known.all()):
            break
        pv = np.pad(np.where(known, out, 0.0), 1, mode="constant")
        pk = np.pad(known.astype(np.float32), 1, mode="constant")
        total = (pv[:-2, 1:-1] + pv[2:, 1:-1]
                 + pv[1:-1, :-2] + pv[1:-1, 2:])
        count = (pk[:-2, 1:-1] + pk[2:, 1:-1]
                 + pk[1:-1, :-2] + pk[1:-1, 2:])
        new = (~known) & (count > 0)
        out[new] = total[new] / count[new]
        known |= new
    return out


def _fill_and_smooth(
    values: np.ndarray,
    usable: np.ndarray,
    fill: float,
    sigma: float = 0.3,
) -> np.ndarray:
    """Fill rejected tiles, then gently smooth the coarse grid."""
    out = _fill_from_neighbours(values, usable, fill)
    if cv2 is not None:
        out = cv2.GaussianBlur(
            out, (0, 0), sigmaX=sigma, sigmaY=sigma,
            borderType=cv2.BORDER_REPLICATE)
    else:  # pragma: no cover - OpenCV is a normal dependency
        # A small box average keeps the map smooth without SciPy.
        padded = np.pad(out, 1, mode="edge")
        out = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
            + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        ) / 9.0
    return out.astype(np.float32, copy=False)


def fit_corrections(
    arrays: list[np.ndarray],
    transforms: list,
    alpha: np.ndarray | None,
    base: int,
    max_dim: int = MAX_DIM,
    grid: tuple[int, int] = GRID,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    indices: list[int] | None = None,
) -> list[Correction | None]:
    """Fit one background correction per frame against ``base``.

    ``transforms[i]`` maps reference (base) pixels to frame ``i`` pixels, the
    same convention used by the stacker.  The returned list has one entry per
    frame; the reference frame and frames without enough sky are ``None``.
    ``indices`` limits the work to frames that passed alignment.
    """
    n = len(arrays)
    out: list[Correction | None] = [None] * n
    if n < 2 or base < 0 or base >= n:
        return out
    todo = sorted({int(i) for i in (indices if indices is not None
                                    else range(n))
                   if 0 <= int(i) < n and int(i) != base})
    if not todo:
        return out

    h, w = arrays[0].shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    sw = max(2, int(round(w * scale)))
    sh = max(2, int(round(h * scale)))
    small_scale = sw / float(w)
    alpha_small = np.ones((sh, sw), np.float32)
    if alpha is not None:
        alpha_small = resize(np.asarray(alpha, np.float32), sw, sh)

    def _small(frame: np.ndarray) -> np.ndarray:
        if frame.shape[1] == sw and frame.shape[0] == sh:
            return frame
        return resize(frame, sw, sh, area=True)

    base_small = _small(arrays[base])
    base_luma = _dark_level(luma(to_float(base_small)))
    base_valid = alpha_small > 0.5
    ref20, ref80 = _tile_percentiles(base_luma, base_valid, grid)
    ref_num = ref80 - ref20
    if int(np.count_nonzero(np.isfinite(ref_num) & (ref_num > 1e-4))) < MIN_TILES:
        return out

    done = 0
    total = max(1, len(todo))
    for i in todo:
        _check_cancel(cancel)
        done += 1
        try:
            warped, ok = warp_tile(
                _small(arrays[i]), transforms[i].scaled(small_scale),
                0, 0, sw, sh,
            )
            frame_luma = _dark_level(luma(warped))
            valid = ok & base_valid
            p20, p80 = _tile_percentiles(frame_luma, valid, grid)
        except Exception:
            if progress is not None:
                progress(done / total, "Normalising sky background")
            continue

        span = p80 - p20
        usable = (
            np.isfinite(span) & np.isfinite(ref20)
            & (span > 1e-4) & (ref_num > 1e-4)
        )
        offset = np.zeros_like(p20, dtype=np.float32)
        if int(np.count_nonzero(usable)) >= MIN_TILES:
            offset[usable] = ref20[usable] - p20[usable]
            sample = offset[usable]
            med = float(np.median(sample))
            mad = float(np.median(np.abs(sample - med)))
            if mad > 1e-6:
                usable &= np.abs(offset - med) <= 3.0 * 1.4826 * mad
        if int(np.count_nonzero(usable)) >= MIN_TILES:
            offset_map = _fill_and_smooth(
                offset, usable, float(np.median(offset[usable])))
            np.clip(offset_map, -MAX_OFFSET, MAX_OFFSET, out=offset_map)
            out[i] = Correction(offset=offset_map)
        if progress is not None:
            progress(done / total,
                     f"Normalising sky background · frame {done}/{total}")

    return out
