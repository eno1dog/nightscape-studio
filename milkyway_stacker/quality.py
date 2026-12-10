"""Frame quality screening from star detections.

The expensive part of screening (star detection) already happens for alignment,
so the screen itself is nearly free.  Thin cloud is the case that star counts
miss: it can dim every star by 0.3-0.5 mag while the count and PSF look normal.
We therefore score matched-star *flux* as well as count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FrameQuality:
    index: int
    stars: int
    flux: float
    ratio: float
    status: str          # ok | warn | skip
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "stars": self.stars,
            "flux": round(self.flux, 4),
            "ratio": round(self.ratio, 4),
            "status": self.status,
            "reason": self.reason,
        }


def _frame_flux(stars: np.ndarray, count: int = 50) -> float:
    if stars is None or len(stars) == 0:
        return 0.0
    flux = np.asarray(stars[:, 2], np.float64)
    flux = flux[np.isfinite(flux)]
    if flux.size == 0:
        return 0.0
    flux = np.sort(flux)[::-1][:count]
    return float(np.median(flux))


def screen_detections(
    detections: list[np.ndarray],
    base: int,
    min_stars: int = 6,
    min_count_ratio: float = 0.5,
    warn_count_ratio: float = 0.75,
    min_flux_ratio: float = 0.65,
    warn_flux_ratio: float = 0.80,
) -> tuple[list[int], list[FrameQuality]]:
    """Return ``(usable_indices, all_scores)``.

    Frames are rejected when they have too few stars relative to the sequence or
    when their brightest-star flux has collapsed, which is the signature of thin
    cloud or heavy haze.  Everything else is kept, with a warning when it is
    marginal.

    ``min_stars`` is the absolute floor.  It used to be 20, which rejected a
    sparse deep-sky field wholesale even though the aligner only needs six
    stars; the sequence-relative ratio still catches a clouded nightscape.
    """
    n = len(detections)
    if n == 0:
        return [], []
    counts = np.array([0 if d is None else len(d) for d in detections], np.float64)
    fluxes = np.array([_frame_flux(d) for d in detections], np.float64)

    positive = counts[counts > 0]
    med_count = float(np.median(positive)) if positive.size else 0.0
    # Compare against the sequence, not one frame: a single hazy reference used
    # to hide (or invent) cloud for every other frame.
    nonzero = fluxes[fluxes > 0]
    ref_flux = float(np.median(nonzero)) if nonzero.size else 0.0

    usable: list[int] = []
    scores: list[FrameQuality] = []
    for i in range(n):
        count = int(counts[i])
        flux = float(fluxes[i])
        ratio = flux / ref_flux if ref_flux > 0 else 0.0
        status = "ok"
        reason = ""

        if count < min_stars:
            status, reason = "skip", f"only {count} stars detected"
        elif med_count and count < min_count_ratio * med_count:
            status = "skip"
            reason = (f"star count {count} is {count / med_count:.0%} "
                      "of the sequence median")
        elif ratio and ratio < min_flux_ratio:
            status = "skip"
            reason = (f"star flux {ratio:.2f}x the reference "
                      "(thin cloud or haze)")
        elif med_count and count < warn_count_ratio * med_count:
            status = "warn"
            reason = (f"star count {count} is {count / med_count:.0%} "
                      "of the sequence median")
        elif ratio and ratio < warn_flux_ratio:
            status = "warn"
            reason = f"star flux {ratio:.2f}x the reference"

        if status != "skip":
            usable.append(i)
        scores.append(FrameQuality(
            index=i, stars=count, flux=flux, ratio=ratio,
            status=status, reason=reason,
        ))
    return usable, scores


def summarize(scores: list[FrameQuality]) -> dict:
    skipped = [s for s in scores if s.status == "skip"]
    warned = [s for s in scores if s.status == "warn"]
    return {
        "checked": len(scores),
        "skipped": len(skipped),
        "warned": len(warned),
        "skipped_reasons": [s.reason for s in skipped][:20],
        "warned_reasons": [s.reason for s in warned][:20],
    }
