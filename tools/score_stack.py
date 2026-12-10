"""Objective quality metrics for a stacked image.

Measures the things that distinguish a good nightscape stack from a bad one:

* registration sharpness: star FWHM in the centre and in the four corners
* star roundness: elongation (major/minor axis) per star
* background noise: robust sigma of the high-pass sky background
* satellite/aircraft residue: long thin bright components

Usage:
    PYTHONPATH=. .venv/bin/python tools/score_stack.py \
        --image _runs/bench/new_core/stack_linear.tif \
        --out _runs/bench/new_core/score.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

import tifffile


def load_linear(path: str) -> np.ndarray:
    arr = tifffile.imread(path)
    if arr.dtype == np.uint16:
        arr = arr.astype(np.float32) * (1.0 / 65535.0)
    else:
        arr = arr.astype(np.float32)
        peak = float(np.nanmax(arr)) if arr.size else 0.0
        if peak > 1.001:
            arr /= 65535.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    return np.nan_to_num(arr[..., :3], nan=0.0, posinf=1.0, neginf=0.0)


def luma(img: np.ndarray) -> np.ndarray:
    return (0.2126 * img[..., 0] + 0.7152 * img[..., 1]
            + 0.0722 * img[..., 2]).astype(np.float32)


def _robust_sigma(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return 1.4826 * mad


def star_metrics(lum: np.ndarray, region: str) -> dict:
    """FWHM and elongation for stars in one crop, in pixels."""
    h, w = lum.shape
    if h < 64 or w < 64:
        return {"region": region, "stars": 0}
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 3.0)
    sigma = _robust_sigma(hp)
    if sigma <= 0:
        sigma = 1e-5
    mask = (hp > 8.0 * sigma).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    yy, xx = np.mgrid[0:h, 0:w]
    fwhms, elongs, fluxes = [], [], []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 5 or area > 2000:
            continue
        sel = labels == i
        weights = np.clip(hp[sel], 0.0, None).astype(np.float64)
        total = float(weights.sum())
        if total <= 0:
            continue
        ys = yy[sel].astype(np.float64)
        xs = xx[sel].astype(np.float64)
        cy = float((weights * ys).sum() / total)
        cx = float((weights * xs).sum() / total)
        dy = ys - cy
        dx = xs - cx
        myy = float((weights * dy * dy).sum() / total)
        mxx = float((weights * dx * dx).sum() / total)
        mxy = float((weights * dx * dy).sum() / total)
        tr = mxx + myy
        det = mxx * myy - mxy * mxy
        disc = max(0.0, tr * tr / 4.0 - det)
        root = math.sqrt(disc)
        l1 = tr / 2.0 + root
        l2 = max(1e-9, tr / 2.0 - root)
        fwhms.append(2.355 * math.sqrt(max(l2, 1e-9)))
        elongs.append(math.sqrt(max(l1 / l2, 1.0)))
        fluxes.append(total)
    if not fwhms:
        return {"region": region, "stars": 0}
    return {
        "region": region,
        "stars": len(fwhms),
        "fwhm_median": round(float(np.median(fwhms)), 3),
        "fwhm_p90": round(float(np.percentile(fwhms, 90)), 3),
        "elongation_median": round(float(np.median(elongs)), 3),
        "elongation_p90": round(float(np.percentile(elongs, 90)), 3),
        "flux_median": round(float(np.median(fluxes)), 5),
    }


def load_mask(path: str, shape: tuple[int, int]) -> np.ndarray | None:
    """Load a saved sky mask (TIFF) resampled to ``shape``."""
    try:
        arr = tifffile.imread(path)
    except Exception:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint16:
        arr = arr.astype(np.float32) * (1.0 / 65535.0)
    elif arr.dtype == np.uint8:
        arr = arr.astype(np.float32) * (1.0 / 255.0)
    else:
        arr = arr.astype(np.float32)
    if arr.shape != shape:
        if cv2 is None:
            return None
        arr = cv2.resize(arr, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return np.clip(arr, 0.0, 1.0)


def streak_metric(lum: np.ndarray, sky: np.ndarray | None = None) -> dict:
    """Count long, thin bright components (satellites, aircraft).

    ``sky`` (1 = sky) is optional; when given, a component only counts if it
    lies almost entirely inside the sky, so lit tree branches and rim light on
    the foreground cannot masquerade as satellite trails.
    """
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 2.0)
    sigma = _robust_sigma(hp)
    if sigma <= 0:
        return {"long_streaks": 0, "longest": 0.0}
    mask = (hp > 10.0 * sigma).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    longest = 0.0
    count = 0
    for i in range(1, n):
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        hgt = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        length = math.hypot(w, hgt)
        width = area / max(length, 1.0)
        if length < 200 or width > 6.0:
            continue
        if sky is not None:
            x0, y0 = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            piece = labels[y0:y0 + hgt, x0:x0 + w] == i
            share = float((sky[y0:y0 + hgt, x0:x0 + w][piece] > 0.5).mean())
            if share < 0.9:
                continue
        count += 1
        longest = max(longest, length)
    return {"long_streaks": count, "longest": round(longest, 1)}


def background_sigma(img: np.ndarray) -> float:
    """Robust high-frequency sigma in the upper (sky) half, in ADU 0-65535."""
    h = img.shape[0]
    sky = img[: int(h * 0.55)]
    step = max(1, max(sky.shape[:2]) // 1600)
    small = sky[::step, ::step]
    lum = luma(small)
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 1.6)
    med = float(np.median(hp))
    mad = float(np.median(np.abs(hp - med)))
    return float(1.4826 * mad * 65535.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--size", type=int, default=1200)
    ap.add_argument("--sky-top", type=float, default=0.55,
                    help="fraction of height treated as sky")
    ap.add_argument("--mask", default="",
                    help="optional sky mask TIFF used to reject foreground streaks")
    args = ap.parse_args()
    if cv2 is None:
        print("opencv required", file=sys.stderr)
        return 2

    img = load_linear(args.image)
    h, w = img.shape[:2]
    lum = luma(img)
    size = min(args.size, h, w)
    regions = []
    corners = {
        "top-left": (0, 0),
        "top-right": (0, w - size),
        "bottom-left": (h - size, 0),
        "bottom-right": (h - size, w - size),
    }
    # Bottom corners are usually foreground; measure them but label clearly.
    regions.append(star_metrics(
        lum[(h - size) // 2:(h + size) // 2, (w - size) // 2:(w + size) // 2],
        "centre"))
    for name, (y0, x0) in corners.items():
        regions.append(star_metrics(lum[y0:y0 + size, x0:x0 + size], name))

    sky = None
    if args.mask and os.path.exists(args.mask):
        sky = load_mask(args.mask, (h, w))

    report = {
        "image": os.path.abspath(args.image),
        "shape": [int(h), int(w)],
        "background_sigma_adu": round(background_sigma(img), 3),
        "regions": regions,
        # Satellites and aircraft streak across the sky; thin *lit* branches and
        # rim light on foreground trees also look like long thin components at
        # full resolution, so only scan the sky half of the frame and skip
        # components that sit on the foreground mask.
        "streaks": streak_metric(
            lum[: int(h * args.sky_top)],
            None if sky is None else sky[: int(h * args.sky_top)],
        ),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
