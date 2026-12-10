"""Develop a saved linear master into review / deliverable images.

Usage:
    PYTHONPATH=. .venv/bin/python tools/render_master.py \
        --master "program test/outputs/stars/core/stack_linear.tif" \
        --src "program test/core test input" \
        --preset "Milky Way" --out-dir "program test/outputs/stars/core" \
        --max-dim 0
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.config import DevelopSettings  # noqa: E402
from milkyway_stacker.develop import preset_settings, render_develop  # noqa: E402
from milkyway_stacker.export import save_image  # noqa: E402
from milkyway_stacker.mask import SkyMask  # noqa: E402
from milkyway_stacker.rawio import decode_image  # noqa: E402
from milkyway_stacker.segmentation import auto_sky_alpha  # noqa: E402


def load_master(path: str) -> np.ndarray:
    img = tifffile.imread(path)
    if img.dtype == np.uint16:
        img = img.astype(np.float32) * (1.0 / 65535.0)
    else:
        img = img.astype(np.float32)
        peak = float(np.nanmax(img)) if img.size else 0.0
        if peak > 1.001:
            img /= 65535.0
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    return np.clip(img[..., :3], 0.0, 1.0)


def sky_mask_from_source(src: str, count: int = 9) -> np.ndarray | None:
    files = sorted(glob.glob(os.path.join(src, "*.jpg")))
    if not files:
        files = sorted(glob.glob(os.path.join(src, "*.JPG")))
    if not files:
        return None
    if len(files) > count:
        idx = np.linspace(0, len(files) - 1, count).round().astype(int)
        files = [files[i] for i in idx]
    arrays = []
    for path in files:
        arr, _ = decode_image(path, max_dim=1400)
        arrays.append(arr)
    alpha = auto_sky_alpha(arrays, SkyMask())
    if float(alpha.mean()) > 0.999:
        return None
    return alpha


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--src", default="", help="folder used to rebuild the sky mask")
    ap.add_argument("--preset", default="Milky Way")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--name", default="develop_full")
    ap.add_argument("--max-dim", type=int, default=0,
                    help="0 keeps full resolution")
    ap.add_argument("--deconvolve", type=int, default=0,
                    help="Richardson-Lucy iterations (0 = off)")
    ap.add_argument("--deconvolve-sigma", type=float, default=1.2,
                    help="PSF radius in master pixels")
    ap.add_argument("--no-flags", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.master))
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    img = load_master(args.master)
    alpha = None
    saved_alpha = os.path.join(out_dir, "sky_alpha.tif")
    if os.path.exists(saved_alpha):
        alpha = tifffile.imread(saved_alpha).astype(np.float32) / 65535.0
    elif args.src:
        alpha = sky_mask_from_source(args.src)
    dev: DevelopSettings = preset_settings(args.preset)
    if args.deconvolve > 0:
        dev.deconvolve = int(args.deconvolve)
        dev.deconvolve_sigma = float(args.deconvolve_sigma)
        if args.max_dim:
            # A PSF radius is in master pixels; a downscaled render needs a
            # proportionally smaller one.
            dev.deconvolve_sigma *= min(
                1.0, float(args.max_dim) / max(1, max(img.shape[:2])))
    kwargs = {}
    if not args.no_flags:
        kwargs = dict(
            background=dev.background, neutralize=dev.neutralize,
            scnr=dev.scnr, repair_cores=dev.repair_cores)
    shown = render_develop(
        img, dev, sky_alpha=alpha, max_dim=(args.max_dim or None), **kwargs)

    stem = os.path.join(out_dir, args.name)
    save_image(shown, stem + ".jpg", "jpeg", 95)
    save_image(shown, stem + "_web.jpg", "jpeg", 90, resize_percent=50)
    save_image(shown, stem + ".tif", "tiff", 95)
    if alpha is not None:
        tifffile.imwrite(
            os.path.join(out_dir, "sky_alpha.tif"),
            (np.clip(alpha, 0, 1) * 65535).astype(np.uint16),
            compression="zlib",
        )
    print(f"rendered {shown.shape} in {time.time() - t0:.1f}s -> {stem}.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
