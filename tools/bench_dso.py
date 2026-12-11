"""Benchmark runner for calibrated deep-sky (FITS) sequences.

Unlike ``bench_core.py`` this expects a scientific sequence: 16-bit FITS lights
plus optional bias, dark and flat folders, with a WCS header on each light.
It stacks at native resolution unless ``--preview-dim`` is given, writes a
scene-linear float32 master (carrying the base frame's plate solution), renders
a developed proof and dumps every numeric statistic it can measure.

Usage:
    PYTHONPATH=. .venv/bin/python tools/bench_dso.py \
        --src _runs/data/bath_m51/red --darks _runs/data/bath_m51/darks \
        --bias _runs/data/bath_m51/bias --out _runs/bench/m51
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from milkyway_stacker.config import StackSettings  # noqa: E402
from milkyway_stacker.develop import preset_settings, render_develop  # noqa: E402
from milkyway_stacker.export import save_image  # noqa: E402
from milkyway_stacker.fitsio import read_header, write_fits  # noqa: E402
from milkyway_stacker.mask import SkyMask  # noqa: E402
from milkyway_stacker.pipeline import StackJob, run_job  # noqa: E402

FITS_EXT = (".fits", ".fit", ".fts")


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def collect(folder: str) -> list[str]:
    if not folder:
        return []
    files = [
        path for path in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
        if os.path.isfile(path) and path.lower().endswith(FITS_EXT)
    ]
    return sorted(files)


def describe(image: np.ndarray) -> dict:
    """Numeric summary of the linear master; no image is ever inspected."""
    lum = image.mean(axis=2) if image.ndim == 3 else image
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med))) * 1.4826
    p999 = float(np.percentile(lum, 99.9))
    return {
        "median": round(med, 5),
        "background_sigma": round(mad, 6),
        "p99_9": round(p999, 5),
        "snr_peak": round(p999 / mad, 1) if mad > 0 else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder of light frames")
    ap.add_argument("--darks", default="")
    ap.add_argument("--bias", default="")
    ap.add_argument("--flats", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="select",
                    choices=["select", "freeze", "accumulate"])
    ap.add_argument("--preset", default="Deep Sky")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preview-dim", type=int, default=0,
                    help="longest side for a fast preview run (0 = native)")
    ap.add_argument("--no-wcs", action="store_true")
    ap.add_argument("--weight", action="store_true",
                    help="inverse-variance weights from each frame's sky noise")
    ap.add_argument("--no-develop", action="store_true")
    ap.add_argument("--develop-max-dim", type=int, default=1800)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    lights = collect(args.src)
    if args.limit:
        lights = lights[: args.limit]
    if not lights:
        print(f"no FITS frames in {args.src}", file=sys.stderr)
        return 2

    settings = StackSettings(
        mode="stars",                   # deep sky, not a nightscape ("milky")
        method=args.method,
        wcs_align=not args.no_wcs,
        frame_weight=args.weight,
        # A calibrated deep-sky frame has no horizon: never run the nightscape
        # sky/foreground segmentation on it.
        auto_segment=False,
    )
    log_path = os.path.join(args.out, "run.log")

    def stamp(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(log_path, "a") as handle:
            handle.write(line + "\n")

    stamp(
        f"dso: {len(lights)} lights, method={args.method}, "
        f"wcs={'off' if args.no_wcs else 'on'}, "
        f"weight={'on' if args.weight else 'off'}, "
        f"preview={args.preview_dim or 0}, peak so far {peak_rss_mb():.0f} MB"
    )

    started = time.time()
    job = StackJob(
        star_paths=lights,
        dark_paths=collect(args.darks),
        bias_paths=collect(args.bias),
        flat_paths=collect(args.flats),
        base_index=len(lights) // 2,
        settings=settings,
        mask=SkyMask(),
        preview=bool(args.preview_dim),
        preview_max_dim=args.preview_dim or 1500,
        keep_image=True,
    )
    result = run_job(job, log=lambda m: stamp("   " + m))
    elapsed = time.time() - started

    master_path = os.path.join(args.out, "stack_linear.fits")
    # ``result.image`` is the enhanced, tone-mapped finish.  The scene-linear
    # master (and every statistic derived from it) must come from
    # ``result.linear_image``, the stack before HDR / auto-brightness.
    master = result.linear_image
    if master is None:
        master = result.image
    base_name = os.path.basename(str(result.stats.get("base", "")))
    base_path = next(
        (p for p in lights if os.path.basename(p) == base_name), lights[0])
    try:
        header = read_header(base_path)
    except Exception:  # a broken header must not lose the stack
        header = {}
    header = dict(header)
    header["HISTORY"] = [
        f"Nightscape Studio stack of {result.stats.get('frames_used', 0)} frames",
        "Aligned to this frame's pixel grid; WCS is the base solution",
    ]
    write_fits(master_path, master, header=header)
    stamp(f"dso: master -> {master_path}")

    summary = {
        "frames": len(lights),
        "frames_used": int(result.stats.get("frames_used", 0)),
        "wcs_frames": int(result.stats.get("wcs_frames", 0)),
        "mode": settings.mode,
        "method": args.method,
        "seconds": round(elapsed, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "image_shape": list(master.shape),
        "master": master_path,
        "stats": {
            key: value for key, value in result.stats.items()
            if isinstance(value, (int, float, str, bool))
        },
        "linear": describe(master),
    }
    with open(os.path.join(args.out, "bench.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    stamp(
        f"dso: {summary['frames_used']}/{summary['frames']} frames, "
        f"{summary['seconds']} s, {summary['peak_rss_mb'] / 1000:.2f} GB peak, "
        f"median {summary['linear']['median']}, "
        f"sigma {summary['linear']['background_sigma']}"
    )

    if not args.no_develop:
        preset = preset_settings(args.preset)
        started_dev = time.time()
        shown = render_develop(
            master, preset, sky_alpha=result.sky_alpha,
            max_dim=(args.develop_max_dim or None))
        stem = os.path.join(args.out, "develop")
        save_image(shown, stem + "_full.jpg", "jpeg", 95)
        save_image(shown, stem + "_web.jpg", "jpeg", 90, resize_percent=50)
        save_image(shown, stem + "_master.tif", "tiff", 95)
        stamp(f"dso: developed {shown.shape} in "
              f"{time.time() - started_dev:.1f} s -> {stem}_full.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
