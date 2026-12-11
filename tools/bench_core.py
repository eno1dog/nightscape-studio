"""Benchmark runner for Nightscape Studio.

Runs a stack job on a folder of frames, records timing and peak memory, writes
a linear master, and renders a developed JPEG/TIFF for visual comparison.

Usage:
    PYTHONPATH=. .venv/bin/python tools/bench_core.py \
        --mode stars --method select --out "_runs/bench/new_core"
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
import tifffile

ROOT = os.environ.get(
    "NSP_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
sys.path.insert(0, ROOT)

from milkyway_stacker.config import StackSettings  # noqa: E402
from milkyway_stacker.develop import preset_settings, render_develop  # noqa: E402
from milkyway_stacker.export import save_image  # noqa: E402
from milkyway_stacker.mask import SkyMask  # noqa: E402
from milkyway_stacker.pipeline import StackJob, run_job  # noqa: E402

DEFAULT_SRC = os.environ.get(
    "NIGHTSCAPE_CORE_DIR",
    os.path.join(os.path.dirname(ROOT), "program test", "core test input"),
)


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _flat_stats(stats: dict) -> dict:
    flat: dict = {}
    for key, value in stats.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, (int, float, str, bool)):
                    flat[sub_key] = sub_value
        elif isinstance(value, (int, float, str, bool)):
            flat[key] = value
    return flat


def save_linear(image: np.ndarray, path: str) -> str:
    data = np.clip(image, 0.0, 1.0)
    if data.ndim == 2:
        data = np.repeat(data[..., None], 3, axis=2)
    data = (data[..., :3] * 65535.0 + 0.5).astype(np.uint16)
    tifffile.imwrite(
        path,
        np.ascontiguousarray(data),
        photometric="rgb",
        compression="zlib",
        resolution=(300, 300),
        description="Nightscape Studio linear stack (scene-referred, 16-bit)",
    )
    return path


def _score(args) -> None:
    """Run score_stack.py in-process against the finished master."""
    import importlib.util

    score_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "score_stack.py")
    spec = importlib.util.spec_from_file_location("score_stack", score_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = sys.argv
    score_args = [
        "score_stack", "--image", os.path.join(args.out, "stack_linear.tif"),
        "--out", os.path.join(args.out, "score.json"),
    ]
    mask_path = os.path.join(args.out, "sky_alpha.tif")
    if os.path.exists(mask_path):
        score_args += ["--mask", mask_path]
    sys.argv = score_args
    try:
        module.main()
    finally:
        sys.argv = argv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="stars", choices=["stars", "trails"])
    ap.add_argument("--method", default="select")
    ap.add_argument("--preset", default="",
                    help="develop preset (default: Milky Way for stars, "
                         "Star Trails for trails)")
    ap.add_argument("--frames", type=int, default=0,
                    help="use only every Nth frame (0 = all)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--review-dim", type=int, default=0,
                    help="fast review render at this longest side (implies --preview)")
    ap.add_argument("--align-model", default="")
    ap.add_argument("--trail-blend", default="lighten")
    ap.add_argument("--comet", action="store_true")
    ap.add_argument("--gap-fill", action="store_true")
    ap.add_argument("--detect-dim", type=int, default=0,
                    help="override settings.max_detect_dim (0 = default)")
    ap.add_argument("--no-develop", action="store_true")
    ap.add_argument("--develop-max-dim", type=int, default=1800,
                    help="downscale the developed proof (0 = full resolution)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.src, "*.jpg")))
    if not files:
        files = sorted(glob.glob(os.path.join(args.src, "*.JPG")))
    if not files:
        print(f"no JPEGs in {args.src}", file=sys.stderr)
        return 2
    if args.frames and args.frames > 1:
        files = files[:: args.frames]
    if args.limit:
        files = files[: args.limit]

    settings = StackSettings(mode=args.mode, method=args.method)
    if args.mode == "trails":
        settings.trail_blend = args.trail_blend
        settings.trail_comet = args.comet
        settings.gap_fill = args.gap_fill
    if args.detect_dim:
        settings.max_detect_dim = args.detect_dim
    if args.align_model:
        if hasattr(settings, "align_model"):
            settings.align_model = args.align_model
        else:
            settings.distortion = args.align_model

    log_path = os.path.join(args.out, "run.log")

    def stamp(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    stamp(f"bench: {len(files)} frames, mode={args.mode}, method={args.method}, "
          f"preview={args.preview or args.review_dim > 0}")
    if hasattr(settings, "align_model"):
        stamp(f"bench: align_model={getattr(settings, 'align_model')}")

    started = time.time()
    preview = args.preview or args.review_dim > 0
    review_dim = args.review_dim or 1500
    job = StackJob(
        star_paths=files,
        base_index=len(files) // 2,
        settings=settings,
        mask=SkyMask(),
        preview=preview,
        preview_max_dim=review_dim,
        keep_image=True,
    )
    result = run_job(job, log=lambda m: stamp("   " + m))
    elapsed = time.time() - started

    master = save_linear(result.image, os.path.join(args.out, "stack_linear.tif"))
    stamp(f"bench: master -> {master}")
    if result.sky_alpha is not None:
        try:
            tifffile.imwrite(
                os.path.join(args.out, "sky_alpha.tif"),
                (np.clip(result.sky_alpha, 0.0, 1.0) * 65535).astype(np.uint16),
                compression="zlib",
            )
        except Exception as exc:
            stamp(f"bench: could not save sky mask: {exc}")

    summary = {
        "mode": args.mode,
        "method": args.method,
        "frames": len(files),
        "frames_used": int(result.stats.get("frames_used", 0)),
        "source": result.stats.get("source"),
        "seconds": round(elapsed, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "stats": _flat_stats(result.stats),
        "image_shape": list(result.image.shape),
    }

    if not args.no_develop:
        preset = args.preset or (
            "Star Trails" if args.mode == "trails" else "Milky Way")
        dev = preset_settings(preset)
        kwargs = {}
        for name in ("background", "neutralize", "scnr", "repair_cores"):
            if hasattr(dev, name):
                kwargs[name] = getattr(dev, name)
        t0 = time.time()
        try:
            shown = render_develop(
                result.image, dev, sky_alpha=result.sky_alpha, **kwargs,
                max_dim=(args.develop_max_dim or None))
        except TypeError:
            shown = render_develop(result.image, dev, sky_alpha=result.sky_alpha,
                                   max_dim=(args.develop_max_dim or None))
        stamp(f"bench: develop {time.time() - t0:.1f}s {shown.shape}")
        save_image(shown, os.path.join(args.out, "develop_full.jpg"), "jpeg", 95)
        save_image(shown, os.path.join(args.out, "develop_web.jpg"), "jpeg", 90,
                   resize_percent=50)
        save_image(shown, os.path.join(args.out, "develop_master.tif"), "tiff", 95)
        summary["develop_seconds"] = round(time.time() - t0, 1)

    if args.mode == "trails":
        # Star sharpness and streak scores describe point sources; a lighten
        # blend is one giant streak by construction, so scoring it would only
        # put a meaningless row in the comparison table.
        with open(os.path.join(args.out, "score.json"), "w") as fh:
            json.dump({
                "mode": "trails",
                "scored": False,
                "note": "star metrics do not apply to a trail blend",
            }, fh, indent=2)
        stamp("bench: trail blend, scoring skipped")
    else:
        try:
            _score(args)
        except Exception as exc:
            stamp(f"bench: scoring failed: {exc}")

    summary["total_seconds"] = round(time.time() - started, 1)
    summary["peak_rss_mb"] = round(peak_rss_mb(), 1)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    stamp("bench: " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
