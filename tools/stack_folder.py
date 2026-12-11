#!/usr/bin/env python3
"""Stack a folder of night-sky frames with the real pipeline, headlessly.

This is the command-line twin of the GUI's Stack button, meant for testing a
new camera or a new data set without clicking through the interface.  It:

* finds light / dark / flat / bias frames in a folder (by subfolder or by
  filename), unless explicit folders are given;
* runs :func:`milkyway_stacker.pipeline.run_job` exactly as the app does;
* prints one row per frame (stars, alignment residual, status, reason);
* measures the sky noise before and after stacking;
* writes a developed preview, a 16-bit TIFF, and a single-frame-vs-stack
  comparison under ``_runs/`` by default.

Inputs are never modified.  Outputs go to a new folder under ``_runs/`` unless
``--out`` says otherwise.

Examples
--------
    .venv/bin/python tools/stack_folder.py ~/Pictures/MilkyWay
    .venv/bin/python tools/stack_folder.py ~/Pictures/M31 --mode stars
    .venv/bin/python tools/stack_folder.py ~/Pictures/Trails --mode trails \\
        --darks ~/Pictures/Trails/darks
    .venv/bin/python tools/stack_folder.py ~/Pictures/MilkyWay --preview
    .venv/bin/python tools/stack_folder.py ~/Pictures/MilkyWay --timelapse 3 \\
        --fps 24
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from milkyway_stacker.config import (  # noqa: E402
    IMAGE_EXTENSIONS, TRAIL_BLENDS, StackSettings,
)
from milkyway_stacker.develop import (  # noqa: E402
    preset_settings, render_develop,
)
from milkyway_stacker.export import save_image  # noqa: E402
from milkyway_stacker.pipeline import (  # noqa: E402
    CancelledError, PipelineError, StackJob, run_job,
)
from milkyway_stacker.rawio import decode_image  # noqa: E402

PRESET_FOR_MODE = {
    "milky": "Milky Way",
    "stars": "Deep Sky",
    "trails": "Star Trails",
}

DEFAULT_METHOD = {
    "milky": "freeze",
    "stars": "select",
    "trails": "select",
}

_ROLE_WORDS = ("dark", "flat", "bias", "light")
# Words that may accompany a role word in a calibration folder name
# ("dark frames", "bias subs") without turning the name into a place.
_QUALIFIERS = {
    "frame", "frames", "sub", "subs", "subframe", "subframes",
    "exposure", "exposures", "cal", "calibration", "master", "masters",
}


# ------------------------------------------------------------------ helpers
def natural_key(path: str) -> list:
    parts = re.split(r"(\d+)", os.path.basename(path).lower())
    return [int(p) if p.isdigit() else p for p in parts]


def _role_words_in(text: str) -> set[str]:
    """Every role named by a token of ``text`` ("dark_DSC01" -> {"dark"})."""
    roles: set[str] = set()
    for word in re.split(r"[^a-z]+", text.lower()):
        if not word:
            continue
        if word in _ROLE_WORDS:
            roles.add(word)
        elif word.endswith("es") and word[:-2] in _ROLE_WORDS:
            roles.add(word[:-2])        # biases -> bias
        elif word.endswith("s") and word[:-1] in _ROLE_WORDS:
            roles.add(word[:-1])        # darks -> dark
    return roles


def _role_word(text: str) -> str | None:
    """The role a folder name denotes, or ``None``.

    Only a name built from a role word plus generic qualifiers counts: "darks",
    "Dark Frames" and "bias" are calibration folders, while "Dark Sky Park" is
    a place and must not turn the lights inside it into darks.
    """
    words = [word for word in re.split(r"[^a-z]+", text.lower()) if word]
    if not words:
        return None
    roles: set[str] = set()
    for word in words:
        if word in _QUALIFIERS:
            continue
        found = _role_words_in(word)
        if not found:
            return None
        roles |= found
    return roles.pop() if len(roles) == 1 else None


def _filename_role(name: str) -> str | None:
    """The role a file name denotes, or ``None``.

    A file name is only trusted when every other alphabetic token is a
    calibration qualifier ("frames", "subs") or a camera prefix that carries
    digits ("DSC0123", "IMG_0001").  That keeps "dark_001" and "bias_DSC01"
    calibration while a place name such as "Dark Sky Park 003.jpg" stays a
    light frame.
    """
    stem = os.path.splitext(name)[0].lower()
    roles: set[str] = set()
    for word in re.split(r"[^a-z0-9]+", stem):
        if not word:
            continue
        if any(ch.isdigit() for ch in word):
            continue
        if word in _QUALIFIERS:
            continue
        found = _role_words_in(word)
        if not found:
            return None
        roles |= found
    return roles.pop() if len(roles) == 1 else None


def _role_for(relative: str, name: str) -> str:
    """Classify a file from its folder and filename, light as the fallback.

    A single role named in the filename wins ("dark_001", "bias_DSC01");
    otherwise the nearest folder whose whole name is a role ("darks",
    "Dark Frames") decides.  A folder name is never substring-matched: a place
    called "Dark Sky Park" is not a folder of dark frames.
    """
    role = _filename_role(name)
    if role is not None:
        return role
    parts = [part for part in re.split(r"[\\/]+", relative.lower()) if part]
    for part in reversed(parts):
        role = _role_word(part)
        if role is not None:
            return role
    return "light"


def _previous_outputs(folder: str) -> set[str]:
    """Base names this CLI wrote into ``folder`` on an earlier run.

    ``--out`` may point at the source folder itself.  Without this the next
    scan would treat ``single_frame.png`` and friends as light frames and
    stack its own previews.  Only names recorded in the previous report are
    skipped, so ordinary user files are never hidden.
    """
    report = os.path.join(folder, "report.json")
    try:
        with open(report, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        outputs = data.get("outputs") or {}
    except (OSError, ValueError, TypeError):
        return set()
    if not isinstance(outputs, dict):
        return set()
    names: set[str] = set()
    for value in outputs.values():
        if not isinstance(value, str):
            continue
        name = os.path.basename(os.path.normpath(value))
        if name:
            names.add(name)
    return names


def scan_folder(folder: str, exclude: set[str] | None = None,
                skip_dir: str | None = None) -> dict[str, list[str]]:
    found = {role: [] for role in _ROLE_WORDS}
    folder = os.path.abspath(os.path.expanduser(folder))
    excluded = {name.lower() for name in (exclude or set())}
    skip_dir = os.path.abspath(skip_dir) if skip_dir else ""
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        if skip_dir and skip_dir != folder \
                and os.path.abspath(root) == skip_dir:
            dirs[:] = []
            continue
        for name in sorted(files, key=natural_key):
            if name.startswith(".") or name.lower() in excluded:
                continue
            if os.path.splitext(name)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            relative = os.path.relpath(root, folder)
            role = _role_for("" if relative == "." else relative, name)
            found[role].append(os.path.join(root, name))
    for paths in found.values():
        paths.sort(key=natural_key)
    return found


def list_images(folder: str) -> list[str]:
    out: list[str] = []
    folder = os.path.abspath(os.path.expanduser(folder))
    if os.path.isfile(folder):
        return [folder]
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in files:
            if (not name.startswith(".")
                    and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS):
                out.append(os.path.join(root, name))
    out.sort(key=natural_key)
    return out


def sky_noise(linear: np.ndarray, alpha: np.ndarray | None = None) -> float:
    """Robust per-pixel noise (0..1) of the sky background.

    Measures the median absolute deviation of the vertical pixel-to-pixel
    difference.  Differencing removes every smooth gradient (light pollution,
    airglow, the Milky Way band) and the median ignores stars and satellite
    trails, so what is left is the sensor / stacking noise floor.  Smaller is
    better.
    """
    arr = np.asarray(linear, np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    h, w = arr.shape[:2]
    if min(h, w) < 64:
        return float("nan")
    if alpha is not None and alpha.shape[:2] == (h, w):
        mask = np.asarray(alpha) > 0.85
    else:
        mask = np.ones((h, w), bool)
    # Rotated-in corners and the horizon feather are not sky noise.
    pad_y, pad_x = max(1, h // 20), max(1, w // 20)
    mask[:pad_y] = False
    mask[-pad_y:] = False
    mask[:, :pad_x] = False
    mask[:, -pad_x:] = False
    both = mask[1:] & mask[:-1]
    if not both.any():
        return float("nan")
    diff = np.diff(arr, axis=0)
    values = diff[both].astype(np.float64)
    centre = float(np.median(values))
    sigma = 1.4826 * float(np.median(np.abs(values - centre))) / np.sqrt(2.0)
    return sigma if np.isfinite(sigma) and sigma > 0.0 else float("nan")


def fmt(value: float, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def human_bytes(num: int) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"


def comparison(left: np.ndarray, right: np.ndarray, path: str,
               left_label: str, right_label: str) -> str:
    """Write a side-by-side before/after image (display-referred uint8)."""
    from PIL import Image, ImageDraw

    images = []
    for arr in (left, right):
        img = Image.fromarray(np.ascontiguousarray(arr[..., :3]))
        if img.width > 1200:
            height = int(round(img.height * 1200.0 / img.width))
            img = img.resize((1200, height), Image.Resampling.LANCZOS)
        images.append(img)
    width = max(img.width for img in images)
    height = max(img.height for img in images)
    gap = 14
    canvas = Image.new("RGB", (width, height * 2 + gap), (10, 12, 16))
    canvas.paste(images[0], ((width - images[0].width) // 2, 0))
    canvas.paste(images[1], ((width - images[1].width) // 2, height + gap))

    draw = ImageDraw.Draw(canvas)
    font = None
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if os.path.isfile(candidate):
            try:
                from PIL import ImageFont
                font = ImageFont.truetype(candidate, 22)
                break
            except Exception:
                font = None
    for index, label in enumerate((left_label, right_label)):
        y = index * (height + gap) + 10
        if font is not None:
            draw.text((14, y), label, fill=(235, 235, 240), font=font,
                      stroke_width=3, stroke_fill=(0, 0, 0))
        else:
            draw.text((14, y), label, fill=(235, 235, 240))
    canvas.save(path)
    return path


# --------------------------------------------------------------------- main
def build_settings(args) -> StackSettings:
    settings = StackSettings(
        mode=args.mode,
        method=args.method or DEFAULT_METHOD[args.mode],
        auto_segment=not args.no_segment,
        trail_blend=args.trail_blend,
        quality_screen=not args.no_screen,
        auto_streaks=bool(args.remove_streaks),
        local_norm=bool(args.normalize_background),
        light_pollution=args.light_pollution,
        light_pollution_strength=args.light_pollution_strength,
        enhance_stars=args.enhance_stars,
        timelapse=bool(args.timelapse),
        timelapse_frames=max(2, int(args.timelapse or 10)),
        timelapse_sky=args.timelapse_sky,
        timelapse_video=not args.no_video,
        timelapse_fps=max(1, int(args.fps)),
    )
    return settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stack a folder of night-sky frames headlessly.")
    parser.add_argument("folder", help="folder with the frames (or one image)")
    parser.add_argument("--mode", choices=("milky", "stars", "trails"),
                        default="milky")
    parser.add_argument("--method", choices=("accumulate", "select", "freeze"),
                        default=None)
    parser.add_argument("--darks", metavar="DIR")
    parser.add_argument("--flats", metavar="DIR")
    parser.add_argument("--bias", metavar="DIR")
    parser.add_argument("--out", metavar="DIR",
                        help="output folder (default: a new _runs/ subfolder)")
    parser.add_argument("--preview", action="store_true",
                        help="fast 1500 px preview instead of full resolution")
    parser.add_argument("--limit", type=int, default=0,
                        help="use only the first N light frames")
    parser.add_argument("--base", type=int, default=-1,
                        help="0-based light frame used as the reference")
    parser.add_argument("--no-save-full", action="store_true",
                        help="skip the 16-bit TIFF (keep the PNG preview)")
    parser.add_argument("--no-segment", action="store_true",
                        help="do not look for a foreground; stack the whole frame")
    parser.add_argument("--no-screen", action="store_true",
                        help="accept every frame, even blurry or trailed ones")
    parser.add_argument("--remove-streaks", action="store_true",
                        help="detect and remove satellite/aircraft trails "
                             "(still stacks only)")
    parser.add_argument("--normalize-background", action="store_true",
                        help="match each frame's sky background level and "
                             "gradient to the reference (still stacks only)")
    # Taken straight from the engine so the CLI cannot accept a blend the
    # stack rejects (or refuse one it supports).
    parser.add_argument("--trail-blend", default="lighten",
                        choices=tuple(TRAIL_BLENDS))
    parser.add_argument("--light-pollution", default="off",
                        choices=("off", "deep", "uneven"))
    parser.add_argument("--light-pollution-strength", type=float, default=0.5)
    parser.add_argument("--enhance-stars", action="store_true")
    parser.add_argument("--timelapse", type=int, metavar="N",
                        help="render a sliding stack every N frames")
    parser.add_argument("--timelapse-sky", default="moving",
                        choices=("moving", "fixed"),
                        help="moving sky (core time-lapse) or fixed field")
    parser.add_argument("--fps", type=int, default=24,
                        help="frame rate for the time-lapse movie")
    parser.add_argument("--no-video", action="store_true",
                        help="write time-lapse frames without encoding a movie")
    return parser


def _provenance_names(paths: list[str]) -> list[str]:
    """Basenames for the run report.

    The report is often shared with the output folder.  Absolute input paths
    would disclose the user's directory layout; the file names still identify
    the frames for a human reader.
    """
    return [os.path.basename(os.path.normpath(path)) for path in paths]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    started = time.time()
    source = os.path.abspath(os.path.expanduser(args.folder))
    if not os.path.exists(source):
        print(f"No such folder: {source}", file=sys.stderr)
        return 2

    # Reject impossible settings before anything is written, so a bad blend
    # cannot leave an empty (or half-used) output folder behind.
    settings = build_settings(args)
    problems = settings.validate()
    if problems:
        print("These settings cannot be used:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 2

    # Resolve the destination before scanning: when it points inside the
    # source tree, its own frames must not become the next run's input.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(source.rstrip("/")))
    out_dir = args.out or os.path.join(
        ROOT, "_runs", f"test_{slug or 'frames'}_{args.mode}_{stamp}")
    out_dir = os.path.abspath(os.path.expanduser(out_dir))
    os.makedirs(out_dir, exist_ok=True)

    if os.path.isfile(source):
        lights = [source]
        scanned = {role: [] for role in _ROLE_WORDS}
    else:
        excluded = _previous_outputs(source)
        scanned = scan_folder(source, exclude=excluded, skip_dir=out_dir)
        lights = scanned["light"]
        if (not lights and not any(scanned[role] for role in ("dark", "flat",
                                                              "bias"))):
            # A folder of lights with no telling file or folder names.
            lights = list_images(source)
            if out_dir != source:
                lights = [p for p in lights
                          if os.path.dirname(os.path.abspath(p))
                          != out_dir]
            lights = [p for p in lights
                      if os.path.basename(p).lower() not in excluded]
    if args.limit > 0:
        lights = lights[: args.limit]
    if not lights:
        calibration = sum(len(scanned[role])
                          for role in ("dark", "flat", "bias"))
        if calibration and not os.path.isfile(source):
            print(
                f"No light frames found in {source}; all {calibration} "
                "supported image(s) were classified as calibration frames.",
                file=sys.stderr)
        else:
            print(f"No supported images found in {source}", file=sys.stderr)
        return 2

    darks = list_images(args.darks) if args.darks else scanned["dark"]
    flats = list_images(args.flats) if args.flats else scanned["flat"]
    bias = list_images(args.bias) if args.bias else scanned["bias"]


    output_path = ""
    if settings.timelapse and not args.preview:
        ext = {"tiff": ".tif", "tiff8": ".tif", "jpeg": ".jpg",
               "png": ".png", "fits": ".fits"}.get(
                   settings.output_format, ".tif")
        output_path = os.path.join(out_dir, f"{slug or 'timelapse'}_timelapse{ext}")
    job = StackJob(
        star_paths=lights,
        base_index=max(-1, min(args.base, len(lights) - 1)),
        dark_paths=darks,
        flat_paths=flats,
        bias_paths=bias,
        output_path=output_path,
        settings=settings,
        preview=args.preview,
        preview_max_dim=1500,
        keep_image=True,
        develop=(preset_settings(PRESET_FOR_MODE[args.mode])
                 if settings.timelapse else None),
    )

    print("Nightscape Studio · headless stack")
    print(f"  source  {source}")
    print(f"  scene   {args.mode} · {settings.method}"
          + (" · preview" if args.preview else " · full resolution"))
    print(f"  frames  {len(lights)} light"
          + (f", {len(darks)} dark" if darks else "")
          + (f", {len(flats)} flat" if flats else "")
          + (f", {len(bias)} bias" if bias else ""))
    print(f"  output  {out_dir}")
    print()

    cancelled = {"flag": False}

    def on_signal(_signum, _frame):
        cancelled["flag"] = True
        print("\nCancelling after the current step…", file=sys.stderr)

    signal.signal(signal.SIGINT, on_signal)

    last = {"pct": -1}

    def progress(frac: float, message: str):
        pct = int(round(max(0.0, min(1.0, frac)) * 100))
        if pct >= last["pct"] + 10 or pct >= 100:
            last["pct"] = pct
            print(f"  [{pct:3d}%] {message}")

    def log(message: str):
        print(f"  · {message}")

    try:
        result = run_job(job, progress=progress, log=log,
                         cancel=lambda: cancelled["flag"])
    except CancelledError:
        print("\nCancelled; files finished before the cancel are kept.",
              file=sys.stderr)
        return 130
    except PipelineError as exc:
        print(f"\nPipeline error:\n{exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - a CLI should explain, not trace
        import traceback
        traceback.print_exc()
        print(f"\nUnexpected error: {exc}", file=sys.stderr)
        return 1

    if result.image is None:
        print("\nNo image returned.", file=sys.stderr)
        return 1

    # ---------------------------------------------------------------- report
    stats = result.stats or {}
    rows = stats.get("frames") or []
    print()
    print("Per-frame report")
    print(f"  {'#':>2}  {'stars':>5}  {'rms px':>7}  {'status':<9}  name")
    for row in rows:
        rms = row.get("rms")
        rms_text = "—" if rms in (None, "", 0) else f"{float(rms):.2f}"
        print(f"  {int(row.get('index', 0)) + 1:>2}  "
              f"{int(row.get('stars', 0)):>5}  {rms_text:>7}  "
              f"{str(row.get('status', '')):<9}  {row.get('name', '')}"
              + (f"  ({row['reason']})" if row.get("reason") else ""))

    used = int(stats.get("frames_used", 0))
    total = int(stats.get("frames_total", len(lights)))
    timings = stats.get("timings") or {}
    print()
    print("Summary")
    print(f"  used        {used}/{total} frames"
          + (f" ({total - used} skipped)" if total > used else ""))
    print(f"  source      {stats.get('source', '?')} · "
          f"{stats.get('align_model', '?')} alignment")
    if stats.get("wcs_frames"):
        print(f"  WCS         {stats['wcs_frames']} frame(s) seeded from FITS")
    quality = stats.get("quality") or {}
    if quality:
        parts = [f"{k} {v}" for k, v in quality.items()
                 if isinstance(v, (int, float))]
        if parts:
            print(f"  quality     {', '.join(parts)}")
    if timings:
        parts = [f"{name} {timings[key]:.0f}s"
                 for name, key in (("load", "decode"), ("segment", "segment"),
                                   ("detect", "detect"), ("align", "align"),
                                   ("stack", "stack"), ("develop", "enhance"))
                 if key in timings]
        print(f"  timing      {' · '.join(parts)} · total {timings.get('total', 0):.0f}s")

    base_linear = None
    try:
        base_path = lights[0] if job.base_index < 0 else lights[job.base_index]
        base_linear, _info = decode_image(
            base_path, max_dim=(1500 if args.preview else None))
        base_linear = np.asarray(base_linear, np.float32) / 65535.0
    except Exception as exc:  # a comparison is optional
        print(f"  note        could not decode the base frame: {exc}")

    alpha = result.sky_alpha
    # Develop from the un-enhanced stack: HDR and auto brightness are a
    # display finish, and stretching their output again doubles the noise.
    linear = getattr(result, "linear_image", None)
    if linear is None:
        linear = result.image
    stack_noise = sky_noise(linear, alpha)
    single_noise = sky_noise(base_linear) if base_linear is not None else float("nan")
    if np.isfinite(single_noise) and single_noise > 0 and np.isfinite(stack_noise):
        gain = single_noise / max(stack_noise, 1e-9)
        print(f"  sky noise   single {single_noise:.5f} → stack {stack_noise:.5f} "
              f"({gain:.1f}× lower; √N = {np.sqrt(max(1, used)):.1f}×)")
    print(f"  size        {result.image.shape[1]}×{result.image.shape[0]} px")

    # -------------------------------------------------------------- artefacts
    preset = preset_settings(PRESET_FOR_MODE[args.mode])
    saved: dict[str, str] = {}

    def develop(linear, sky_alpha):
        return render_develop(
            linear, preset, sky_alpha=sky_alpha, max_dim=None,
            background=preset.background, neutralize=preset.neutralize,
            scnr=preset.scnr, repair_cores=preset.repair_cores,
        )

    preview = (np.clip(develop(linear, alpha), 0.0, 1.0) * 255.0 + 0.5)
    preview_u8 = preview.astype(np.uint8)
    preview_path = os.path.join(out_dir, "stack_preview.png")
    save_image(preview_u8, preview_path, fmt="png", color_space="srgb")
    saved["preview"] = preview_path

    if not args.no_save_full:
        full_path = os.path.join(out_dir, "stack_develop.tiff")
        save_image(develop(linear, alpha), full_path, fmt="tiff",
                   color_space="srgb")
        saved["tiff"] = full_path

    if base_linear is not None:
        single = (np.clip(develop(base_linear, None), 0.0, 1.0) * 255.0 + 0.5)
        single_u8 = single.astype(np.uint8)
        single_path = os.path.join(out_dir, "single_frame.png")
        save_image(single_u8, single_path, fmt="png", color_space="srgb")
        saved["single"] = single_path
        compare_path = os.path.join(out_dir, "compare.png")
        comparison(single_u8, preview_u8, compare_path,
                   "Single 15 s frame", f"Stack of {used} frames")
        saved["compare"] = compare_path

    report = {
        # Data-derived names, not absolute paths: the report is commonly shared
        # alongside the output folder and must not expose the source tree.
        "source": os.path.basename(os.path.normpath(source)) or source,
        "mode": args.mode,
        "method": settings.method,
        "settings": settings.to_dict(),
        "frames": {
            "lights": _provenance_names(lights),
            "darks": _provenance_names(darks),
            "flats": _provenance_names(flats),
            "bias": _provenance_names(bias),
        },
        "stats": stats,
        "noise": {
            "single": single_noise,
            "stack": stack_noise,
            "gain": (single_noise / max(stack_noise, 1e-9)
                     if np.isfinite(single_noise) and np.isfinite(stack_noise)
                     else None),
        },
        "outputs": saved,
        "elapsed": time.time() - started,
    }
    report_path = os.path.join(out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    saved["report"] = report_path

    print()
    print("Outputs")
    for key in ("compare", "preview", "single", "tiff", "report"):
        if key in saved:
            path = saved[key]
            size = human_bytes(os.path.getsize(path))
            print(f"  {key:<8} {path}  ({size})")
    if result.output_paths:
        print(f"  {'steps':<8} {len(result.output_paths)} file(s)")
        video = (result.stats.get("stack") or {}).get("video") or ""
        if video:
            print(f"  movie    {video}  ({human_bytes(os.path.getsize(video))})")
    print(f"\nDone in {time.time() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
