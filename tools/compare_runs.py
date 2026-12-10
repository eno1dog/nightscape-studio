"""Turn benchmark folders into one comparison table.

Usage:
    PYTHONPATH=. .venv/bin/python tools/compare_runs.py \
        --run old-core=_runs/bench/old_core \
        --run new-core=_runs/bench/new_core \
        --out _runs/bench/compare.md
"""

from __future__ import annotations

import argparse
import json
import os


def load(run_dir: str) -> dict:
    data: dict = {}
    for name in ("summary.json", "score.json"):
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            with open(path) as fh:
                data[name.split(".")[0]] = json.load(fh)
    return data


def fmt(value, digits=2):
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[],
                    help="label=directory")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, _, directory = spec.partition("=")
        runs.append((label, load(directory)))
    if not runs:
        print("no runs")
        return 1

    def metric(data: dict, key: str):
        summary = data.get("summary", {})
        if key in summary:
            return summary[key]
        stack = summary.get("stats", {})
        return stack.get(key)

    def region(data: dict, name: str, field: str):
        score = data.get("score", {})
        for region in score.get("regions", []):
            if region.get("region") == name:
                return region.get(field)
        return None

    def adu(data: dict):
        return data.get("score", {}).get("background_sigma_adu")

    def streaks(data: dict):
        return data.get("score", {}).get("streaks", {}).get("long_streaks")

    rows = [
        ("frames used", lambda d: metric(d, "frames_used")),
        ("wall time (s)", lambda d: metric(d, "total_seconds")),
        ("peak RSS (MB)", lambda d: metric(d, "peak_rss_mb")),
        ("stack method", lambda d: d.get("summary", {}).get("stats", {}).get("method")),
        ("rejected fraction",
         lambda d: d.get("summary", {}).get("stats", {}).get("rejected_fraction")),
        ("background sigma (ADU)", adu),
        ("centre FWHM", lambda d: region(d, "centre", "fwhm_median")),
        ("centre elongation", lambda d: region(d, "centre", "elongation_median")),
        ("corner FWHM (avg)",
         lambda d: _avg([region(d, c, "fwhm_median") for c in
                         ("top-left", "top-right", "bottom-left", "bottom-right")])),
        ("corner elongation (max)",
         lambda d: _max([region(d, c, "elongation_median") for c in
                         ("top-left", "top-right", "bottom-left", "bottom-right")])),
        ("long streaks", streaks),
    ]

    lines = ["| metric | " + " | ".join(label for label, _ in runs) + " |",
             "|---|" + "---|" * len(runs)]
    for title, getter in rows:
        values = []
        for _, data in runs:
            try:
                values.append(fmt(getter(data)))
            except Exception:
                values.append("—")
        lines.append(f"| {title} | " + " | ".join(values) + " |")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text)
    return 0


def _avg(values):
    nums = [v for v in values if isinstance(v, (int, float))]
    return sum(nums) / len(nums) if nums else None


def _max(values):
    nums = [v for v in values if isinstance(v, (int, float))]
    return max(nums) if nums else None


if __name__ == "__main__":
    raise SystemExit(main())
