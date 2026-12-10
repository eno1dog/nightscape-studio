#!/usr/bin/env python3
"""Render the application icon into assets/AppIcon.icns (macOS)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PySide6.QtGui import QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from milkyway_stacker.app import make_icon  # noqa: E402


def main() -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("Nightscape Studio")
    assets = os.path.join(ROOT, "assets")
    iconset = os.path.join(assets, "AppIcon.iconset")
    os.makedirs(assets, exist_ok=True)
    shutil.rmtree(iconset, ignore_errors=True)
    os.makedirs(iconset, exist_ok=True)

    icon: QIcon = make_icon(1024)
    variants = [
        (16, "icon_16x16.png"), (32, "icon_16x16@2x.png"),
        (32, "icon_32x32.png"), (64, "icon_32x32@2x.png"),
        (128, "icon_128x128.png"), (256, "icon_128x128@2x.png"),
        (256, "icon_256x256.png"), (512, "icon_256x256@2x.png"),
        (512, "icon_512x512.png"), (1024, "icon_512x512@2x.png"),
    ]
    for size, name in variants:
        pixmap = icon.pixmap(size, size)
        if not pixmap.save(os.path.join(iconset, name), "PNG"):
            raise SystemExit(f"Could not write {name}")
    icon.pixmap(1024, 1024).save(os.path.join(assets, "icon_1024.png"), "PNG")

    out = os.path.join(assets, "AppIcon.icns")
    if shutil.which("iconutil") is not None:
        subprocess.run(["iconutil", "-c", "icns", iconset, "-o", out], check=True)
        print(f"Wrote {out}")
    else:
        print("iconutil not found; .icns not generated (macOS only).")
    shutil.rmtree(iconset, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
