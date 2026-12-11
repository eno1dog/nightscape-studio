#!/usr/bin/env python3
"""Create the double-clickable ``Nightscape Studio.app`` bundle.

macOS LaunchServices refuses to launch bundles whose ``Contents/MacOS``
executable is an unsigned shell script, so we compile a tiny native launcher
with clang and ad-hoc sign the resulting bundle.  A shell fallback is kept for
machines without the command line tools installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_NAME = "Nightscape Studio"
APP_DIR = os.path.join(ROOT, f"{APP_NAME}.app")
CONTENTS = os.path.join(APP_DIR, "Contents")
MACOS = os.path.join(CONTENTS, "MacOS")
RESOURCES = os.path.join(CONTENTS, "Resources")
LAUNCHER_SRC = os.path.join(ROOT, "tools", "launcher.c")

# The native launcher is not named like the app because a symlink with the app
# name lives beside it and points at the venv interpreter.  Exec'ing that
# symlink is what keeps the process attached to the bundle (and therefore the
# app's name and icon in the Dock).
NATIVE_EXE = "NightscapeStudioLauncher"
PYTHON_LINK = APP_NAME

# Passed to clang so the launcher records the version advertised in Info.plist
# instead of the host SDK version.  Without this, clang stamps the binary with
# e.g. "minos 26.0" and dyld refuses to load it on any older Mac.
MACOSX_DEPLOYMENT_TARGET = "12.0"
# The launcher itself only needs 12.0, but the bundled Qt/PySide6 runtime is
# built against macOS 14.4 (the frameworks' LC_BUILD_VERSION reports minos
# 14.4 even though the wheel tag is macosx_14_0), so that is the real floor for
# the app.  Keep the plist and the README on this constant.
MINIMUM_SYSTEM = "14.4"

SHELL_LAUNCHER = """#!/bin/sh
# Nightscape Studio launcher (fallback when clang is unavailable)
set -e
HERE="$(cd "$(dirname "$0")/../../.." && pwd)"
if [ ! -x "$HERE/.venv/bin/python" ]; then
  osascript -e 'display alert "Nightscape Studio needs setup" message "The Python environment is missing. Double-click setup.sh in the Nightscape Studio folder, then reopen this app."' || true
  open -a Terminal "$HERE/setup.sh" >/dev/null 2>&1 || true
  exit 1
fi
cd "$HERE"
exec "$HERE/.venv/bin/python" -m milkyway_stacker "$@"
"""

INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Nightscape Studio</string>
    <key>CFBundleDisplayName</key>
    <string>Nightscape Studio</string>
    <key>CFBundleIdentifier</key>
    <string>com.nightscapestudio.app</string>
    <key>CFBundleVersion</key>
    <string>2.0.0</string>
    <key>CFBundleShortVersionString</key>
    <string>2.0.0</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleSignature</key>
    <string>????</string>
    <key>CFBundleExecutable</key>
    <string>{executable}</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>LSMinimumSystemVersion</key>
    <string>{minimum_system}</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.photography</string>
    <key>CFBundleDocumentTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Image</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>LSHandlerRank</key>
            <string>Alternate</string>
            <key>LSItemContentTypes</key>
            <array>
                <string>public.image</string>
                <string>public.camera-raw-image</string>
            </array>
        </dict>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Nightscape recipe</string>
            <key>CFBundleTypeRole</key>
            <string>Editor</string>
            <key>LSHandlerRank</key>
            <string>Owner</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>nsp</string>
            </array>
            <key>LSItemContentTypes</key>
            <array>
                <string>com.nightscapestudio.recipe</string>
            </array>
        </dict>
    </array>
    <key>UTExportedTypeDeclarations</key>
    <array>
        <dict>
            <key>UTTypeIdentifier</key>
            <string>com.nightscapestudio.recipe</string>
            <key>UTTypeDescription</key>
            <string>Nightscape recipe</string>
            <key>UTTypeConformsTo</key>
            <array>
                <string>public.json</string>
            </array>
            <key>UTTypeTagSpecification</key>
            <dict>
                <key>public.filename-extension</key>
                <array>
                    <string>nsp</string>
                </array>
            </dict>
        </dict>
    </array>
</dict>
</plist>
"""


def remove_path(path: str) -> None:
    if os.path.islink(path) or os.path.isfile(path):
        os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def build_launcher(path: str) -> bool:
    """Compile the native launcher; return False if clang is unavailable."""
    clang = shutil.which("clang")
    if clang is None or not os.path.isfile(LAUNCHER_SRC):
        return False
    result = subprocess.run(
        [
            clang,
            "-O2",
            "-Wall",
            "-Wextra",
            f"-mmacosx-version-min={MACOSX_DEPLOYMENT_TARGET}",
            "-o",
            path,
            LAUNCHER_SRC,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        return False
    os.chmod(path, os.stat(path).st_mode | 0o755)
    return True


def write_shell_launcher(path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(SHELL_LAUNCHER)
    os.chmod(path, os.stat(path).st_mode | 0o755)


def sign_bundle() -> str | None:
    """Ad-hoc sign the bundle; return a readable error message on failure."""
    codesign = shutil.which("codesign")
    if codesign is None:
        return "codesign was not found, so the bundle is unsigned"
    result = subprocess.run(
        [codesign, "--force", "--deep", "--sign", "-", APP_DIR],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        return f"codesign exited {result.returncode}: {detail}"
    return None


def verify_bundle() -> str | None:
    """Re-check the signature; return a readable error message if invalid."""
    codesign = shutil.which("codesign")
    if codesign is None:
        return None
    result = subprocess.run(
        [codesign, "--verify", "--deep", "--strict", APP_DIR],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        return f"codesign --verify exited {result.returncode}: {detail}"
    return None


def main() -> int:
    os.makedirs(MACOS, exist_ok=True)
    os.makedirs(RESOURCES, exist_ok=True)

    # Clean up files from earlier layouts (a plain app-name script or binary
    # used to be the executable).
    remove_path(os.path.join(MACOS, APP_NAME))
    remove_path(os.path.join(RESOURCES, APP_NAME))
    remove_path(os.path.join(MACOS, NATIVE_EXE))

    launcher = os.path.join(MACOS, NATIVE_EXE)
    native = build_launcher(launcher)
    if native:
        # Symlink beside the launcher: exec'ing a path inside Contents/MacOS
        # keeps macOS treating the process as part of the .app.
        os.symlink(os.path.join("..", "..", "..", ".venv", "bin", "python"),
                   os.path.join(MACOS, PYTHON_LINK))
        executable = NATIVE_EXE
    else:
        print("clang unavailable - using the shell launcher instead.")
        write_shell_launcher(os.path.join(MACOS, APP_NAME))
        executable = APP_NAME

    with open(os.path.join(CONTENTS, "Info.plist"), "w", encoding="utf-8",
              newline="\n") as handle:
        handle.write(INFO_PLIST.format(
            executable=executable,
            minimum_system=MINIMUM_SYSTEM,
        ))

    with open(os.path.join(CONTENTS, "PkgInfo"), "w", encoding="ascii") as handle:
        handle.write("APPL????")

    icon = os.path.join(ROOT, "assets", "AppIcon.icns")
    if os.path.isfile(icon):
        shutil.copy2(icon, os.path.join(RESOURCES, "AppIcon.icns"))

    signing_error = sign_bundle()
    if signing_error is not None:
        sys.stderr.write(
            f"error: could not sign {APP_DIR}: {signing_error}\n"
            "The bundle was written but macOS may refuse to open it.\n"
        )
        return 1

    verify_error = verify_bundle()
    if verify_error is not None:
        sys.stderr.write(
            f"warning: {APP_DIR} is signed but its signature does not verify:\n"
            f"  {verify_error}\n"
            "macOS Gatekeeper will reject this build; right-click the app and "
            "choose Open to launch it anyway.  This is expected while "
            f"Contents/MacOS/{PYTHON_LINK} is a symlink to the project's .venv, "
            "which lives outside the bundle.\n"
        )

    print(f"Built {APP_DIR} ({'native' if native else 'shell'} launcher, "
          f"minimum macOS {MINIMUM_SYSTEM})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
