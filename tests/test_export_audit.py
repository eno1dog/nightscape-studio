"""Regression checks for the export / sequence / CLI audit fixes.

Covers the multiply trail blend on warp borders, non-destructive sequence
cleanup, headless frame classification, and the CLI/engine trail-blend menu.

Run with:  PYTHONPATH=. .venv/bin/python tests/test_export_audit.py
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from milkyway_stacker.align import Alignment  # noqa: E402
from milkyway_stacker.config import (  # noqa: E402
    TRAIL_BLENDS,
    DevelopSettings,
    StackSettings,
)
from milkyway_stacker.develop import render_preview  # noqa: E402
from milkyway_stacker.export import (  # noqa: E402
    ffmpeg_path,
    save_sequence,
    video_available,
)
from milkyway_stacker.sequence import iter_trail_buildup  # noqa: E402
from milkyway_stacker.trails import stack_trails  # noqa: E402

import stack_folder  # noqa: E402


def gradient(height: int = 24, width: int = 32) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    red = xx / max(1, width - 1)
    green = yy / max(1, height - 1)
    return np.stack([red, green, red * 0.5 + 0.25], axis=-1).astype(np.float32)


def test_multiply_warp_border() -> None:
    """A pixel no frame covered must not stay at multiply's neutral white."""
    h, w = 48, 96
    frames = [np.full((h, w, 3), 0.5, np.float32) for _ in range(2)]
    # Reference -> source shifts by +32 px, so the rightmost columns have no
    # source pixel at all: ``warp_tile`` marks them invalid.
    shift = Alignment(
        H=np.array([[1.0, 0.0, 32.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        kind="similarity",
    )
    settings = StackSettings(
        mode="trails", trail_blend="multiply", trail_align=True,
        trail_comet=False,
    )
    alpha = np.ones((h, w), np.float32)
    out, valid, _stats = stack_trails(
        frames, settings, alpha, transforms=[shift, shift])

    border = out[:, w - 4:]
    assert float(border.max()) < 1e-6, f"multiply border is white: {border.max()}"
    assert not bool(valid[:, w - 4:].any()), "border reported valid"
    # Covered pixels still multiply the real values.
    assert abs(float(out[0, 10].mean()) - 0.25) < 1e-4, out[0, 10]
    print("  multiply warp border: ok")


def test_sequence_cleanup_is_non_destructive() -> None:
    folder = os.path.join(tempfile.gettempdir(), "sequence-audit")
    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, "sequence")
        os.makedirs(folder)
        # Another project's frame, same prefix and format: the old cleanup
        # deleted every matching file above the new frame count.
        foreign = os.path.join(folder, "Nightscape_00007.png")
        with open(foreign, "wb") as handle:
            handle.write(b"another project")

        frames = [gradient() * (0.2 + 0.2 * index) for index in range(3)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            paths = save_sequence(frames, folder, fmt="png", prefix="Nightscape")
        assert len(paths) == 3
        assert any("numbered above" in str(w.message) for w in caught), [
            str(w.message) for w in caught]
        assert os.path.isfile(foreign), "save_sequence deleted a foreign frame"
        with open(foreign, "rb") as handle:
            assert handle.read() == b"another project"

        # A shorter re-run reports its leftovers instead of deleting them.
        logged: list[str] = []
        shorter = save_sequence(
            [gradient()], folder, fmt="png", prefix="Nightscape", log=logged.append)
        assert len(shorter) == 1
        assert os.path.isfile(foreign)
        assert os.path.isfile(os.path.join(folder, "Nightscape_00003.png"))
        assert len(logged) == 1 and "Nightscape" in logged[0], logged

        # Without a log callback the leftovers still surface as a warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_sequence([gradient()], folder, fmt="png", prefix="Nightscape")
        assert any("numbered above" in str(w.message) for w in caught), [
            str(w.message) for w in caught]
        assert os.path.isfile(foreign)
    print("  sequence cleanup stays non-destructive: ok")


def test_role_classification() -> None:
    role_for = stack_folder._role_for
    cases = [
        (("", "dark_001.nef"), "dark"),
        (("", "flat_0002.CR3"), "flat"),
        (("", "bias_01.fits"), "bias"),
        (("", "dark_DSC0123.NEF"), "dark"),
        (("", "biases_0001.fit"), "bias"),
        (("darks", "IMG_0001.NEF"), "dark"),
        (("flats", "IMG_0002.NEF"), "flat"),
        (("bias", "IMG_0003.NEF"), "bias"),
        (("Dark Frames", "IMG_0004.NEF"), "dark"),
        (("Dark Sky Park", "light_001.jpg"), "light"),
        (("Dark Sky Park", "DSC_0007.jpg"), "light"),
        (("", "Dark Sky Park 003.jpg"), "light"),
        (("", "dark sky park 004.CR2"), "light"),
        (("", "dark_sky_park_005.jpg"), "light"),
        (("Light Frames", "IMG_0005.jpg"), "light"),
        (("nightscape", "IMG_0006.jpg"), "light"),
    ]
    for arguments, expected in cases:
        got = role_for(*arguments)
        assert got == expected, (arguments, got, expected)
    print("  frame role classification: ok")


def test_trail_blend_choices_match_engine() -> None:
    parser = stack_folder.build_parser()
    action = next(a for a in parser._actions if a.dest == "trail_blend")
    assert tuple(action.choices) == tuple(TRAIL_BLENDS), action.choices

    for blend in TRAIL_BLENDS:
        parser.parse_args(["some-folder", "--trail-blend", blend])
        problems = StackSettings(mode="trails", trail_blend=blend).validate()
        assert not problems, (blend, problems)

    for invalid in ("screen", "maximum"):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(["some-folder", "--trail-blend", invalid])
        except SystemExit:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"argparse accepted unknown blend {invalid!r}")
    print("  trail blend menu matches the engine: ok")


def test_cli_scan_ignores_its_own_outputs() -> None:
    """A second --out run must not stack the first run's previews."""
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("IMG_0001.png", "IMG_0002.png"):
            with open(os.path.join(tmp, name), "wb") as handle:
                handle.write(b"light")
        # Outputs recorded by the first run, in the same folder.
        for name in ("single_frame.png", "stack_preview.png", "report.json"):
            with open(os.path.join(tmp, name), "wb") as handle:
                handle.write(b"output")
        with open(os.path.join(tmp, "report.json"), "w", encoding="utf-8") as f:
            f.write('{"outputs": {"preview": "%s", "single": "%s"}}' % (
                os.path.join(tmp, "stack_preview.png"),
                os.path.join(tmp, "single_frame.png")))
        excluded = stack_folder._previous_outputs(tmp)
        assert excluded == {"single_frame.png", "stack_preview.png"}, excluded
        scanned = stack_folder.scan_folder(tmp, exclude=excluded)
        assert len(scanned["light"]) == 2, scanned["light"]
        assert all(os.path.basename(p) not in excluded
                   for p in scanned["light"]), scanned["light"]

        # A destination subfolder is skipped entirely.
        out = os.path.join(tmp, "out")
        os.makedirs(out)
        with open(os.path.join(out, "IMG_0003.png"), "wb") as handle:
            handle.write(b"output")
        scanned = stack_folder.scan_folder(tmp, exclude=excluded,
                                           skip_dir=out)
        assert len(scanned["light"]) == 2, scanned["light"]

    # A calibration-only folder is refused instead of stacked as lights.
    with tempfile.TemporaryDirectory() as tmp:
        for index in range(3):
            with open(os.path.join(tmp, f"dark_{index:03d}.png"), "wb") as h:
                h.write(b"dark")
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(err):
            code = stack_folder.main([tmp, "--out", os.path.join(tmp, "out")])
        assert code == 2, code
        assert "No light frames" in err.getvalue(), err.getvalue()
    print("  CLI scan ignores its own outputs: ok")


def test_cli_auto_streak_flag() -> None:
    """The opt-in flag reaches StackSettings and its invalid modes are refused."""
    parser = stack_folder.build_parser()
    settings = stack_folder.build_settings(parser.parse_args(["frames"]))
    assert settings.auto_streaks is False
    settings = stack_folder.build_settings(
        parser.parse_args(["frames", "--remove-streaks"]))
    assert settings.auto_streaks is True

    trails = stack_folder.build_settings(
        parser.parse_args(["frames", "--mode", "trails", "--remove-streaks"]))
    assert any("star trails" in problem for problem in trails.validate())
    lapse = stack_folder.build_settings(
        parser.parse_args(["frames", "--remove-streaks", "--timelapse", "5"]))
    assert any("time-lapse" in problem for problem in lapse.validate())
    print("CLI auto-streak flag: ok")


def test_report_provenance_is_share_safe() -> None:
    names = stack_folder._provenance_names
    assert names(["/a/b/c.CR2", "/a/cal/darks/e.fits"]) == ["c.CR2", "e.fits"]
    print("  report provenance uses names: ok")


def test_movie_comet_matches_still_tail() -> None:
    """The exported movie must keep the still stack's faint comet floor."""
    from PIL import Image

    n = 40
    height = width = 16
    settings = StackSettings(
        mode="trails", trail_blend="lighten", trail_comet=True,
        trail_fade="end", trail_tail=1.0, trail_align=False, gap_fill=False,
    )
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for index in range(n):
            frame = np.zeros((height, width, 3), np.uint8)
            if index == 0:
                frame[5, 5] = 255      # only the oldest frame owns this pixel
            path = os.path.join(tmp, f"frame_{index:03d}.png")
            Image.fromarray(frame).save(path)
            paths.append(path)
            frames.append(frame.astype(np.float32) / 255.0)

        alpha = np.ones((height, width), np.float32)
        still_linear, _valid, _stats = stack_trails(frames, settings, alpha)
        develop = DevelopSettings()
        still = render_preview(
            still_linear, develop, sky_alpha=alpha)

        movie = None
        for movie in iter_trail_buildup(paths, settings, None, develop):
            pass

    assert movie is not None and movie.shape == still.shape, (
        None if movie is None else movie.shape, still.shape)
    delta = np.abs(movie.astype(np.int16) - still.astype(np.int16))
    assert int(delta.max()) <= 1, (
        f"movie and still comet tails differ by {int(delta.max())}/255")
    head = int(movie[5, 5].max())
    assert head > 0, "the oldest frame's 2 % floor disappeared from the movie"
    print("  comet movie matches the still tail: ok")


def test_ffmpeg_probe_is_consistent() -> None:
    found = ffmpeg_path()
    assert video_available() == (found is not None)
    if found is not None:
        assert os.path.isfile(found), found
        assert os.access(found, os.X_OK), found
    print("  ffmpeg probe: ok")


def main() -> None:
    print("Export audit tests")
    test_multiply_warp_border()
    test_sequence_cleanup_is_non_destructive()
    test_role_classification()
    test_cli_scan_ignores_its_own_outputs()
    test_cli_auto_streak_flag()
    test_report_provenance_is_share_safe()
    test_trail_blend_choices_match_engine()
    test_movie_comet_matches_still_tail()
    test_ffmpeg_probe_is_consistent()
    print("ALL EXPORT AUDIT TESTS PASSED")


if __name__ == "__main__":
    main()
