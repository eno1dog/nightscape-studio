"""Time-lapse tests: per-step alignment, locked foreground, resume, tone.

Run with:  PYTHONPATH=. .venv/bin/python tests/test_timelapse.py
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.align import Alignment
from milkyway_stacker.config import StackSettings
from milkyway_stacker.develop import preset_settings
from milkyway_stacker.mask import SkyMask
from milkyway_stacker.pipeline import StackJob, run_job
from milkyway_stacker.stack import build_ground_plate, stack_images
from milkyway_stacker.stars import detect_stars
from tests.test_core import known_similarity, render_stars, to_u16
from tests.test_pipeline import make_dataset

_TEMP_DIRS: list[str] = []


def _tempdir() -> str:
    """A scratch directory that is removed when the test script exits."""
    path = tempfile.mkdtemp(prefix="nightscape-tl-")
    _TEMP_DIRS.append(path)
    return path


@atexit.register
def _cleanup_temp_dirs() -> None:
    for path in _TEMP_DIRS:
        shutil.rmtree(path, ignore_errors=True)
    _TEMP_DIRS.clear()


def split_angle(H: np.ndarray) -> float:
    H = np.asarray(H, np.float64)
    return float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))


def _timelapse_job(root: str, lights, sky: str, frames: int = 3,
                   video: bool = False) -> tuple[StackJob, str]:
    out = os.path.join(root, "tl", f"seq_{sky}.tif")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    settings = StackSettings(
        mode="stars", method="select",
        timelapse=True, timelapse_frames=frames, timelapse_sky=sky,
        timelapse_video=video, auto_brightness=False, hdr=False,
    )
    job = StackJob(
        star_paths=lights, base_index=2, output_path=out,
        settings=settings, keep_image=True,
        develop=preset_settings("Deep Sky"),
    )
    return job, out


def _read_sequence(paths, inset: int = 0) -> list[np.ndarray]:
    """Read saved steps.

    The pipeline already crops each saved frame, so ``inset`` is accepted only
    to keep old call sites readable and is deliberately not applied again.
    """
    images = []
    for path in paths:
        data = tifffile.imread(path).astype(np.float32) / 65535.0
        if data.ndim == 2:
            data = np.repeat(data[..., None], 3, axis=2)
        images.append(data)
    return images


# ------------------------------------------------------------------ alignment
def test_relative_to_matches_direct_composition() -> None:
    base = render_stars(500, 640, seed=11, n=180)
    frames = [
        np.clip(known_similarity(base, (i - 2.0) * 1.5, (i - 2.0) * 8,
                                 (i - 2.0) * 3, 1.0, 30 + i), 0, 1)
        for i in range(5)
    ]
    from milkyway_stacker.align import estimate_alignment

    alpha = np.ones(base.shape[:2], np.float32)
    stars = [detect_stars(f, alpha, max_stars=250, max_dim=1000)
             for f in frames]
    transforms = [
        estimate_alignment(stars[2], s, (500, 640), (500, 640),
                           mode="rotation")
        for s in stars
    ]
    points = np.array([[0.0, 0.0], [639.0, 0.0],
                       [0.0, 499.0], [639.0, 499.0]])
    for index in range(len(frames)):
        relative = transforms[index].relative_to(transforms[2])
        direct = relative.map_points(points)
        qx, qy, _ = transforms[2].inverse_xy(points[:, 0], points[:, 1])
        cx, cy, _ = transforms[index].map_xy(qx, qy)
        err = np.max(np.abs(direct - np.stack([cx, cy], axis=1)))
        assert err < 1e-6, f"frame {index}: composition error {err}"
    same = transforms[2].relative_to(transforms[2])
    assert np.max(np.abs(same.map_points(points) - points)) < 1e-9


# ------------------------------------------------------------------ pipeline
def test_base_identity_is_recomposed_into_a_real_displacement() -> None:
    """The base frame is stored as ``kind="identity"``; relative_to must not
    hand that label to a transform that actually translates the frame."""
    from milkyway_stacker.align import identity_alignment, kind_for_matrix

    base = identity_alignment()
    other = Alignment(
        H=np.array([[1.0, 0.0, 40.0], [0.0, 1.0, 15.0], [0.0, 0.0, 1.0]]),
        kind="similarity",
    )
    relative = base.relative_to(other)
    assert relative.kind != "identity", "a translated transform kept the label"
    assert not relative.is_identity(), "the warp fast path would skip it"
    moved = relative.map_points(np.array([[0.0, 0.0]]))[0]
    error = float(np.max(np.abs(moved - np.array([-40.0, -15.0]))))
    assert error < 1e-9, f"base recomposition moved by {moved} ({error})"
    assert kind_for_matrix(np.eye(3)) == "identity"
    assert kind_for_matrix(other.H) == "similarity"


def test_moving_sky_keeps_the_natural_rotation() -> None:
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, _ = _timelapse_job(root, lights, "moving")
    result = run_job(job, log=lambda message: None)
    inset = int(result.stats["stack"]["inset"])
    images = _read_sequence(result.output_paths, inset)
    assert len(images) == 4
    assert inset > 0, "a moving-sky sequence must trim its rotating corners"
    # The pipeline crops each saved frame once.  If the saved size matches the
    # canvas minus the inset, the file really is the trimmed frame (a second
    # crop, or none at all, would show up here).
    assert images[0].shape[:2] == (600 - 2 * inset, 800 - 2 * inset), (
        f"saved {images[0].shape[:2]} for a 600x800 canvas with inset {inset}")
    # Inspect the saved border: an untrimmed warp leaves a black wedge at the
    # rotating corners, so the outer ring must still contain sky signal.
    ring = np.concatenate([
        images[0][0, :, :].ravel(), images[0][-1, :, :].ravel(),
        images[0][:, 0, :].ravel(), images[0][:, -1, :].ravel(),
    ])
    assert float(ring.max()) > 0.02, "the saved border is an unwarped black band"
    angle = split_angle(_fit(images[0], images[-1]))
    # The synthetic set rotates 1.1 deg per frame over six frames.
    assert 2.0 < abs(angle) < 4.5, f"moving-sky rotation was {angle:.2f} deg"


def test_fixed_sky_locks_the_stars() -> None:
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, _ = _timelapse_job(root, lights, "fixed")
    result = run_job(job, log=lambda message: None)
    inset = int(result.stats["stack"]["inset"])
    assert inset == 0
    images = _read_sequence(result.output_paths, 0)
    angle = split_angle(_fit(images[0], images[-1]))
    assert abs(angle) < 0.15, f"fixed-field rotation was {angle:.2f} deg"


def test_resume_skips_finished_steps() -> None:
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, out = _timelapse_job(root, lights, "moving")
    first = run_job(job, log=lambda message: None)
    assert len(first.output_paths) == 4
    manifest_path = os.path.splitext(out)[0] + "_timelapse.json"
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    assert manifest["completed"] == [1, 2, 3, 4]
    os.utime(first.output_paths[0], (1, 1))
    times = [os.path.getmtime(path) for path in first.output_paths]
    second = run_job(job, log=lambda message: None)
    assert second.stats["stack"]["resumed"] is True
    # Finished frames are not rewritten; only the final frame is re-rendered
    # so the window still has a preview and a develop source.
    assert os.path.getmtime(second.output_paths[0]) == 1
    assert all(
        os.path.getmtime(path) == times[index]
        for index, path in enumerate(second.output_paths[:-1])
    )


def test_time_lapse_tone_is_stable() -> None:
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    # A real night sky sits on a skyglow pedestal, not on black.  Without one,
    # the synthetic frames' clipped read noise changes the background level
    # from window to window and would test the data set, not the pipeline.
    for path in lights:
        data = tifffile.imread(path).astype(np.float32) / 65535.0
        data = np.clip(data + 0.02, 0.0, 1.0)
        tifffile.imwrite(path, to_u16(data), photometric="rgb")
    out = os.path.join(root, "tl", "tone.tif")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    settings = StackSettings(
        mode="stars", method="select", timelapse=True, timelapse_frames=3,
        timelapse_sky="fixed", timelapse_video=False,
        auto_brightness=False, hdr=False,
    )
    develop = preset_settings("Deep Sky")
    develop.auto_stretch = True
    job = StackJob(star_paths=lights, base_index=2, output_path=out,
                   settings=settings, keep_image=True, develop=develop)
    result = run_job(job, log=lambda message: None)
    images = _read_sequence(result.output_paths, 0)
    medians = [float(np.median(image[..., 1])) for image in images]
    spread = max(medians) - min(medians)
    assert spread < 0.006, f"sequence brightness spread {spread:.4f}"


def test_one_shared_ground_plate() -> None:
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    arrays = [
        tifffile.imread(path).astype(np.float32) / 65535.0 for path in lights
    ]
    h, w = arrays[0].shape[:2]
    # Paint a static foreground in the bottom third and mark it as ground.
    yy, xx = np.mgrid[0:h, 0:w]
    texture = (np.sin(xx / 11.0) * np.cos(yy / 17.0) * 0.18 + 0.12)
    foreground = np.repeat(texture[..., None], 3, axis=2).astype(np.float32)
    for frame in arrays:
        frame[h * 2 // 3:, :, :] = foreground[h * 2 // 3:, :, :]
    for index, path in enumerate(lights):
        tifffile.imwrite(path, to_u16(arrays[index]), photometric="rgb")

    alpha = np.ones((h, w), np.float32)
    alpha[h * 2 // 3:, :] = 0.0
    plate = build_ground_plate(arrays, centre=2, count=3)
    settings = StackSettings(mode="stars", method="freeze")
    outputs = []
    for start in (0, 3):
        subset = [Alignment()] * 3
        out, _, _ = stack_images(
            arrays[start:start + 3], subset, settings, alpha,
            cancel=lambda: False, ground_plate=plate,
        )
        outputs.append(out)
    diff = np.abs(outputs[0][h * 3 // 4:] - outputs[1][h * 3 // 4:])
    assert float(diff.max()) < 1e-6, (
        f"shared plate moved: max foreground delta {float(diff.max())}"
    )


def test_pipeline_locks_the_foreground() -> None:
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    h, w = 600, 800
    xx = np.mgrid[0:h, 0:w][1]
    yy = np.mgrid[0:h, 0:w][0]
    texture = (0.10 + 0.07 * np.sin(xx / 13.0) * np.cos(yy / 19.0))
    band = np.repeat(texture[..., None], 3, axis=2).astype(np.float32)
    for path in lights:
        data = tifffile.imread(path).astype(np.float32) / 65535.0
        data[h * 3 // 4:, :, :] = band[h * 3 // 4:, :, :]
        tifffile.imwrite(path, to_u16(data), photometric="rgb")

    for method in ("freeze", "select"):
        out = os.path.join(root, "tl", f"ground_{method}.tif")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        settings = StackSettings(
            mode="milky", method=method, auto_segment=False,
            auto_brightness=False, hdr=False, timelapse=True,
            timelapse_frames=3, timelapse_sky="moving", timelapse_video=False,
        )
        job = StackJob(
            star_paths=lights, base_index=2, output_path=out, settings=settings,
            mask=SkyMask(kind="boundary", line=0.75), keep_image=True,
            develop=preset_settings("Deep Sky"),
        )
        result = run_job(job, log=lambda message: None)
        inset = int(result.stats["stack"]["inset"])
        images = _read_sequence(result.output_paths, inset)
        ground = [image[int(image.shape[0] * 0.82):] for image in images]
        for index in range(1, len(ground)):
            delta = np.abs(ground[0] - ground[index])
            peak = float(delta.max())
            mean = float(delta.mean())
            # The linear plate is bit-identical (checked with a neutral
            # develop).  The last few tenths of a percent, up to ~0.6 % at a
            # few isolated pixels, come from global display stages whose
            # adaptive denoise/sharpen statistics see a different sky each
            # step.  That is well below a visible flicker (and below 2/255).
            assert peak < 0.008 and mean < 0.001, (
                f"{method}: foreground moved between step 1 and {index + 1}: "
                f"peak {peak:.5f}, mean {mean:.5f}"
            )


def test_edited_input_re_renders_the_sequence() -> None:
    """Changing a frame's pixels must not resume stacks made from the old one."""
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, _ = _timelapse_job(root, lights, "fixed")
    first = run_job(job, log=lambda message: None)
    assert first.stats["stack"]["resumed"] is False

    # Same path and dimensions, different pixels: "replace the frame" in place.
    changed = tifffile.imread(lights[1]).astype(np.int32) + 100
    tifffile.imwrite(
        lights[1], np.clip(changed, 0, 65535).astype(np.uint16),
        photometric="rgb")

    second = run_job(job, log=lambda message: None)
    assert second.stats["stack"]["resumed"] is False, (
        "a frame edited in place resumed stacks made from the old pixels")
    assert second.stats["stack"]["groups"] == 4, second.stats["stack"]
    stamps = [os.stat(path).st_mtime_ns for path in first.output_paths]
    assert all(os.stat(path).st_mtime_ns >= stamps[index]
               for index, path in enumerate(second.output_paths))


def test_stale_cleanup_only_touches_recorded_outputs() -> None:
    """A shorter re-run may remove its own old frames, never a user's file."""
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, out = _timelapse_job(root, lights, "fixed", frames=3)
    first = run_job(job, log=lambda message: None)
    assert len(first.output_paths) == 4
    folder = os.path.dirname(out)
    foreign = os.path.join(folder, "user_0004.tif")
    with open(foreign, "wb") as handle:
        handle.write(b"not ours")

    job.settings.timelapse_frames = 5
    second = run_job(job, log=lambda message: None)
    assert len(second.output_paths) == 2
    assert os.path.isfile(foreign), "a user file was deleted as a stale frame"
    with open(foreign, "rb") as handle:
        assert handle.read() == b"not ours"
    assert not os.path.isfile(first.output_paths[-1]), (
        "the earlier run's own stale frame survived")


def test_corrupt_manifest_completion_is_recovered() -> None:
    """An out-of-range manifest value must re-render, not abort the job."""
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, out = _timelapse_job(root, lights, "moving")
    run_job(job, log=lambda message: None)
    manifest_path = os.path.splitext(out)[0] + "_timelapse.json"
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    manifest["completed"] = [1, float("inf")]
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle)          # Infinity is deliberately invalid
    result = run_job(job, log=lambda message: None)
    assert len(result.output_paths) == 4
    assert all(os.path.isfile(path) for path in result.output_paths)


def test_resume_ignores_inert_settings_and_rejects_real_changes() -> None:
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, _ = _timelapse_job(root, lights, "moving")
    from milkyway_stacker.pipeline import _timelapse_fingerprint

    settings = job.settings
    develop = job.develop
    base = _timelapse_fingerprint(job, settings, develop, 3, 4)
    # Options replaced by the Develop profile must not force a re-render.
    settings.hdr = not settings.hdr
    settings.auto_brightness = not settings.auto_brightness
    settings.enhance_stars = not settings.enhance_stars
    assert _timelapse_fingerprint(job, settings, develop, 3, 4) == base
    # A real change to the look must invalidate the saved steps.
    develop.whole.exposure += 1.0
    assert _timelapse_fingerprint(job, settings, develop, 3, 4) != base


def test_resume_after_cancel_finishes_the_sequence() -> None:
    from milkyway_stacker.pipeline import CancelledError

    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, out = _timelapse_job(root, lights, "moving")
    manifest_path = os.path.splitext(out)[0] + "_timelapse.json"

    def cancel_after_two() -> bool:
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return False
        return len(data.get("completed", [])) >= 2

    try:
        run_job(job, cancel=cancel_after_two, log=lambda message: None)
    except CancelledError:
        pass
    else:  # pragma: no cover - the callback must fire
        raise AssertionError("the job was never cancelled")

    with open(manifest_path, encoding="utf-8") as handle:
        partial = json.load(handle)["completed"]
    assert 1 <= len(partial) < 4, f"partial run saved {partial}"

    second = run_job(job, log=lambda message: None)
    assert second.stats["stack"]["resumed"] is True
    assert len(second.output_paths) == 4
    assert all(os.path.isfile(path) for path in second.output_paths)
    # The manifest is written atomically; no scratch file may survive.
    folder = os.path.dirname(manifest_path)
    leftovers = [name for name in os.listdir(folder) if name.endswith(".part")]
    assert not leftovers, f"atomic write left {leftovers} behind"


def test_changed_develop_re_renders_every_step() -> None:
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, _ = _timelapse_job(root, lights, "fixed")
    first = run_job(job, log=lambda message: None)
    stamps = [os.stat(path).st_mtime_ns for path in first.output_paths]

    job.develop.whole.exposure += 1.0
    second = run_job(job, log=lambda message: None)
    assert second.stats["stack"]["resumed"] is False, (
        "a changed Develop profile resumed stale frames")
    assert all(
        os.stat(path).st_mtime_ns >= stamps[index]
        for index, path in enumerate(second.output_paths)
    )


def test_movie_is_encoded_from_the_saved_steps() -> None:
    from milkyway_stacker.export import ffmpeg_path, video_available

    if not video_available():
        print("  (ffmpeg is not installed; movie check skipped)")
        return
    root = _tempdir()
    lights, _, _ = make_dataset(root)
    job, _ = _timelapse_job(root, lights, "fixed", video=True)
    result = run_job(job, log=lambda message: None)
    video = result.stats["stack"]["video"]
    assert video and os.path.isfile(video), "the movie was not written"
    assert os.path.getsize(video) > 1000, "the movie is empty"
    ffprobe = os.path.join(os.path.dirname(ffmpeg_path()), "ffprobe")
    if not os.path.isfile(ffprobe):
        return
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", video],
        capture_output=True, text=True, check=False,
    )
    assert probe.returncode == 0, f"ffprobe could not read the movie: {probe.stderr}"
    frames = int((probe.stdout.strip() or "0").splitlines()[0])
    assert frames == len(result.output_paths), (
        f"movie has {frames} frames, sequence has {len(result.output_paths)}")


def _fit(first: np.ndarray, last: np.ndarray):
    from milkyway_stacker.align import estimate_alignment

    alpha = np.ones(first.shape[:2], np.float32)
    a = detect_stars(first, alpha, max_stars=250, max_dim=1200)
    b = detect_stars(last, alpha, max_stars=250, max_dim=1200)
    al = estimate_alignment(a, b, first.shape[:2], last.shape[:2],
                            mode="rotation")
    return al.H


def main() -> None:
    test_relative_to_matches_direct_composition()
    print("relative_to composition: ok")
    test_base_identity_is_recomposed_into_a_real_displacement()
    print("base identity recomposed: ok")
    test_moving_sky_keeps_the_natural_rotation()
    print("moving sky keeps rotation: ok")
    test_fixed_sky_locks_the_stars()
    print("fixed sky locks stars: ok")
    test_resume_skips_finished_steps()
    test_edited_input_re_renders_the_sequence()
    test_stale_cleanup_only_touches_recorded_outputs()
    test_corrupt_manifest_completion_is_recovered()
    print("resume skips finished steps: ok")
    test_resume_ignores_inert_settings_and_rejects_real_changes()
    print("fingerprint ignores inert settings: ok")
    test_resume_after_cancel_finishes_the_sequence()
    print("resume after cancel: ok")
    test_changed_develop_re_renders_every_step()
    print("changed develop re-renders: ok")
    test_movie_is_encoded_from_the_saved_steps()
    print("movie encode: ok")
    test_time_lapse_tone_is_stable()
    print("time-lapse tone stable: ok")
    test_one_shared_ground_plate()
    print("shared ground plate: ok")
    test_pipeline_locks_the_foreground()
    print("pipeline locks foreground: ok")
    print("ALL TIMELAPSE TESTS PASSED")


if __name__ == "__main__":
    main()
