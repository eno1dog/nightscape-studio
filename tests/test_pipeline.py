"""End-to-end pipeline test using synthetic TIFF frames on disk."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import tifffile
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milkyway_stacker.config import StackSettings
from milkyway_stacker.mask import SkyMask
from milkyway_stacker.pipeline import (
    StackJob, run_job, estimate_stack, _stack_needs_memmap,
)
from milkyway_stacker.imageops import luma
from milkyway_stacker.rawio import decode_image
from tests.test_core import known_similarity, render_stars, to_u16


def save(path, arr):
    tifffile.imwrite(path, to_u16(arr), photometric="rgb")


def make_dataset(root: str):
    base = render_stars(600, 800, seed=31, n=220)
    h, w = base.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    vignette = (1.0 - 0.35 * np.clip(r2, 0, 1.5))[..., None]
    paths = []
    for i in range(6):
        ang = (i - 2.5) * 1.1
        frame = known_similarity(base, ang, (i - 2.5) * 9, (i - 2.5) * 5, 1.0, 60 + i)
        frame = np.clip(frame * vignette, 0, 1)
        p = os.path.join(root, f"star_{i:02d}.tif")
        save(p, frame)
        paths.append(p)

    # dark frames with hot pixels and a little fixed noise
    rng = np.random.default_rng(5)
    darks = []
    for i in range(4):
        d = rng.normal(0, 0.0008, (h, w, 3)).astype(np.float32)
        for _ in range(250):
            x, y = rng.integers(0, w), rng.integers(0, h)
            d[y, x] += rng.uniform(0.01, 0.06, 3)
        p = os.path.join(root, f"dark_{i:02d}.tif")
        save(p, np.clip(d, 0, 1))
        darks.append(p)

    # flat frames: pure vignetting with noise
    flats = []
    for i in range(3):
        f = np.clip(vignette * 0.7 + rng.normal(0, 0.002, (h, w, 3)), 0.02, 1)
        p = os.path.join(root, f"flat_{i:02d}.tif")
        save(p, f)
        flats.append(p)
    return paths, darks, flats


def test_gray_alpha_tiff(tmp_root: str):
    """A 2-channel (gray+alpha) TIFF must decode to RGB, not reach luma()."""
    h, w = 40, 60
    yy = np.linspace(0, 65535, h, dtype=np.uint16)[:, None]
    gray = np.repeat(yy, w, axis=1)
    alpha = np.full((h, w), 65535, np.uint16)
    path = os.path.join(tmp_root, "gray_alpha.tif")
    tifffile.imwrite(path, np.stack([gray, alpha], axis=2))
    arr, info = decode_image(path)
    assert arr.shape == (h, w, 3), arr.shape
    assert arr.dtype == np.uint16
    assert int(arr.max()) == int(gray.max())
    print("gray+alpha tiff:", arr.shape)


def test_memmap_cache_cleanup(tmp_root: str):
    """A failed or cancelled load must not strand the multi-GB frame cache."""
    import milkyway_stacker.pipeline as P
    from milkyway_stacker.pipeline import CancelledError, PipelineError

    made: list[str] = []
    real_mkdtemp = P.tempfile.mkdtemp
    real_memory = P._physical_memory

    def tracking_mkdtemp(*args, **kwargs):
        d = real_mkdtemp(*args, **kwargs)
        made.append(d)
        return d

    P.tempfile.mkdtemp = tracking_mkdtemp
    P._physical_memory = lambda: 1          # force the disk cache
    try:
        # one unreadable frame in the middle of a larger set is skipped rather
        # than aborting the whole stack
        paths, _, _ = make_dataset(tmp_root)
        bad = os.path.join(tmp_root, "broken.tif")
        with open(bad, "wb") as fh:
            fh.write(b"this is not a tiff")
        job = StackJob(star_paths=[paths[0], paths[1], bad],
                       base_index=0,
                       output_path=os.path.join(tmp_root, "withskip.tif"),
                       settings=StackSettings(), mask=SkyMask())
        result = run_job(job)
        assert result.stats["frames_used"] == 2, result.stats["frames_used"]
        assert os.path.isfile(os.path.join(tmp_root, "withskip.tif"))

        # ...but a set with no readable frame still fails cleanly
        job = StackJob(star_paths=[bad], base_index=0,
                       output_path=os.path.join(tmp_root, "never.tif"),
                       settings=StackSettings(), mask=SkyMask())
        try:
            run_job(job)
        except PipelineError:
            pass
        else:
            raise AssertionError("an all-corrupt set did not raise PipelineError")
        assert not any(os.path.exists(d) for d in made), (
            "frame cache left behind after a failed load", made)

        # and the same for a cancellation in the middle of the load
        made.clear()
        state = {"n": 0}

        def cancel():
            state["n"] += 1
            return state["n"] > 1

        job = StackJob(star_paths=paths, base_index=0,
                       output_path=os.path.join(tmp_root, "cancel2.tif"),
                       settings=StackSettings(), mask=SkyMask())
        try:
            run_job(job, cancel=cancel)
        except CancelledError:
            pass
        else:
            raise AssertionError("cancel did not raise CancelledError")
        assert made, "memmap path was never exercised on cancel"
        assert not any(os.path.exists(d) for d in made), (
            "frame cache left behind after a cancelled load", made)
    finally:
        P.tempfile.mkdtemp = real_mkdtemp
        P._physical_memory = real_memory
    print("memmap cache cleanup: ok")


def test_still_preview_matches_the_saved_curve():
    """A finished still preview must not add a stretch the file never gets."""
    from milkyway_stacker.imageops import apply_color_space
    from milkyway_stacker.pipeline import _preview
    yy, xx = np.mgrid[0:40, 0:60].astype(np.float32)
    linear = np.repeat((0.02 + 0.2 * yy / 40 + 0.05 * xx / 60)[..., None],
                       3, axis=2).astype(np.float32)
    got = _preview(linear, True).astype(np.float32) / 255.0
    want = apply_color_space(np.clip(linear, 0.0, 1.0), "srgb")
    assert float(np.max(np.abs(got - want))) < 1.5 / 255.0
    print("still preview matches the export curve: ok")


def test_base_survives_a_skipped_frame(tmp_root: str):
    """The chosen base must follow its file, not its old list position."""
    paths, _darks, _flats = make_dataset(tmp_root)
    with open(paths[1], "wb") as fh:
        fh.write(b"not an image")
    out = os.path.join(tmp_root, "base_stack.tif")
    job = StackJob(
        star_paths=paths, base_index=2, output_path=out,
        settings=StackSettings(method="select"),
    )
    logs = []
    res = run_job(job, log=logs.append)
    assert any("Skipped star_01.tif" in line for line in logs), logs
    assert res.stats["base"] == os.path.basename(paths[2]), (
        res.stats["base"], os.path.basename(paths[2]))
    print("base remap after a skipped frame: ok")


def test_bias_frames(tmp_root: str):
    """Bias frames must reach both the dark and the flat, and the lights."""
    paths, darks, flats = make_dataset(tmp_root)
    rng = np.random.default_rng(9)
    h, w = 600, 800
    bias = []
    for i in range(5):
        frame = np.clip(0.0015 + rng.normal(0, 0.0002, (h, w, 3)), 0, 1)
        p = os.path.join(tmp_root, f"bias_{i:02d}.tif")
        save(p, frame.astype(np.float32))
        bias.append(p)
    out = os.path.join(tmp_root, "bias_stack.tif")
    job = StackJob(
        star_paths=paths[:3], base_index=1,
        dark_paths=darks, flat_paths=flats, bias_paths=bias,
        output_path=out,
        settings=StackSettings(method="select", auto_brightness=True),
        keep_image=True,
    )
    logs = []
    run_job(job, log=logs.append)
    assert any("Master bias built" in line for line in logs), logs
    assert os.path.isfile(out)
    data = tifffile.imread(out)
    assert data.dtype == np.uint16 and data.shape == (h, w, 3)
    assert data.max() > 20000
    print("bias calibration wiring: ok")


def make_noisy_dataset(root: str, sigmas):
    """Identical scene, frames saved with different sensor noise."""
    base = render_stars(300, 400, seed=17, n=80)
    rng = np.random.default_rng(9)
    paths = []
    for i, sigma in enumerate(sigmas):
        frame = np.clip(
            base + rng.normal(0.0, sigma, base.shape).astype(np.float32), 0, 1)
        p = os.path.join(root, f"noise_{i:02d}.tif")
        save(p, frame)
        paths.append(p)
    return paths


def test_frame_weighting(root: str):
    paths = make_noisy_dataset(
        root, [0.0035, 0.0035, 0.0035, 0.0035, 0.0035, 0.011])
    logs: list[str] = []
    job = StackJob(
        star_paths=paths, base_index=0,
        output_path=os.path.join(root, "weighted.tif"),
        settings=StackSettings(method="select", frame_weight=True,
                               auto_brightness=False, hdr=False),
        mask=SkyMask(),
    )
    result = run_job(job, log=logs.append)
    stack = result.stats["stack"]
    assert stack.get("weighted") is True, stack
    assert stack["weight_max"] / stack["weight_min"] > 3.0, stack
    assert any("sky noise and star size" in line for line in logs), logs
    assert os.path.isfile(os.path.join(root, "weighted.tif"))

    # Every frame's report row carries the measured noise and the weight it
    # actually received (the noisier frame is last in the sequence).
    rows = result.stats["frames"]
    assert len(rows) == len(paths), rows
    assert all(row["noise"] > 0 for row in rows), rows
    assert all(row["weight"] > 0 for row in rows), rows
    assert rows[-1]["weight"] < rows[0]["weight"] * 0.5, rows

    # Off by default: the same job must not weight anything.
    plain = run_job(StackJob(
        star_paths=paths, base_index=0,
        output_path=os.path.join(root, "plain.tif"),
        settings=StackSettings(method="select",
                               auto_brightness=False, hdr=False),
        mask=SkyMask(),
    ), log=logs.append)
    assert not (plain.stats["stack"].get("weighted")), plain.stats["stack"]
    print("frame weighting is wired through the pipeline and off by default")


def test_live_preview(tmp_root: str):
    """The pipeline should hand back small, displayable frames mid-stack."""
    paths, _darks, _flats = make_dataset(tmp_root)
    shots: list[np.ndarray] = []
    job = StackJob(
        star_paths=paths,
        base_index=2,
        output_path=os.path.join(tmp_root, "live.tif"),
        settings=StackSettings(method="select", auto_brightness=False,
                               hdr=False),
        mask=SkyMask(),
    )
    result = run_job(job, on_preview=shots.append)
    assert 1 <= len(shots) <= 16, len(shots)
    for image in shots:
        assert image.dtype == np.uint8, image.dtype
        assert image.ndim == 3 and image.shape[2] == 3, image.shape
        assert max(image.shape[:2]) <= 1400, image.shape
        assert np.isfinite(image).all()
    assert result.preview is not None
    print("live preview:", len(shots), "frame(s)")


def test_memmap_budget_includes_working_planes():
    """A 60 MP select stack must cache to disk before the group planes OOM."""
    ram = 16 * 1024 ** 3
    select = StackSettings(method="select")
    # 60 MP, 19 frames: frames alone are ~6.9 GB, but the seven group planes
    # add ~8 GB, so the loader must stop holding everything resident.
    assert _stack_needs_memmap(19, 9504, 6336, select, ram) is True
    # A short 60 MP run still fits the 0.72 budget.
    assert _stack_needs_memmap(5, 9504, 6336, select, ram) is False
    # 22 MP / 10 frames is the measured case and must stay in memory.
    assert _stack_needs_memmap(10, 5760, 3840, select, ram) is False
    # Trails need fewer planes than select for the same pixels.
    trails = StackSettings(mode="trails", method="select")
    assert _stack_needs_memmap(60, 6000, 4000, trails, ram) is False
    print("memmap budget includes stack working planes")


def test_estimate_stack():
    """The preflight should scale with frame count, pixels and method."""
    settings = StackSettings(method="accumulate")
    gb, seconds = estimate_stack(20, 4000, 6000, settings)
    assert gb > 0 and seconds > 0
    select_gb, select_s = estimate_stack(
        20, 4000, 6000, StackSettings(method="select"))
    assert select_gb > gb, (gb, select_gb)
    assert select_s > seconds, (seconds, select_s)
    more_gb, more_s = estimate_stack(40, 4000, 6000, settings)
    assert more_gb > gb and more_s > seconds
    print("cost estimate:", f"{gb:.1f} GB", f"{seconds:.0f} s")


def test_fits_export_is_the_linear_plate(paths, darks, flats, tmp_root: str):
    """FITS is the interchange master: it must not carry the display finish."""
    from milkyway_stacker.fitsio import read_fits

    out = os.path.join(tmp_root, "linear_master.fits")
    settings = StackSettings(
        method="select", output_format="fits", color_space="linear",
        auto_brightness=True, hdr=True,
    )
    job = StackJob(
        star_paths=paths[:3], base_index=1,
        dark_paths=darks, flat_paths=flats, output_path=out,
        settings=settings, keep_image=True,
    )
    res = run_job(job)
    assert res.linear_image is not None and res.image is not None
    data, header = read_fits(out)
    want = np.clip(res.linear_image.astype(np.float32), 0.0, 1.0)
    assert data.shape == want.shape, (data.shape, want.shape)
    err = float(np.max(np.abs(data - want)))
    assert err < 2e-6, f"FITS is not the linear plate (max err {err})"
    # The finished look is deliberately different; otherwise this test would
    # pass even if the enhanced copy were written.
    delta = float(np.mean(np.abs(res.image - res.linear_image)))
    assert delta > 1e-3, f"enhancements did not change the image ({delta})"
    assert int(header.get("BITPIX")) == -32
    print("FITS export is the linear plate: ok")


def test_auto_streaks_are_removed():
    """The opt-in setting must run before alignment and report the frames."""
    with tempfile.TemporaryDirectory() as root:
        paths, darks, flats = make_dataset(root)
        image = tifffile.imread(paths[2]).astype(np.float32)
        h, w = image.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        line = np.abs(yy - (0.15 * h + 0.35 * xx)) < 1.5
        line &= (xx > 0.1 * w) & (xx < 0.9 * w)
        image[line] = 65535.0
        tifffile.imwrite(
            paths[2], np.clip(image, 0, 65535).astype(np.uint16),
            photometric="rgb")

        settings = StackSettings(
            method="select", auto_streaks=True,
            auto_brightness=False, hdr=False)
        job = StackJob(
            star_paths=paths, base_index=2, dark_paths=darks,
            flat_paths=flats,
            output_path=os.path.join(root, "auto_streaks.tif"),
            settings=settings, mask=SkyMask(),
        )
        logs: list[str] = []
        run_job(job, log=logs.append)
        assert any("Removed satellite or aircraft trails" in line
                   for line in logs), logs
        assert os.path.isfile(job.output_path)
        print("automatic satellite removal: ok")


def test_local_norm_runs_end_to_end(root: str):
    """The opt-in background match must reach the stack and report itself."""
    src, _, _ = make_dataset(root)
    ln_dir = os.path.join(root, "localnorm")
    os.makedirs(ln_dir, exist_ok=True)
    h, w = 600, 800
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    paths = []
    for i, path in enumerate(src):
        img = tifffile.imread(path).astype(np.float32) / 65535.0 + 0.015
        if i >= 3:
            # A different twilight gradient on the later frames.
            amp = 0.002 * (i - 2)
            img = img + (amp * xx / w + 0.5 * amp * yy / h)[..., None]
        q = os.path.join(ln_dir, f"ln_{i:02d}.tif")
        save(q, np.clip(img, 0.0, 1.0))
        paths.append(q)

    def run(local_norm: bool):
        settings = StackSettings(
            mode="stars", method="accumulate", local_norm=local_norm,
            quality_screen=False, auto_brightness=False, hdr=False)
        job = StackJob(star_paths=paths, base_index=2, settings=settings,
                       mask=SkyMask(), keep_image=True)
        logs: list[str] = []
        result = run_job(job, log=logs.append)
        assert result.linear_image is not None
        return result.linear_image, logs

    def corner_step(image: np.ndarray) -> float:
        y = luma(image)
        return abs(float(np.median(y[:120, :120]))
                   - float(np.median(y[-120:, -120:])))

    plain, _ = run(False)
    fixed, logs = run(True)
    assert any("Normalised the sky background" in line for line in logs), logs
    before = corner_step(plain)
    after = corner_step(fixed)
    assert before > 0.001, before
    assert after < 0.3 * before, (before, after)
    print(f"local background normalisation: corner step "
          f"{before:.4f} -> {after:.4f}")


def main():
    with tempfile.TemporaryDirectory() as root:
        paths, darks, flats = make_dataset(root)
        test_gray_alpha_tiff(root)
        test_memmap_cache_cleanup(root)
        test_still_preview_matches_the_saved_curve()
        test_base_survives_a_skipped_frame(root)
        test_fits_export_is_the_linear_plate(paths, darks, flats, root)
        test_bias_frames(root)
        test_frame_weighting(root)
        test_live_preview(root)
        test_estimate_stack()
        test_memmap_budget_includes_working_planes()
        test_auto_streaks_are_removed()
        test_local_norm_runs_end_to_end(root)
        out = os.path.join(root, "stacked.tif")
        mask = SkyMask(kind="gradient", line=0.72, gradient=0.08)
        settings = StackSettings(
            method="select",
            auto_brightness=True,
            hdr=True,
            light_pollution="uneven",
            light_pollution_strength=0.45,
            enhance_stars=True,
            enhance_strength=0.4,
            reduce_dynamic_noise=True,
            unify_exposure=True,
            distortion="complex",
        )
        job = StackJob(
            star_paths=paths,
            base_index=2,
            dark_paths=darks,
            flat_paths=flats,
            output_path=out,
            settings=settings,
            mask=mask,
            keep_image=True,
        )
        logs = []
        prog = []
        res = run_job(job, progress=lambda f, m: prog.append(f), log=logs.append)
        print("\n".join(logs))
        print("preview", res.preview.shape, res.preview.dtype)
        print("stats", {k: v for k, v in res.stats.items() if k != "stack"})
        print("output", res.output_paths)
        assert res.output_paths and os.path.isfile(out), "output file missing"
        data = tifffile.imread(out)
        print("output tiff", data.shape, data.dtype, int(data.min()), int(data.max()))
        assert data.dtype == np.uint16
        assert data.shape == (600, 800, 3)
        assert data.max() > 20000, "output is unexpectedly dark"
        assert 0.0 <= min(prog) and max(prog) <= 1.0

        # The timing report drives the log line and the benchmark summary; a
        # missing key used to mean a silently absent phase in both.
        for key in ("decode", "segment", "detect", "align", "stack",
                    "enhance", "total"):
            assert key in res.stats["timings"], (key, res.stats["timings"])
            assert res.stats["timings"][key] >= 0.0

        # preview run (must not write anything)
        pjob = StackJob(
            star_paths=paths,
            base_index=2,
            dark_paths=darks,
            flat_paths=flats,
            settings=settings,
            mask=mask,
            preview=True,
        )
        pres = run_job(pjob)
        print("preview-only", pres.preview.shape, pres.output_paths)
        assert pres.output_paths == []
        assert pres.preview.shape[2] == 3

        # ---------------------------------------------------------- PNG input
        png_paths = []
        for i, p in enumerate(paths):
            frame = tifffile.imread(p)
            pp = os.path.join(root, f"png_{i:02d}.png")
            if i == 0:
                # mix in an 8-bit PNG to cover both bit depths
                frame = (frame / 257).astype(np.uint8)
            cv2.imwrite(pp, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            png_paths.append(pp)
        one, _ = decode_image(png_paths[0])
        sixteen, _ = decode_image(png_paths[1])
        assert one.dtype == np.uint16 and one.shape == (600, 800, 3)
        assert sixteen.dtype == np.uint16 and sixteen.shape == (600, 800, 3)
        assert np.unique(sixteen).size > 64, "16-bit PNG detail was truncated"

        png_out = os.path.join(root, "png_stack.tif")
        png_settings = StackSettings(method="accumulate",
                                     auto_brightness=False, hdr=False)
        png_job = StackJob(star_paths=png_paths, base_index=2,
                           output_path=png_out, settings=png_settings, mask=mask)
        run_job(png_job)
        png_data = tifffile.imread(png_out)
        assert png_data.shape == (600, 800, 3) and png_data.dtype == np.uint16
        assert int(png_data.max()) > 1000
        print("png stack", png_data.shape, png_data.dtype, int(png_data.max()))

        # align-only export
        adir = os.path.join(root, "aligned")
        settings_a = StackSettings(method="align_only")
        ajob = StackJob(star_paths=paths, base_index=2, output_path=adir,
                        settings=settings_a, mask=mask)
        ares = run_job(ajob)
        print("align-only files", len(ares.output_paths))
        assert len(ares.output_paths) == len(paths)
        assert all(os.path.isfile(p) for p in ares.output_paths)

        # time-lapse
        tl_out = os.path.join(root, "tl.tif")
        s_tl = StackSettings(method="select", timelapse=True, timelapse_frames=4,
                             auto_brightness=False, hdr=False)
        tjob = StackJob(star_paths=paths, base_index=2, output_path=tl_out,
                        settings=s_tl, mask=mask)
        tres = run_job(tjob)
        print("timelapse files", [os.path.basename(p) for p in tres.output_paths])
        assert len(tres.output_paths) == len(paths) - 4 + 1

        # cancellation is reported as a clean CancelledError
        from milkyway_stacker.pipeline import CancelledError
        cjob = StackJob(star_paths=paths, base_index=2,
                        output_path=os.path.join(root, "cancel.tif"),
                        settings=StackSettings(), mask=mask)
        try:
            run_job(cjob, cancel=lambda: True)
        except CancelledError:
            pass
        else:
            raise AssertionError("cancelled job did not raise CancelledError")

        # Cancelling after decoding starts (during sky segmentation) must also
        # surface as CancelledError, not leak InterruptedError as a failure.
        mid = {"cancelled": False}

        def mid_progress(frac, _message):
            if frac >= 0.30:
                mid["cancelled"] = True

        mid_settings = StackSettings(auto_segment=True, auto_brightness=False,
                                     hdr=False)
        mid_job = StackJob(star_paths=paths, base_index=2,
                           output_path=None, settings=mid_settings,
                           mask=SkyMask(), keep_image=False)
        try:
            run_job(mid_job, progress=mid_progress,
                    cancel=lambda: mid["cancelled"])
        except CancelledError:
            pass
        else:
            raise AssertionError("mid-run cancel did not raise CancelledError")

        # merge pixels halves the output
        m_out = os.path.join(root, "merged.tif")
        s_m = StackSettings(method="accumulate", merge_pixels=True,
                            auto_brightness=False, hdr=False)
        mjob = StackJob(star_paths=paths, base_index=2, output_path=m_out,
                        settings=s_m, mask=mask)
        run_job(mjob)
        md = tifffile.imread(m_out)
        print("merged", md.shape)
        assert md.shape[0] == 300 and md.shape[1] == 400

        print("\nALL PIPELINE TESTS PASSED")


if __name__ == "__main__":
    main()
