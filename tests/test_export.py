"""Checks for the export and built-in sample helpers.

Run with:  .venv/bin/python tests/test_export.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tifffile  # noqa: E402

from milkyway_stacker.export import (  # noqa: E402
    encode_video,
    ensure_extension,
    save_image,
    save_sequence,
    video_available,
)
from milkyway_stacker.samples import ensure_samples  # noqa: E402


def gradient(height: int = 80, width: int = 120) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    red = xx / max(1, width - 1)
    green = yy / max(1, height - 1)
    blue = 0.25 + 0.5 * (1.0 - red * 0.5)
    return np.stack([red, green, blue], axis=-1).astype(np.float32)


def luma(rgb: np.ndarray) -> np.ndarray:
    return (
        rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    ).astype(np.float32)


def read_rgb(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def test_image_formats() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        image = gradient(64, 96)
        metadata = "Nightscape unit-test metadata"

        tiff_path = save_image(
            image, os.path.join(tmp, "shot.jpg"), fmt="tiff", metadata=metadata
        )
        assert tiff_path.endswith(".tif"), tiff_path
        with tifffile.TiffFile(tiff_path) as handle:
            data = handle.asarray()
            description = handle.pages[0].description or ""
        assert data.shape == (64, 96, 3), data.shape
        assert data.dtype == np.uint16, data.dtype
        assert description.find(metadata) >= 0, description

        tiff8_path = save_image(image, os.path.join(tmp, "shot8"), fmt="tiff8")
        assert tiff8_path.endswith(".tif")
        with Image.open(tiff8_path) as handle:
            data8 = np.asarray(handle)
        assert data8.shape == (64, 96, 3)
        assert data8.dtype == np.uint8

        jpeg_path = save_image(
            image, os.path.join(tmp, "shot"), fmt="jpeg", quality=90,
            metadata=metadata,
        )
        assert jpeg_path.endswith(".jpg")
        with Image.open(jpeg_path) as handle:
            jpeg = np.asarray(handle.convert("RGB"))
            jpeg_exif = handle.getexif()
        assert jpeg.shape == (64, 96, 3)
        assert jpeg.dtype == np.uint8
        assert jpeg.min() >= 0 and jpeg.max() <= 255
        assert metadata in str(jpeg_exif.get(0x010E, ""))

        png_path = save_image(image, os.path.join(tmp, "shot.bmp"), fmt="png")
        assert png_path.endswith(".png")
        png = read_rgb(png_path)
        assert png.shape == (64, 96, 3)
        assert png.dtype == np.uint8
        assert png.max() > 0

        # Extensions are corrected rather than doubled up.
        assert ensure_extension("a.png", "tiff").endswith(".tif")
        assert ensure_extension("a", "jpeg").endswith(".jpg")
        assert ensure_extension("a.tif", "tiff8").endswith(".tif")
        assert ensure_extension("a.jpeg", "png").endswith(".png")
        print("  image formats: ok")


def test_resize() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        image = gradient(80, 100)
        small_path = save_image(
            image, os.path.join(tmp, "small"), fmt="png", resize_percent=50
        )
        small = read_rgb(small_path)
        assert small.shape == (40, 50, 3), small.shape
        print("  resize_percent: ok")


def test_color_space() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        grey = np.full((32, 32, 3), 0.5, np.float32)
        srgb_path = save_image(
            grey, os.path.join(tmp, "srgb"), fmt="tiff", color_space="srgb"
        )
        linear_path = save_image(
            grey, os.path.join(tmp, "linear"), fmt="tiff", color_space="linear"
        )
        with tifffile.TiffFile(srgb_path) as handle:
            srgb = handle.asarray().astype(np.float32) / 65535.0
        with tifffile.TiffFile(linear_path) as handle:
            linear = handle.asarray().astype(np.float32) / 65535.0
        assert abs(float(srgb.mean()) - 0.5) < 0.01, float(srgb.mean())
        assert float(linear.mean()) < float(srgb.mean()) * 0.65, (
            float(linear.mean()),
            float(srgb.mean()),
        )
        print("  colour space: ok")


def test_sequence() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        frames = (gradient(24, 32) * (0.2 + index * 0.2) for index in range(4))
        folder = os.path.join(tmp, "sequence")
        paths = save_sequence(frames, folder, fmt="png", prefix="Seq")
        assert len(paths) == 4
        names = [os.path.basename(path) for path in paths]
        assert names == [f"Seq_{index:05d}.png" for index in range(1, 5)], names
        for path in paths:
            assert os.path.isfile(path)
        print("  sequence numbering: ok")


def test_video() -> None:
    if not video_available():
        print("  video: skipped (ffmpeg not available)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        frames = [gradient(120, 160) for _ in range(12)]
        path = encode_video(iter(frames), os.path.join(tmp, "clip"), fps=12)
        assert path.endswith(".mp4"), path
        assert os.path.isfile(path)
        size = os.path.getsize(path)
        assert size > 1000, size
        print(f"  video: ok ({size} bytes)")


def test_samples() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, "samples")
        lights, darks, returned = ensure_samples(cache_dir=folder)
        assert returned == folder
        assert len(lights) == 36, len(lights)
        assert len(darks) == 3, len(darks)
        for path in lights + darks:
            assert os.path.isfile(path), path

        sizes = set()
        for path in (lights[0], lights[17], lights[-1], darks[0], darks[-1]):
            with Image.open(path) as image:
                sizes.add(image.size)
        assert sizes == {(1200, 800)}, sizes

        sky_box = (0, 0, 1200, 500)
        first = read_rgb(lights[0])[sky_box[1]:sky_box[3], sky_box[0]:sky_box[2]]
        second = read_rgb(lights[1])[sky_box[1]:sky_box[3], sky_box[0]:sky_box[2]]
        blur_first = cv2.GaussianBlur(luma(first), (0, 0), 2.0)
        blur_second = cv2.GaussianBlur(luma(second), (0, 0), 2.0)
        moved = int((np.abs(blur_first - blur_second) > 4.0).sum())
        assert moved > 500, moved

        airplane = luma(read_rgb(lights[12])[:560])
        previous = luma(read_rgb(lights[11])[:560])
        assert float(airplane.max()) > 200.0, float(airplane.max())
        streak = int((np.abs(airplane - previous) > 60.0).sum())
        assert streak > 30, streak

        # Darks contain the same fixed hot pixels as the lights.
        dark = read_rgb(darks[0])
        hot_positions = np.argwhere(luma(dark) > 0.55)
        assert len(hot_positions) >= 8, len(hot_positions)

        started = time.perf_counter()
        cached_lights, cached_darks, cached_folder = ensure_samples(cache_dir=folder)
        elapsed = time.perf_counter() - started
        assert cached_lights == lights
        assert cached_darks == darks
        assert cached_folder == folder
        assert elapsed < 2.0, elapsed
        print(f"  samples: ok ({len(lights)} lights, {len(darks)} darks, "
              f"cache {elapsed * 1000:.0f} ms)")


def main() -> None:
    print("Export tests")
    test_image_formats()
    test_resize()
    test_color_space()
    test_sequence()
    test_video()
    test_samples()
    print("ALL EXPORT TESTS PASSED")


if __name__ == "__main__":
    main()
