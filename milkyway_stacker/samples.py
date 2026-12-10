"""Generate the built-in synthetic demo sequence.

The samples are a self-contained nightscape: a rotating star field, a soft
Milky Way, a static mountain-and-tree silhouette, a warm cabin window, an
airplane and satellite in two frames, sensor noise and a handful of hot
pixels.  Matching dark frames make the demo usable with the calibration
pipeline.

Everything is rendered one frame at a time and cached as 8-bit PNGs in the
user's Application Support folder.  A ``.complete`` marker makes later calls
essentially free.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable

import cv2
import numpy as np

from .config import APP_NAME
from .imageops import apply_color_space


ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

WIDTH = 1200
HEIGHT = 800
LIGHT_FRAMES = 36
DARK_FRAMES = 3

SAMPLE_VERSION = "v3"
MARKER_NAME = ".complete"

_SEED = 20240607
_HOT_SEED = 424242

# A celestial pole just below the bottom of the frame.  Stars circle it, so
# their dots form long dotted arcs once the sequence is stacked.
_POLE = (WIDTH * 0.5, HEIGHT * 1.22)

_SKY_BOTTOM = HEIGHT * 0.74
_HORIZON = int(round(HEIGHT * 0.74))


def _default_cache_dir() -> str:
    return os.path.join(
        os.path.expanduser("~/Library/Application Support"),
        APP_NAME,
        "Samples",
        SAMPLE_VERSION,
    )


def _sample_names() -> tuple[list[str], list[str]]:
    lights = [f"light_{index:05d}.png" for index in range(1, LIGHT_FRAMES + 1)]
    darks = [f"dark_{index:05d}.png" for index in range(1, DARK_FRAMES + 1)]
    return lights, darks


def _check_cancel(cancel: CancelFn | None) -> None:
    if cancel is not None and cancel():
        raise InterruptedError("Sample generation cancelled.")


def _report(progress: ProgressFn | None, frac: float, message: str) -> None:
    if progress is not None:
        progress(max(0.0, min(1.0, float(frac))), message)


def sample_available() -> bool:
    """True when the default sample cache has been generated."""
    return os.path.isfile(os.path.join(_default_cache_dir(), MARKER_NAME))


# ------------------------------------------------------------------- render
def _make_sky(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(horizon_sky, milky_way)`` layers.

    The horizon gradient and airglow are tied to the ground and never move,
    while the Milky Way and its dust belong to the celestial sphere: the demo
    has to rotate that layer with the stars, otherwise a star-aligned stack
    smears the band into arcs that look like a stacking defect.
    """
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    v = np.clip(yy / _SKY_BOTTOM, 0.0, 1.0)

    deep = np.array([0.006, 0.011, 0.032], np.float32)
    horizon = np.array([0.030, 0.046, 0.095], np.float32)
    base = deep + (horizon - deep) * np.power(v, 1.35)[..., None]

    # A little airglow just above the horizon.
    glow = np.exp(-((yy - HEIGHT * 0.70) / (HEIGHT * 0.16)) ** 2)
    base += glow[..., None] * np.array([0.012, 0.014, 0.022], np.float32)

    # Soft diagonal Milky Way band with low-frequency texture.
    band_y = HEIGHT * 0.20 + (xx / WIDTH) * HEIGHT * 0.42
    band = np.exp(-((yy - band_y) ** 2) / (2.0 * (HEIGHT * 0.085) ** 2))

    coarse = rng.normal(0.0, 1.0, (HEIGHT // 12, WIDTH // 12)).astype(np.float32)
    coarse = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    coarse = cv2.GaussianBlur(coarse, (0, 0), 10.0)
    fine = rng.normal(0.0, 1.0, (HEIGHT // 4, WIDTH // 4)).astype(np.float32)
    fine = cv2.resize(fine, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    fine = cv2.GaussianBlur(fine, (0, 0), 2.0)
    texture = np.clip(0.60 + 0.55 * coarse + 0.25 * fine, 0.0, None)

    colour = np.array([0.085, 0.080, 0.105], np.float32)
    mw = band[..., None] * texture[..., None] * colour

    # Dark dust lane running through the band.
    lane = band_y + HEIGHT * 0.035 * np.sin(xx / WIDTH * 6.0 + 0.8)
    dust = np.exp(-((yy - lane) ** 2) / (2.0 * (HEIGHT * 0.014) ** 2))
    mw *= 1.0 - 0.50 * dust[..., None] * band[..., None]

    return (
        np.clip(base, 0.0, 1.0).astype(np.float32),
        np.clip(mw, 0.0, None).astype(np.float32),
    )


def _rotate_about_pole(layer: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a celestial layer about the demo's celestial pole."""
    if abs(angle) < 1e-9:
        return layer
    ca, sa = math.cos(angle), math.sin(angle)
    px, py = _POLE
    matrix = np.array(
        [
            [ca, sa, px - ca * px - sa * py],
            [-sa, ca, py + sa * px - ca * py],
        ],
        np.float32,
    )
    return cv2.warpAffine(
        layer, matrix, (WIDTH, HEIGHT),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _make_stars(rng: np.random.Generator) -> dict[str, np.ndarray | float]:
    count = 1900
    pole_x, pole_y = _POLE
    radius = rng.uniform(360.0, 1350.0, count)
    angle = rng.uniform(0.0, 2.0 * math.pi, count)
    x = pole_x + radius * np.cos(angle)
    y = pole_y + radius * np.sin(angle)

    keep = (x > 3) & (x < WIDTH - 4) & (y > 3) & (y < _SKY_BOTTOM + 16)
    x = x[keep]
    y = y[keep]
    radius = radius[keep]

    flux = 0.06 + 0.94 * rng.random(x.size) ** 3.0
    sigma = 0.55 + 1.10 * rng.random(x.size) ** 2.0
    colour = np.stack(
        [
            rng.uniform(0.86, 1.0, x.size),
            rng.uniform(0.90, 1.0, x.size),
            rng.uniform(0.96, 1.0, x.size),
        ],
        axis=1,
    ).astype(np.float32)
    warm = rng.random(x.size) < 0.18
    colour[warm] = np.array([1.0, 0.88, 0.72], np.float32)

    median_radius = float(np.median(radius)) if radius.size else 700.0
    # ~7 px of movement per frame at the median distance from the pole.
    step = 7.0 / max(1.0, median_radius)
    return {
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "flux": flux.astype(np.float32),
        "sigma": sigma.astype(np.float32),
        "colour": colour,
        "step": float(step),
    }


def _add_line(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    colour: tuple[float, float, float],
    intensity: float = 1.0,
    thickness: int = 1,
) -> None:
    """Add one anti-aliased line to an RGB float image."""
    layer = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.line(layer, start, end, 255, thickness, cv2.LINE_AA)
    alpha = (layer.astype(np.float32) / 255.0) * float(intensity)
    image += alpha[..., None] * np.asarray(colour, np.float32)


def _draw_airplane(image: np.ndarray) -> None:
    start = (int(WIDTH * 0.15), int(HEIGHT * 0.20))
    end = (int(WIDTH * 0.62), int(HEIGHT * 0.34))
    _add_line(image, start, end, (0.78, 0.82, 0.92), 0.45, 1)

    dx = end[0] - start[0]
    dy = end[1] - start[1]
    for first, last in ((0.20, 0.29), (0.46, 0.55), (0.72, 0.81)):
        p0 = (int(start[0] + dx * first), int(start[1] + dy * first))
        p1 = (int(start[0] + dx * last), int(start[1] + dy * last))
        _add_line(image, p0, p1, (1.0, 1.0, 1.0), 1.0, 2)


def _draw_satellite(image: np.ndarray) -> None:
    start = (int(WIDTH * 0.52), int(HEIGHT * 0.06))
    end = (int(WIDTH * 0.86), int(HEIGHT * 0.48))
    _add_line(image, start, end, (0.72, 0.78, 0.88), 0.52, 1)


def _make_landscape(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    foreground = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    alpha = np.zeros((HEIGHT, WIDTH), np.float32)

    ridge_x = np.linspace(0.0, WIDTH, 14)
    ridge_y = _HORIZON + rng.uniform(0.0, HEIGHT * 0.055, ridge_x.size)
    ridge_y[0] = _HORIZON + 6
    ridge_y[-1] = _HORIZON + 6

    polygon = np.array(
        [(0, HEIGHT)]
        + [(int(x), int(y)) for x, y in zip(ridge_x, ridge_y)]
        + [(WIDTH, HEIGHT)],
        np.int32,
    )
    cv2.fillPoly(alpha, [polygon], 1.0)

    # Pine trees along the ridge, tallest in the middle third.
    tree_count = 26
    for _ in range(tree_count):
        x = int(rng.uniform(0.02, 0.98) * WIDTH)
        base_y = int(np.interp(x, ridge_x, ridge_y)) + 2
        height = rng.uniform(18.0, 46.0)
        half_width = height * rng.uniform(0.18, 0.30)
        tree = np.array(
            [
                (x, int(base_y - height)),
                (int(x - half_width), base_y + 4),
                (int(x + half_width), base_y + 4),
            ],
            np.int32,
        )
        cv2.fillPoly(alpha, [tree], 1.0)

    # A tiny cabin with one warm window.
    cabin_x = int(WIDTH * 0.63)
    cabin_base = int(np.interp(cabin_x, ridge_x, ridge_y)) + 10
    cabin_w, cabin_h = 30, 20
    cv2.rectangle(
        alpha,
        (cabin_x, cabin_base - cabin_h),
        (cabin_x + cabin_w, cabin_base),
        1.0,
        -1,
    )
    window = (cabin_x + 18, cabin_base - 13, 7, 6)
    wx, wy, ww, wh = window

    foreground[alpha > 0] = np.array([0.004, 0.005, 0.009], np.float32)
    foreground[wy : wy + wh, wx : wx + ww] = np.array([1.0, 0.70, 0.32], np.float32)

    # Soft glow around the window, added after the silhouette is composited.
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    cx = wx + ww * 0.5
    cy = wy + wh * 0.5
    glow = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 22.0 ** 2))
    glow = glow[..., None] * np.array([0.16, 0.09, 0.035], np.float32)

    return foreground, alpha, glow.astype(np.float32)


def _make_hot_pixels() -> list[tuple[int, int, tuple[float, float, float]]]:
    rng = np.random.default_rng(_HOT_SEED)
    palette = [
        (1.0, 0.24, 0.20),
        (0.30, 1.0, 0.34),
        (0.38, 0.48, 1.0),
        (1.0, 0.80, 0.45),
    ]
    pixels = []
    for index in range(12):
        x = int(rng.integers(24, WIDTH - 24))
        y = int(rng.integers(24, HEIGHT - 24))
        pixels.append((x, y, palette[index % len(palette)]))
    return pixels


def _draw_stars(image: np.ndarray, stars: dict, frame_index: int) -> None:
    pole_x, pole_y = _POLE
    angle = float(stars["step"]) * frame_index
    ca, sa = math.cos(angle), math.sin(angle)

    dx = stars["x"] - pole_x
    dy = stars["y"] - pole_y
    xs = pole_x + dx * ca - dy * sa
    ys = pole_y + dx * sa + dy * ca

    fluxes = stars["flux"]
    sigmas = stars["sigma"]
    colours = stars["colour"]

    for x, y, flux, sigma, colour in zip(xs, ys, fluxes, sigmas, colours):
        if x < 2 or y < 2 or x >= WIDTH - 2 or y >= HEIGHT - 2:
            continue
        radius = int(math.ceil(3.0 * float(sigma))) + 1
        x0 = max(0, int(math.floor(float(x))) - radius)
        x1 = min(WIDTH, int(math.floor(float(x))) + radius + 1)
        y0 = max(0, int(math.floor(float(y))) - radius)
        y1 = min(HEIGHT, int(math.floor(float(y))) + radius + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        gx = np.exp(
            -((np.arange(x0, x1, dtype=np.float32) - float(x)) ** 2)
            / (2.0 * float(sigma) ** 2)
        )
        gy = np.exp(
            -((np.arange(y0, y1, dtype=np.float32) - float(y)) ** 2)
            / (2.0 * float(sigma) ** 2)
        )
        image[y0:y1, x0:x1] += (
            (gy[:, None] * gx[None, :] * float(flux))[..., None] * colour
        )


def _add_hot_pixels(
    image: np.ndarray, hot_pixels: list[tuple[int, int, tuple[float, float, float]]]
) -> None:
    for x, y, colour in hot_pixels:
        image[y, x] = np.maximum(image[y, x], np.asarray(colour, np.float32))


def _add_noise(image: np.ndarray, seed: int) -> None:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.006, image.shape).astype(np.float32)
    image += noise


def _render_light(
    index: int,
    sky_base: np.ndarray,
    milky_way: np.ndarray,
    foreground: np.ndarray,
    alpha: np.ndarray,
    glow: np.ndarray,
    stars: dict,
    hot_pixels: list,
) -> np.ndarray:
    image = sky_base + _rotate_about_pole(
        milky_way, float(stars["step"]) * index)
    _draw_stars(image, stars, index)
    image *= 1.0 - alpha[..., None]
    image += foreground * alpha[..., None]
    image += glow
    if index == 12:  # the thirteenth frame
        _draw_airplane(image)
    if index == 21:  # the twenty-second frame
        _draw_satellite(image)
    _add_hot_pixels(image, hot_pixels)
    _add_noise(image, _SEED + 1000 + index)
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def _render_dark(index: int, hot_pixels: list) -> np.ndarray:
    image = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    _add_hot_pixels(image, hot_pixels)
    _add_noise(image, _SEED + 5000 + index)
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def _write_png(path: str, rgb: np.ndarray) -> None:
    # Frames are rendered in linear light; store them sRGB-encoded like any
    # other photo on disk so the decoder's transfer curve round-trips.
    data = np.clip(apply_color_space(rgb, "srgb") * 255.0 + 0.5, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(path, bgr):
        raise OSError(f"Could not write sample frame: {path}")


def _generate(
    folder: str,
    light_paths: list[str],
    dark_paths: list[str],
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> None:
    rng = np.random.default_rng(_SEED)
    sky_base, milky_way = _make_sky(rng)
    foreground, alpha, glow = _make_landscape(rng)
    stars = _make_stars(rng)
    hot_pixels = _make_hot_pixels()

    total = len(light_paths) + len(dark_paths)
    done = 0
    for index, path in enumerate(light_paths):
        _check_cancel(cancel)
        frame = _render_light(
            index, sky_base, milky_way, foreground, alpha, glow, stars,
            hot_pixels)
        _write_png(path, frame)
        done += 1
        _report(
            progress,
            done / float(total),
            f"Rendering sample light {index + 1}/{len(light_paths)}",
        )

    for index, path in enumerate(dark_paths):
        _check_cancel(cancel)
        frame = _render_dark(index, hot_pixels)
        _write_png(path, frame)
        done += 1
        _report(
            progress,
            done / float(total),
            f"Rendering sample dark {index + 1}/{len(dark_paths)}",
        )


# --------------------------------------------------------------------- API
def ensure_samples(
    cache_dir: str | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> tuple[list[str], list[str], str]:
    """Return ``(lights, darks, folder)``, generating them on first use."""
    folder = os.path.abspath(cache_dir or _default_cache_dir())
    light_names, dark_names = _sample_names()
    light_paths = [os.path.join(folder, name) for name in light_names]
    dark_paths = [os.path.join(folder, name) for name in dark_names]
    marker = os.path.join(folder, MARKER_NAME)

    if os.path.isfile(marker) and all(
        os.path.isfile(path) for path in light_paths + dark_paths
    ):
        return light_paths, dark_paths, folder

    os.makedirs(folder, exist_ok=True)
    _check_cancel(cancel)
    _generate(folder, light_paths, dark_paths, progress, cancel)
    _check_cancel(cancel)

    with open(marker, "w", encoding="utf-8") as handle:
        handle.write(f"{APP_NAME} synthetic sample sequence\n{len(light_paths)} lights, "
                     f"{len(dark_paths)} darks\n")
    _report(progress, 1.0, "Samples ready.")
    return light_paths, dark_paths, folder
