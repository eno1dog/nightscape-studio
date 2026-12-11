"""Post-stack enhancements: light pollution, star boost, HDR, brightness."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .imageops import (
    gaussian_blur,
    half_bin,
    luma,
    resize,
    resize_to_max,
    smoothstep,
)


def _sample_mask(alpha: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    w = alpha.copy()
    if valid is not None:
        w *= valid.astype(np.float32)
    return w


def background_model(
    img: np.ndarray,
    weight: np.ndarray,
    max_dim: int = 320,
    sigma_fraction: float = 0.12,
) -> np.ndarray:
    """Smooth per-channel background estimate (up-sampled to full size)."""
    h, w = img.shape[:2]
    small, _ = resize_to_max(img, max_dim)
    ws, _ = resize_to_max(weight, max_dim)
    ws = ws.astype(np.float32)
    if ws.shape[:2] != small.shape[:2]:
        ws = resize(ws, small.shape[1], small.shape[0])
    sigma = max(1.5, sigma_fraction * min(small.shape[:2]))
    num = gaussian_blur(small * ws[..., None], sigma)
    den = gaussian_blur(ws, sigma)[..., None] + 1e-6
    bg = num / den
    return resize(bg, w, h).astype(np.float32)


def reduce_light_pollution(
    img: np.ndarray,
    alpha: np.ndarray,
    valid: np.ndarray,
    kind: str,
    strength: float,
    iaa: bool = False,
) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    if kind == "off" or strength <= 0:
        return img
    weight = _sample_mask(alpha, valid)
    bg = background_model(img, weight, sigma_fraction=0.14 if kind == "deep" else 0.10)
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    if iaa:
        a = a * smoothstep(alpha, 0.35, 0.85)[..., None]
    if kind == "deep":
        sub = strength * bg * a
    else:
        # Never subtract more than the measured background: the old ``2*ratio``
        # term reached 2x bg on bright objects, dimming every star.
        ratio = np.clip(img / (img + bg + 1e-6), 0.0, 0.5)
        sub = strength * bg * (2.0 * ratio) * a
    out = np.clip(img - sub, 0.0, None).astype(np.float32)

    # keep the overall exposure close to the input while darkening the sky
    m0 = float(np.median(luma(img)[weight > 0.5])) if np.any(weight > 0.5) else 0.0
    m1 = float(np.median(luma(out)[weight > 0.5])) if np.any(weight > 0.5) else 0.0
    if m0 > 1e-6 and m1 > 1e-6:
        desired = m0 * (1.0 - 0.55 * strength)
        scale = float(np.clip(desired / m1, 0.5, 4.0))
        out *= scale
    return np.clip(out, 0.0, 1.0)


def enhance_stars(
    img: np.ndarray,
    alpha: np.ndarray,
    strength: float,
) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0:
        return img
    lum = luma(img)
    sigma = float(np.clip(max(img.shape[:2]) / 2500.0, 1.0, 3.0))
    blur = gaussian_blur(lum, sigma)
    detail = np.clip(lum - blur, 0.0, None)
    boost = detail * (2.8 * strength) * np.clip(alpha, 0, 1)
    scale = (lum + boost) / (lum + 1e-6)
    out = img * scale[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def brightness_gain(
    img: np.ndarray,
    alpha: np.ndarray,
    valid: np.ndarray,
    target: float = 0.034,
) -> float | None:
    """Return the sky gain :func:`auto_brightness` would apply."""
    mask = (alpha > 0.5) & valid
    if not np.any(mask):
        mask = valid
    if not np.any(mask):
        return None
    step = max(1, int(np.count_nonzero(mask)) // 250000)
    vals = luma(img)[mask][::step]
    if vals.size == 0:
        return None
    med = float(np.median(vals))
    if med <= 1e-7:
        return None
    return float(np.clip(target / med, 0.25, 20.0))


def auto_brightness(
    img: np.ndarray,
    alpha: np.ndarray,
    valid: np.ndarray,
    target: float = 0.034,
    gain: float | None = None,
) -> np.ndarray:
    """Scale the sky to a display-referred brightness.

    ``target`` is in **linear** light, but it is chosen so that the sRGB
    encoding on the way out lands at ~0.20, i.e. a natural dark-sky brightness.
    The old 0.16 linear target displayed as ~0.437 (a washed-out grey) and the
    gain it needed clipped about 0.1 % of the frame to pure white, which is
    irreversible.

    A time-lapse passes one ``gain`` measured on a central window so every
    frame has exactly the same exposure; measuring per frame would make the
    sky pulse as the sliding window changes.
    """
    if gain is None:
        gain = brightness_gain(img, alpha, valid, target)
    if gain is None:
        return img
    if 0.9 < gain < 1.1:
        return img
    return np.clip(img * gain, 0.0, 1.0).astype(np.float32)


def hdr_levels(
    img: np.ndarray,
    alpha: np.ndarray,
    valid: np.ndarray,
) -> tuple[float, float] | None:
    """Return the shadow and highlight levels used by :func:`hdr_tonemap`."""
    mask = (alpha > 0.3) & valid
    if not np.any(mask):
        mask = valid
    if not np.any(mask):
        return None
    step = max(1, int(np.count_nonzero(mask)) // 300000)
    vals = luma(img)[mask][::step]
    if vals.size == 0:
        return None
    lo, hi = np.percentile(vals, [0.1, 99.9])
    if hi - lo < 1e-6:
        return None
    return float(lo), float(hi)


def hdr_tonemap(
    img: np.ndarray,
    alpha: np.ndarray,
    valid: np.ndarray,
    levels: tuple[float, float] | None = None,
) -> np.ndarray:
    if levels is None:
        levels = hdr_levels(img, alpha, valid)
    if levels is None:
        return img
    lo, hi = levels
    x = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    # gentle highlight shoulder keeps bright stars from flattening, and maps
    # the 99.9th percentile to exactly 1.0 so highlights are not capped at grey
    knee = 0.68
    above = x > knee
    if np.any(above):
        xs = x[above]
        span = 1.0 - np.exp(-1.0)
        x[above] = knee + (1.0 - knee) * (
            (1.0 - np.exp(-(xs - knee) / (1.0 - knee))) / span
        )
    # lift the shadows slightly for a more usable linear-to-display result
    x = np.power(x, 0.93)
    return x.astype(np.float32)


@dataclass
class EnhancementProfile:
    """Global tone values shared by every frame of a time-lapse."""

    hdr: tuple[float, float] | None = None
    gain: float | None = None


def _pre_tone(
    img: np.ndarray,
    valid: np.ndarray,
    alpha: np.ndarray,
    settings,
    log=None,
) -> np.ndarray:
    out = img
    if settings.mode in ("stars", "milky"):
        if settings.light_pollution != "off":
            if log is not None:
                log(f"Reducing light pollution ({settings.light_pollution}).")
            out = reduce_light_pollution(
                out, alpha, valid, settings.light_pollution,
                settings.light_pollution_strength, settings.iaa,
            )
        if settings.enhance_stars:
            if log is not None:
                log("Enhancing star light.")
            out = enhance_stars(out, alpha, settings.enhance_strength)
    return out


def measure_enhancement_profile(
    img: np.ndarray,
    valid: np.ndarray,
    alpha: np.ndarray,
    settings,
) -> EnhancementProfile:
    """Measure HDR levels and brightness gain on a reference window.

    The sliding-window time-lapse reuses these values for every output frame,
    so global tone changes come from the scene, not from re-measuring each
    window's slightly different noise and content.
    """
    reference = _pre_tone(img, valid, alpha, settings)
    return EnhancementProfile(
        hdr=hdr_levels(reference, alpha, valid) if settings.hdr else None,
        gain=(brightness_gain(reference, alpha, valid)
              if settings.auto_brightness else None),
    )


def apply_enhancements(
    img: np.ndarray,
    valid: np.ndarray,
    alpha: np.ndarray,
    settings,
    log=None,
    profile: EnhancementProfile | None = None,
) -> np.ndarray:
    out = _pre_tone(img, valid, alpha, settings, log=log)

    if settings.hdr:
        if log is not None:
            log("Applying HDR tone mapping.")
        out = hdr_tonemap(
            out, alpha, valid,
            levels=(profile.hdr if profile is not None else None),
        )
    if settings.auto_brightness:
        if log is not None:
            log("Matching brightness.")
        out = auto_brightness(
            out, alpha, valid,
            gain=(profile.gain if profile is not None else None),
        )

    if settings.merge_pixels:
        if log is not None:
            log("Merging 2x2 pixels.")
        out = half_bin(out)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
