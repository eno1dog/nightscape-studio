"""Application-wide constants and the processing settings models."""

from __future__ import annotations

import json
import math
from dataclasses import MISSING, asdict, dataclass, field
from typing import Any

APP_NAME = "Nightscape Studio"
APP_VERSION = "2.0.0"
ORG_NAME = "NightscapeStudio"

RAW_EXTENSIONS = {
    ".nef", ".nrw", ".cr2", ".cr3", ".crw", ".arw", ".srf", ".sr2",
    ".raf", ".orf", ".rw2", ".pef", ".dng", ".raw", ".rwl", ".3fr",
    ".fff", ".iiq", ".mos", ".mrw", ".x3f", ".erf", ".kdc", ".dcr",
    ".srw", ".rwz",
}
TIFF_EXTENSIONS = {".tif", ".tiff"}
FITS_EXTENSIONS = {".fit", ".fits", ".fts"}
STILL_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGE_EXTENSIONS = (
    RAW_EXTENSIONS | TIFF_EXTENSIONS | FITS_EXTENSIONS | STILL_EXTENSIONS
)

FILTER_IMAGES = (
    "All supported images (*.nef *.nrw *.cr2 *.cr3 *.crw *.arw *.srf *.sr2 "
    "*.raf *.orf *.rw2 *.pef *.dng *.raw *.rwl *.3fr *.fff *.iiq *.mos *.mrw "
    "*.x3f *.erf *.kdc *.dcr *.srw *.tif *.tiff *.fit *.fits *.fts "
    "*.jpg *.jpeg *.png *.bmp);;"
    "RAW images (*.nef *.nrw *.cr2 *.cr3 *.crw *.arw *.srf *.sr2 *.raf *.orf "
    "*.rw2 *.pef *.dng *.raw *.rwl *.3fr *.fff *.iiq *.mos *.mrw *.x3f *.erf "
    "*.kdc *.dcr *.srw);;"
    "FITS (*.fit *.fits *.fts);;"
    "16-bit TIFF (*.tif *.tiff);;JPEG/PNG (*.jpg *.jpeg *.png *.bmp);;All files (*)"
)

MODES = {
    "milky": "Milky Way",
    "stars": "Deep sky",
    "trails": "Star trails",
}

METHODS = {
    "accumulate": "Accumulation (long-exposure look)",
    "select": "Select best pixels",
    "freeze": "Freeze ground",
    "align_only": "Align only (export frames)",
}

METHOD_TIPS = {
    "accumulate": "Average every frame into a long-exposure look. Simple and fast.",
    "select": "Sigma-clipped stacking: rejects satellites, planes and hot pixels "
              "(3 clipping passes). The best choice for most nightscapes.",
    "freeze": "Keep the foreground from the base image sharp and stack only the "
              "sky. Use the sky region to separate them.",
    "align_only": "Do not stack — export aligned frames as 16-bit TIFFs for "
                  "editing elsewhere.",
}

TRAIL_BLENDS = {
    "lighten": "Lighten",
    "darken": "Darken",
    "average": "Average",
    "add": "Add",
    "multiply": "Multiply",
    "subtract": "Subtract",
}

TRAIL_BLEND_TIPS = {
    "lighten": "Keeps the brightest value of every pixel. The classic mode "
               "for star trails and light painting.",
    "darken": "Keeps the darkest value. Removes bright, short-lived objects.",
    "average": "Averages all frames. Good for noise reduction when the scene "
               "does not move.",
    "add": "Adds the brightness of every frame. Bright areas clip quickly.",
    "multiply": "Multiplies the frames; usually darker. For creative blends.",
    "subtract": "Subtracts each frame from the previous one. A special-purpose "
                "mode for experiments.",
}

TRAIL_FADES = {
    "end": "Fade at end",
    "start": "Fade at start",
    "both": "Fade both ends",
}

TRAIL_FADE_TIPS = {
    "end": "Classic comet look: the newest part of the trail is bright and the "
           "older part fades away.",
    "start": "The first frame is bright and later frames fade.",
    "both": "Bright in the middle, fading toward both ends.",
}

LIGHT_POLLUTION = {
    "off": "Off",
    "deep": "Deep sky (linear)",
    "uneven": "Uneven skyglow",
}

LIGHT_POLLUTION_TIPS = {
    "off": "No light-pollution removal.",
    "deep": "Subtracts a linear skyglow gradient. Best for telescopes and "
            "dark-sky frames.",
    "uneven": "Removes a non-linear gradient and local skyglow. Best for wide "
              "lenses and suburban skies.",
}

DISTORTION = {
    "off": "Off",
    "lens": "Lens (radial)",
    "complex": "Complex (ultra-wide)",
}

DISTORTION_TIPS = {
    "off": "Frames were shot at the same focal length — plain rotation, scale "
           "and translation are enough.",
    "lens": "Corrects simple barrel/pincushion distortion with a radial model.",
    "complex": "Full projective warp for very wide or irregularly distorted "
               "lenses. Slower and needs more stars.",
}

ALIGN_MODELS = {
    "rotation": "Rotation (fixed tripod)",
    "similarity": "Similarity",
    "lens": "Rotation + lens",
    "complex": "Complex (ultra-wide)",
}

ALIGN_MODEL_TIPS = {
    "rotation": "Best for a fixed tripod: models the true sky rotation about "
                "the lens axis. Sub-pixel on most nightscape lenses.",
    "similarity": "Rotation, scale and shift only. Fast and safe for tracked "
                  "mounts.",
    "lens": "Rotation plus radial distortion. Use for very wide lenses where "
            "stars near the corners smear.",
    "complex": "Full projective warp for irregularly distorted lenses. Slowest "
               "and needs many stars.",
}

COLOR_SPACES = {
    "srgb": "sRGB",
    "linear": "Linear 16-bit (no tone curve)",
}

COLOR_SPACE_TIPS = {
    "srgb": "Standard sRGB with an embedded profile. Right for sharing and "
            "printing: every viewer shows the same picture.",
    "linear": "Scene-linear 16-bit TIFF or 32-bit float FITS with no tone "
              "curve, for taking the stack into another editor. Only 16-bit "
              "TIFF or FITS can hold it.",
}

OUTPUT_FORMATS = {
    "tiff": "16-bit TIFF",
    "tiff8": "8-bit TIFF",
    "jpeg": "JPEG",
    "png": "PNG",
    "fits": "FITS (32-bit float)",
}

TIMELAPSE_SKIES = {
    "moving": "Moving sky (core time-lapse)",
    "fixed": "Fixed field",
}

TIMELAPSE_SKY_TIPS = {
    "moving": "Each step keeps the sky at its own moment, so the Milky Way "
              "core crosses the frame while the foreground stays locked. This "
              "is the natural time-lapse.",
    "fixed": "Every step is warped onto the reference frame, so the stars stay "
             "still and only the stacked content changes. Useful for a clean "
             "star-field sequence.",
}

OUTPUT_FORMAT_TIPS = {
    "tiff": "16-bit TIFF keeps the full tonality for further editing. "
            "Recommended for finished work.",
    "tiff8": "8-bit TIFF is smaller but loses fine gradients. Use it only when "
             "a program cannot read 16-bit files.",
    "jpeg": "JPEG is small and universal. Quality 95 with no chroma "
            "subsampling keeps stars clean.",
    "png": "PNG is lossless 8-bit and smaller than TIFF. Good for sharing.",
    "fits": "Scene-linear 32-bit float FITS for deep-sky tools (PixInsight, "
            "Siril). The developed image is decoded back to linear before it "
            "is written, so it can be stretched again downstream.",
}

PART_NAMES = {
    "whole": "Whole image",
    "sky": "Sky",
    "foreground": "Foreground",
}

PRESET_NAMES = ("Neutral", "Milky Way", "Star Trails", "Deep Sky")
PRESET_LABELS = {
    "Neutral": "Neutral",
    "Milky Way": "Milky Way",
    "Star Trails": "Star trails",
    "Deep Sky": "Deep sky",
}


def _coerce_number(value, name: str, integer: bool):
    """Read a recipe number, naming the field when it is not one.

    ``StackSettings.from_dict`` used to pass values straight to the dataclass,
    so a hand-edited recipe with ``"reject_low": "abc"`` loaded happily and
    crashed much later inside the UI.  Coercing here keeps corrupt files in
    the recorder, where the caller can report the field and the path.
    """
    if isinstance(value, bool):
        raise ValueError(f'"{name}" must be a number.')
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f'"{name}" must be a number.')
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f'"{name}" must be a number.') from exc
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError(f'"{name}" must be a number.')
    if not math.isfinite(number):
        raise ValueError(f'"{name}" must be a finite number.')
    if integer:
        if not number.is_integer():
            raise ValueError(f'"{name}" must be a whole number.')
        return int(number)
    return number


def _coerce_known(cls, values: dict[str, Any], where: str) -> dict[str, Any]:
    """Type-check the fields of a settings dict before constructing it."""
    out = dict(values)
    for name, definition in cls.__dataclass_fields__.items():
        if name not in out:
            continue
        default = definition.default
        if default is MISSING:          # default_factory: handled by caller
            continue
        value = out[name]
        if isinstance(default, bool):
            if isinstance(value, bool):
                continue
            if isinstance(value, int) and value in (0, 1):
                out[name] = bool(value)
                continue
            raise ValueError(f'"{where}.{name}" must be true or false.')
        if isinstance(default, int):
            out[name] = _coerce_number(value, f"{where}.{name}", True)
        elif isinstance(default, float):
            out[name] = _coerce_number(value, f"{where}.{name}", False)
        elif isinstance(default, str) and not isinstance(value, str):
            raise ValueError(f'"{where}.{name}" must be text.')
    return out


@dataclass
class StackSettings:
    """All stacking options exposed in the UI."""

    # ---- workflow
    mode: str = "milky"                 # milky | stars | trails
    method: str = "freeze"              # accumulate | select | freeze | align_only

    # ---- star-trail blending
    trail_blend: str = "lighten"
    trail_comet: bool = False
    trail_tail: float = 25.0            # percent of the sequence
    trail_fade: str = "end"             # end | start | both
    trail_align: bool = False           # align frames (creative motion effect)
    gap_fill: bool = False
    gap_auto: bool = True
    gap_length: int = 21
    gap_sensitivity: float = 50.0       # 0..100, higher = brighter trails only
    gap_amount: float = 100.0           # 0..100 blend with the plain stack
    auto_segment: bool = True
    show_mask: bool = False

    # ---- calibration / alignment
    auto_brightness: bool = True
    hdr: bool = True
    reduce_dynamic_noise: bool = False
    unify_exposure: bool = False
    local_norm: bool = False            # match each frame's sky background
    frame_weight: bool = False          # inverse-variance frame weights
    auto_streaks: bool = False          # remove satellite/aircraft trails
    homogenize_flats: bool = True
    distortion: str = "off"             # off | lens | complex
    align_model: str = "rotation"       # rotation | similarity | lens | complex
    max_detect_dim: int = 2000
    wcs_align: bool = True              # seed from FITS plate solutions
    quality_screen: bool = True
    # ---- rejection / integration
    reject_low: float = 4.0
    reject_high: float = 3.0
    reject_dilate: int = 2
    light_pollution: str = "off"        # off | deep | uneven
    light_pollution_strength: float = 0.5
    iaa: bool = False

    # ---- enhancements
    enhance_stars: bool = False
    enhance_strength: float = 0.5
    merge_pixels: bool = False

    # ---- output
    color_space: str = "srgb"           # srgb | linear
    output_format: str = "tiff"         # tiff | tiff8 | jpeg | png
    jpeg_quality: int = 95

    # ---- performance / workflow
    timelapse: bool = False
    timelapse_frames: int = 10
    timelapse_sky: str = "moving"       # moving | fixed
    timelapse_video: bool = True        # encode the frames to a movie
    timelapse_fps: int = 24
    preview_max_images: int = 8

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.mode not in MODES:
            problems.append("Unknown stacking mode.")
        if self.method not in METHODS:
            problems.append("Unknown stacking method.")
        if self.trail_blend not in TRAIL_BLENDS:
            problems.append("Unknown trail blend mode.")
        if self.trail_fade not in TRAIL_FADES:
            problems.append("Unknown comet fade direction.")
        if self.mode == "trails" and self.method == "align_only":
            problems.append("Align only is not available for star trails.")
        if self.timelapse and self.mode not in ("stars", "milky"):
            problems.append("Time-lapse is only available for stacked scenes.")
        if self.timelapse and self.method == "align_only":
            problems.append("Time-lapse is not available in Align only mode.")
        if self.auto_streaks and self.mode == "trails":
            problems.append(
                "Remove satellite trails is not available for star trails.")
        if self.auto_streaks and self.method == "align_only":
            problems.append(
                "Remove satellite trails is not available in Align only mode.")
        if self.auto_streaks and self.timelapse:
            problems.append(
                "Remove satellite trails is not available in a time-lapse.")
        if self.local_norm and self.mode == "trails":
            problems.append(
                "Normalise sky background is not available for star trails.")
        if self.local_norm and self.method == "align_only":
            problems.append(
                "Normalise sky background is not available in Align only mode.")
        if self.local_norm and self.timelapse:
            problems.append(
                "Normalise sky background is not available in a time-lapse.")
        if self.timelapse_sky not in TIMELAPSE_SKIES:
            problems.append("Unknown time-lapse sky behaviour.")
        if not (1 <= int(self.timelapse_fps) <= 120):
            problems.append("Time-lapse frame rate must be between 1 and 120 fps.")
        if self.mode in ("stars", "milky") and self.method == "align_only" \
                and self.timelapse:
            problems.append("Align only cannot also render a time-lapse.")
        if self.output_format not in OUTPUT_FORMATS:
            problems.append("Unknown output format.")
        if self.color_space not in COLOR_SPACES:
            problems.append("Unknown colour space.")
        if getattr(self, "align_model", "") not in ALIGN_MODELS:
            problems.append("Unknown alignment model.")
        if not (3 <= int(self.gap_length) <= 101):
            problems.append("Gap length must be between 3 and 101 pixels.")
        if not (0.0 <= float(self.gap_sensitivity) <= 100.0):
            problems.append("Gap sensitivity must be between 0 and 100.")
        if not (0.0 <= float(self.gap_amount) <= 100.0):
            problems.append("Gap fill amount must be between 0 and 100.")
        if not (1.0 <= float(self.trail_tail) <= 100.0):
            problems.append("Trail tail must be between 1 and 100 percent.")
        if not (2 <= int(self.timelapse_frames) <= 500):
            problems.append("Time-lapse frames must be between 2 and 500.")
        if not (1.0 <= float(self.reject_low) <= 8.0):
            problems.append("Low rejection must be between 1 and 8 sigma.")
        if not (1.0 <= float(self.reject_high) <= 8.0):
            problems.append("High rejection must be between 1 and 8 sigma.")
        if not (0 <= int(self.reject_dilate) <= 6):
            problems.append("Rejection dilation must be between 0 and 6 pixels.")
        if not (1 <= int(self.jpeg_quality) <= 100):
            problems.append("JPEG quality must be between 1 and 100.")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StackSettings":
        data = data or {}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        values = {k: v for k, v in data.items() if k in known}
        values = _coerce_known(cls, values, "stack")
        # Recipes saved before ``align_model`` existed carry ``distortion``.
        if not values.get("align_model"):
            legacy = str(data.get("distortion") or "off")
            values["align_model"] = {
                "lens": "lens", "complex": "complex",
            }.get(legacy, "rotation")
        if values.get("color_space") == "adobe":
            values["color_space"] = "srgb"
        if values.get("color_space") not in COLOR_SPACES:
            values["color_space"] = "srgb"
        if values.get("output_format") not in OUTPUT_FORMATS:
            values["output_format"] = "tiff"
        if values.get("timelapse_sky") not in TIMELAPSE_SKIES:
            values["timelapse_sky"] = "moving"
        if values.get("trail_blend") not in TRAIL_BLENDS:
            values["trail_blend"] = "lighten"
        if values.get("trail_fade") not in TRAIL_FADES:
            values["trail_fade"] = "end"
        if values.get("method") not in METHODS:
            values["method"] = "freeze"
        if values.get("mode") not in MODES:
            values["mode"] = "stars"
        return cls(**values)

    def describe(self) -> str:
        if self.mode == "trails":
            bits = [
                "mode=trails",
                f"blend={self.trail_blend}",
                f"comet={self.trail_comet}",
                f"gap_fill={self.gap_fill}",
            ]
        else:
            method = METHODS.get(self.method, self.method).split(" (")[0]
            bits = [f"mode={self.mode}", f"method={method}"]
            bits += [
                f"auto_brightness={self.auto_brightness}",
                f"hdr={self.hdr}",
                f"distortion={self.distortion}",
                f"align_model={getattr(self, 'align_model', '')}",
                f"light_pollution={self.light_pollution}",
                f"enhance_stars={self.enhance_stars}",
            ]
        bits.append(f"color_space={self.color_space}")
        return ", ".join(bits)


@dataclass
class Adjustments:
    """One set of non-destructive develop controls."""

    exposure: float = 0.0               # EV, -5..+5
    contrast: float = 0.0               # -100..100
    highlights: float = 0.0             # -100..100
    shadows: float = 0.0                # -100..100
    whites: float = 0.0                 # -100..100
    blacks: float = 0.0                 # -100..100
    wb_r: float = 1.0                   # channel gains, 0.5..2
    wb_g: float = 1.0
    wb_b: float = 1.0
    saturation: float = 0.0             # -100..100
    vibrance: float = 0.0               # -100..100
    clarity: float = 0.0                # -100..100
    denoise: float = 0.0                # 0..100
    sharpen: float = 0.0                # 0..100
    vignette: float = 0.0               # -100..100
    grain: float = 0.0                  # 0..100
    black_point: float = 0.0            # 0..0.25
    white_point: float = 1.0            # 0.5..1
    midtone: float = 1.0                # 0.2..3 gamma
    curve_points: list[list[float]] = field(
        default_factory=lambda: [[0.0, 0.0], [1.0, 1.0]]
    )

    def is_neutral(self) -> bool:
        base = Adjustments()
        return self._key() == base._key()

    def _key(self) -> tuple:
        return (
            self.exposure, self.contrast, self.highlights, self.shadows,
            self.whites, self.blacks, self.wb_r, self.wb_g, self.wb_b,
            self.saturation, self.vibrance, self.clarity, self.denoise,
            self.sharpen, self.vignette, self.grain, self.black_point,
            self.white_point, self.midtone, tuple(map(tuple, self.curve_points)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Adjustments":
        data = data or {}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        values = {k: v for k, v in data.items() if k in known}
        values = _coerce_known(cls, values, "develop")
        if "curve_points" in values:
            values["curve_points"] = [list(map(float, p)) for p in values["curve_points"]]
        return cls(**values)


@dataclass
class DevelopSettings:
    """Non-destructive develop state for the stacked result or a single image."""

    whole: Adjustments = field(default_factory=Adjustments)
    sky: Adjustments = field(default_factory=Adjustments)
    foreground: Adjustments = field(default_factory=Adjustments)
    part: str = "whole"                 # whole | sky | foreground
    edge: float = 25.0                  # 0..100 feather
    segmentation: bool = True
    auto_stretch: bool = False
    stretch: float = 0.0                # 0..100 asinh stretch (linear light)
    background: bool = True             # subtract the sky gradient
    neutralize: bool = True             # sky-only white balance
    scnr: bool = True                   # remove green cast
    repair_cores: bool = True           # fix clipped star cores
    star_balance: bool = False          # white-balance from the stars
    deconvolve: int = 0                 # Richardson-Lucy iterations (linear)
    deconvolve_sigma: float = 1.2       # PSF radius in pixels
    rotation: float = 0.0               # degrees, -45..45
    crop: list[float] | None = None     # normalized [x0, y0, x1, y1]
    preset: str = "Neutral"

    def adjustments(self, part: str | None = None) -> Adjustments:
        part = part or self.part
        if part == "sky":
            return self.sky
        if part == "foreground":
            return self.foreground
        return self.whole

    def set_adjustments(self, part: str, adj: Adjustments) -> None:
        if part == "sky":
            self.sky = adj
        elif part == "foreground":
            self.foreground = adj
        else:
            self.whole = adj

    def is_neutral(self) -> bool:
        return (
            self.whole.is_neutral()
            and self.sky.is_neutral()
            and self.foreground.is_neutral()
            and not self.auto_stretch
            and float(self.stretch) <= 0.0
            and not self.background
            and not self.neutralize
            and not self.scnr
            and not self.repair_cores
            and not self.star_balance
            and int(self.deconvolve) <= 0
            and self.rotation == 0.0
            and self.crop is None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "whole": self.whole.to_dict(),
            "sky": self.sky.to_dict(),
            "foreground": self.foreground.to_dict(),
            "part": self.part,
            "edge": self.edge,
            "segmentation": self.segmentation,
            "auto_stretch": self.auto_stretch,
            "stretch": self.stretch,
            "background": self.background,
            "neutralize": self.neutralize,
            "scnr": self.scnr,
            "repair_cores": self.repair_cores,
            "star_balance": self.star_balance,
            "deconvolve": self.deconvolve,
            "deconvolve_sigma": self.deconvolve_sigma,
            "rotation": self.rotation,
            "crop": self.crop,
            "preset": self.preset,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DevelopSettings":
        data = data or {}
        data = _coerce_known(cls, data, "develop")
        crop = data.get("crop")
        return cls(
            whole=Adjustments.from_dict(data.get("whole")),
            sky=Adjustments.from_dict(data.get("sky")),
            foreground=Adjustments.from_dict(data.get("foreground")),
            part=data.get("part", "whole"),
            edge=float(data.get("edge", 25.0)),
            segmentation=bool(data.get("segmentation", True)),
            auto_stretch=bool(data.get("auto_stretch", False)),
            stretch=float(data.get("stretch", 0.0)),
            background=bool(data.get("background", True)),
            neutralize=bool(data.get("neutralize", True)),
            scnr=bool(data.get("scnr", True)),
            repair_cores=bool(data.get("repair_cores", True)),
            star_balance=bool(data.get("star_balance", False)),
            deconvolve=int(data.get("deconvolve", 0) or 0),
            deconvolve_sigma=float(data.get("deconvolve_sigma", 1.2)),
            rotation=float(data.get("rotation", 0.0)),
            crop=list(map(float, crop)) if crop else None,
            preset=data.get("preset", "Neutral"),
        )


@dataclass
class ExportSettings:
    kind: str = "image"                 # image | sequence | video
    format: str = "tiff"                # tiff | tiff8 | jpeg | png
    quality: int = 95
    resize: int = 100                   # percent
    color_space: str = "srgb"
    video_codec: str = "h264"           # h264 | hevc | prores
    fps: int = 30
    resolution: str = "original"        # original | 4k | 1080p | 720p
    apply_develop: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ExportSettings":
        data = data or {}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        values = {k: v for k, v in data.items() if k in known}
        values = _coerce_known(cls, values, "export")
        if values.get("color_space") == "adobe":
            values["color_space"] = "srgb"
        if values.get("color_space") not in COLOR_SPACES:
            values["color_space"] = "srgb"
        if values.get("format") not in OUTPUT_FORMATS:
            values["format"] = "tiff"
        return cls(**values)


def dumps_settings(settings: StackSettings) -> str:
    return json.dumps(settings.to_dict(), indent=2)
