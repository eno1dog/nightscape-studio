"""In-app help: one short sentence on hover, a pinned card on click.

Every control in the app carries a small "i" button wired to a topic here.
The global toggle (View ▸ Show Help Buttons, or the ? button in the top bar)
hides or shows all of them without touching the controls themselves.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .theme import ACCENT, BORDER, MUTED, PANEL, TEXT, TEXT_DIM


@dataclass(frozen=True)
class HelpTopic:
    title: str
    summary: str
    detail: str = ""


HELP: dict[str, HelpTopic] = {
    # ------------------------------------------------------------- workflow
    "stack.mode": HelpTopic(
        "Scene",
        "Milky Way keeps the landscape; Deep sky stacks stars only; Star trails blends the sequence.",
        "Milky Way is the nightscape path: frames are star-aligned and stacked, "
        "while the landscape is kept sharp from the base frame you choose. Deep "
        "sky stacks the stars and ignores the foreground, which suits nebulae "
        "and galaxies. Star trails keeps the camera locked off and blends every "
        "frame into arcs. The scene also selects a matching Develop preset.",
    ),
    "stack.method": HelpTopic(
        "Stacking method",
        "How the aligned frames are combined.",
        "Accumulation averages every frame and is the fastest. Select best pixels "
        "uses sigma clipping to reject satellites, aircraft and hot pixels. Freeze "
        "ground keeps the foreground from one frame sharp and stacks only the sky. "
        "Align only skips stacking and writes aligned 16-bit TIFF frames.",
    ),
    "stack.sigma": HelpTopic(
        "Sigma clip",
        "How strongly outlier pixels are rejected.",
        "A value around 3 to 4 is a good starting point. Lower values reject "
        "more aggressively (cleaner but softer); higher values keep more data "
        "but let more satellite trails through.",
    ),
    "stack.report": HelpTopic(
        "Frame report",
        "What every light frame contributed, and why some were skipped.",
        "One row per frame: detected stars, brightness relative to the base, "
        "measured sky noise, integration weight, alignment residual and status. "
        "A skipped frame shows the reason it was dropped, so a night that lost "
        "half its frames can be diagnosed without reading the log. Sort by any "
        "column to group the marginal frames together. Copy the table to the "
        "clipboard or save it as a CSV to keep a per-session record.",
    ),
    "trails.blend": HelpTopic(
        "Blend mode",
        "How each frame is combined into the trail image.",
        "Lighten is the classic star-trail mode and keeps the brightest value at "
        "every pixel. Darken keeps the darkest. Average reduces noise when the "
        "scene is static. Add accumulates brightness, Multiply darkens, and "
        "Subtract is a special-purpose experimental mode.",
    ),
    "trails.comet": HelpTopic(
        "Comet tails",
        "Fade the trail so only recent star positions stay bright.",
        "The newest frame keeps full brightness while older frames fade. This "
        "produces the comet-like head-and-tail look popular in star-trail art. "
        "Only applies to the Lighten blend.",
    ),
    "trails.tail": HelpTopic(
        "Tail length",
        "How much of the sequence stays visible behind each star.",
        "A longer tail keeps more of the arc bright. Short tails give a compact "
        "comet shape; long tails approach a normal lighten stack.",
    ),
    "trails.fade": HelpTopic(
        "Fade direction",
        "Which end of the sequence is brightest.",
        "Fade at end is the classic comet look: the last frames are bright. Fade "
        "at start makes the first frames brightest. Fade both ends leaves a bright "
        "middle.",
    ),
    "trails.align": HelpTopic(
        "Align trail frames",
        "Follow the stars for a creative motion effect instead of leaving arcs.",
        "Leave this off for normal star trails: aligning removes the arcs. Turn it "
        "on if you want the stars fixed and the landscape to smear, or to blend a "
        "sequence shot while tracking.",
    ),
    "trails.gap": HelpTopic(
        "Fill gaps",
        "Bridge the dark dashes between successive star positions.",
        "Gaps happen when the camera pauses between exposures or the interval is "
        "long. Gap filling closes those holes in the trail without making the arcs "
        "wider. It only changes the sky.",
    ),
    "trails.gap_auto": HelpTopic(
        "Detect gap length",
        "Measure the star-to-star spacing automatically.",
        "The app detects stars in two frames and estimates how far they moved. "
        "Turn this off to set the gap length by hand.",
    ),
    "trails.gap_length": HelpTopic(
        "Gap length",
        "Length of the dark gap to bridge, in pixels.",
        "Match this to the distance between the dashes. Too small leaves holes; "
        "too large can connect unrelated trails.",
    ),
    "trails.gap_sensitivity": HelpTopic(
        "Gap sensitivity",
        "How faint a trail must be before it is considered for filling.",
        "Higher values only fill bright, confident trails. Lower values also fill "
        "faint arcs but may add texture to the sky.",
    ),
    "trails.gap_amount": HelpTopic(
        "Gap fill amount",
        "Blend between the plain stack and the gap-filled version.",
        "100% uses the filled result everywhere. Lower values keep some of the "
        "original gaps for a more natural look.",
    ),
    "trails.segment": HelpTopic(
        "Auto sky / foreground",
        "Separate moving stars from the static landscape automatically.",
        "The app compares frames over time: the sky changes, the ground does not. "
        "The foreground is then protected from gaps, fills and trail blending.",
    ),
    "trails.show_mask": HelpTopic(
        "Show sky overlay",
        "Tint the detected sky and foreground on the canvas.",
        "Blue marks sky, orange marks foreground. Use the sky editor if the "
        "automatic split needs a correction.",
    ),
    "gallery.frames": HelpTopic(
        "Light frames",
        "The photos that will be stacked.",
        "Drag RAW, TIFF, PNG or JPEG files here, or use Add. The order matters "
        "for trails: it should match capture order. Double-click a frame to make "
        "it the alignment base.",
    ),
    "gallery.base": HelpTopic(
        "Base frame",
        "The frame every other frame is aligned to.",
        "The ★ marks the base. Until you pick one, the middle of the sequence "
        "is used and marked automatically. A sharp, clean frame with many "
        "stars makes alignment more reliable.",
    ),
    "gallery.darks": HelpTopic(
        "Dark frames",
        "Optional frames with the lens cap on.",
        "Darks record fixed sensor noise and hot pixels. Shoot them at the same "
        "exposure, ISO and temperature as your lights. 4-16 frames is plenty.",
    ),
    "gallery.flats": HelpTopic(
        "Flat frames",
        "Optional evenly lit frames for vignetting and dust.",
        "Flats correct the dark corners and dust shadows of a lens. Use the same "
        "aperture, focus and zoom as the lights. A phone screen or twilight sky "
        "works well.",
    ),
    "align.distortion": HelpTopic(
        "Alignment",
        "The geometric model used to match frames.",
        "Rotation is the correct model for a fixed tripod: the sky rotates about "
        "the lens axis, so it stays sharp to the corners. Similarity handles "
        "rotation, scale and shift only. Rotation + lens adds radial distortion "
        "for very wide lenses. Complex solves a full projective warp for irregular "
        "lenses; it needs more stars and is slower.",
    ),
    "align.sky_region": HelpTopic(
        "Sky region",
        "Tell the aligner and enhancer where the sky is.",
        "Draw a horizon line, a soft gradient, or brush an irregular mask. The "
        "foreground is excluded from alignment and protected from sky-only edits.",
    ),
    "align.noise": HelpTopic(
        "Reduce dynamic noise",
        "Remove hot pixels and single-frame noise before stacking.",
        "A light median-based clean-up. Useful when you have no dark frames. It "
        "is skipped on very clean data automatically.",
    ),
    "align.localnorm": HelpTopic(
        "Normalise sky background",
        "Match each frame's sky gradient and transparency to the reference.",
        "A twilight gradient or a mid-sequence change in transparency makes "
        "frames disagree, so clipping keeps the gradient and a mosaic can seam. "
        "Each frame is measured against the reference on a coarse sky grid: the "
        "percentile spread gives a gain and the dark level gives an offset. The "
        "smooth correction is clamped and feathered out of the foreground. It "
        "runs on still stacks only, not star trails or a time-lapse.",
    ),
    "align.wcs": HelpTopic(
        "Plate solution",
        "Seed alignment from the sky coordinates stored in the FITS header.",
        "Deep-sky cameras and acquisition software often write a world-coordinate "
        "solution (WCS) into each frame. When present, it predicts where a star "
        "should land before any star matching starts, which makes sparse fields "
        "and large rotations align reliably. Frames without a solution fall back "
        "to normal star matching, so leaving this on is safe for JPEG and RAW "
        "sequences. Only the gnomonic (TAN) projection is used; SIP distortion "
        "terms are ignored and the star fit absorbs the difference.",
    ),
    "align.unify": HelpTopic(
        "Unify exposure",
        "Match the background brightness of frames shot at different exposures.",
        "Useful for day-to-night time-lapses or when the light changed during the "
        "sequence. The base frame is left untouched.",
    ),
    "align.homogenize": HelpTopic(
        "Homogenize flats",
        "Even out uneven illumination across flat frames.",
        "Leave on for twilight or phone-screen flats. Turn off for a perfectly "
        "even light box so the real vignetting is preserved.",
    ),
    "align.weight": HelpTopic(
        "Weight by sky noise",
        "Give noisier or softer frames less say in the final average.",
        "Each frame is scored by the variation of its own sky and weighted by "
        "1/σ²: a frame twice as noisy counts a quarter as much, up to a 16:1 "
        "limit. The same score compares star size, so a frame with twice the "
        "FWHM also counts a quarter as much and cannot blur sharp frames. All "
        "three star-stacking methods use it; star trails blend instead, and a "
        "time-lapse ignores it because every step is finished by Develop.",
    ),
    "align.streaks": HelpTopic(
        "Remove satellite trails",
        "Detect thin lines that cross one frame and replace them with the sky.",
        "Each frame is compared with the median of its nearest neighbours. A "
        "thin, long feature present in only one frame is replaced by that "
        "median; stars, nebulosity and the landscape repeat and are left "
        "alone. Detection runs on a 1600 px copy and the mask is applied at "
        "full resolution. Faint tracks, or ones crossing the bright core, can "
        "be missed. Still stacks only: star trails and time-lapse frames are "
        "not touched.",
    ),
    "combine.intro": HelpTopic(
        "Combine narrowband masters",
        "Turn Hα, OIII and SII stacks into one linear colour image.",
        "Choose a linear 16-bit TIFF or FITS master for each filter. The "
        "channels are star-aligned (a filter wheel shifts the sensor slightly "
        "and refocusing changes the scale), levelled to a common sky and "
        "mapped onto RGB. The combined image opens in Develop, where the "
        "background is flattened and stretched like any other stack.",
    ),
    "combine.ha": HelpTopic(
        "Hα master",
        "The hydrogen-alpha stack; it is the reference channel.",
        "Hα is the sharpest and usually the strongest narrowband channel, so "
        "the other filters are aligned onto it. It is required by every "
        "palette.",
    ),
    "combine.o3": HelpTopic(
        "OIII master",
        "The oxygen-III stack.",
        "OIII traces planetary nebulae and the edges of supernova remnants; it "
        "fills the green (and blue, in HOO) channel. Required by every "
        "palette.",
    ),
    "combine.sii": HelpTopic(
        "SII master",
        "The sulphur-II stack, used by the Hubble palettes.",
        "SII is often much fainter than Hα. Normalisation lifts it so its "
        "structure is visible, and the channel balance is reported after the "
        "combine. HOO does not use SII; only the Hubble palettes do.",
    ),
    "combine.palette": HelpTopic(
        "Palette",
        "Which filter becomes red, green and blue.",
        "HOO is the natural two-filter look: Hα red, OIII green and blue. SHO "
        "(Hubble) maps SII to red, Hα to green and OIII to blue. HSO swaps red "
        "and green for a warmer Hubble variant.",
    ),
    "combine.align": HelpTopic(
        "Align channels",
        "Match the stars between filters before combining.",
        "On by default. Filters are rarely parfocal, so refocusing changes the "
        "focal length a little; a filter wheel can also shift the field. Star "
        "matching solves the shift and scale, and the RMS residual is logged. "
        "Turn it off when the masters are already registered.",
    ),
    "combine.normalize": HelpTopic(
        "Normalise channel brightness",
        "Give every filter the same sky level before mapping to RGB.",
        "It divides each channel by its own sky median, capped at a 16:1 "
        "correction, so a faint SII channel is not lost and the background "
        "comes out neutral. Turn it off when you want to preserve the raw "
        "relative brightness of the filters.",
    ),
    "enhance.auto": HelpTopic(
        "Auto brightness",
        "Bring the stacked sky to a comfortable brightness.",
        "Matches the median sky level after stacking without clipping the "
        "highlights. Turn it off if you want to set the exposure in Develop. "
        "A time-lapse ignores this: every step is finished by Develop.",
    ),
    "enhance.hdr": HelpTopic(
        "HDR tone mapping",
        "Compress the brightest stars while lifting the faint sky.",
        "A gentle highlight shoulder and shadow lift that makes the linear stack "
        "easier to edit. It is not a tone curve: the data stays linear. "
        "A time-lapse ignores this: every step is finished by Develop.",
    ),
    "enhance.lp": HelpTopic(
        "Light pollution",
        "Remove the colour cast and gradient of a bright sky.",
        "Deep sky removes a smooth linear skyglow; best for telescopes and dark "
        "sites. Uneven skyglow handles suburban gradients and wide lenses. "
        "A time-lapse ignores this: every step is finished by Develop.",
    ),
    "enhance.lp_strength": HelpTopic(
        "Light pollution strength",
        "How much of the estimated skyglow is removed.",
        "Start around 50%. Increase until the sky is neutral, then back off if "
        "the Milky Way starts to look flat. Ignored by a time-lapse, which is "
        "finished by Develop.",
    ),
    "enhance.iaa": HelpTopic(
        "Adaptive flat field (IAA)",
        "Iteratively even out strong gradients.",
        "A slower, more aggressive correction for wide-field nightscapes with "
        "heavy light pollution. Try the normal modes first. Ignored by a "
        "time-lapse, which is finished by Develop.",
    ),
    "enhance.stars": HelpTopic(
        "Enhance star light",
        "Boost small-scale star detail after stacking.",
        "Adds a little sparkle without changing star positions. Use it sparingly "
        "on already-sharp data. Ignored by a time-lapse, which is finished by "
        "Develop.",
    ),
    "enhance.stars_amount": HelpTopic(
        "Star enhancement amount",
        "Strength of the star boost.",
        "Around 30-50% is natural. Higher values can create halos around bright "
        "stars. Ignored by a time-lapse, which is finished by Develop.",
    ),
    "enhance.merge": HelpTopic(
        "Merge pixels",
        "Halve the resolution by averaging 2x2 blocks.",
        "A fast way to cut noise and file size for very large stacks. The output "
        "is half the width and height. Ignored by a time-lapse, which is "
        "finished by Develop.",
    ),
    "output.format": HelpTopic(
        "Output format",
        "The file type used when you export an image.",
        "Stack keeps the result in memory; use Export to write a file. "
        "16-bit TIFF keeps the full tonality for further editing. 8-bit JPEG and "
        "PNG are smaller and easier to share. Choose TIFF if you plan to develop "
        "the result in another app.",
    ),
    "output.color": HelpTopic(
        "Colour space",
        "How the linear stack is encoded on disk.",
        "sRGB is correct for the web and most displays. Linear keeps untouched "
        "scene values for another editor; write it as 16-bit TIFF or float FITS, "
        "never as an 8-bit file. A time-lapse always writes sRGB frames.",
    ),
    "output.timelapse": HelpTopic(
        "Time-lapse",
        "Write a sliding stack for every group of frames.",
        "Each output image combines a window of consecutive frames, so the "
        "sequence keeps the full stack's noise advantage while the scene moves. "
        "Every step is saved as it finishes, and running the same job again "
        "resumes from the frames already on disk. Deep-sky and Milky Way modes. "
        "Each step is finished by the Develop profile; the stack-time Enhance, "
        "weighting and Colour controls do not apply.",
    ),
    "output.tl_frames": HelpTopic(
        "Frames per step",
        "How many frames are combined into each time-lapse image.",
        "More frames means a smoother, cleaner sequence but fewer steps and a "
        "shorter video.",
    ),
    "output.tl_sky": HelpTopic(
        "Sky per step",
        "Whether the sky moves from step to step.",
        "Moving sky is the natural time-lapse: each step is stacked around its "
        "own moment, so the Milky Way core crosses the frame while the "
        "foreground stays locked. Fixed field warps every step onto the "
        "reference frame and keeps the stars still.",
    ),
    "output.tl_video": HelpTopic(
        "Encode movie when done",
        "Assemble the saved steps into an H.264 movie.",
        "Each step is written to disk as it finishes, then the frames are "
        "encoded into an MP4 beside them. If ffmpeg is missing the still "
        "sequence is still saved.",
    ),
    "output.tl_fps": HelpTopic(
        "Movie frame rate",
        "Playback speed of the finished time-lapse.",
        "24 fps is the usual cinematic rate. Lower values slow the sequence "
        "down without dropping any frames.",
    ),
    "canvas.compare": HelpTopic(
        "Compare",
        "See the developed image against the neutral version.",
        "After shows the edit, Before shows the neutral image and Split shows "
        "them side by side with a divider you can drag. The Space key toggles "
        "the neutral image too; press it again to return.",
    ),
    "canvas.zoom": HelpTopic(
        "Zoom and pan",
        "Inspect stars at 100% or fit the whole frame.",
        "Scroll to zoom around the pointer, drag to pan, and double-click to "
        "recentre and fit the frame again. Keyboard: + and - zoom, F fits, Z "
        "(or 1) shows 100%, and the arrow keys nudge the view. Right-click for "
        "the same commands without leaving the image.",
    ),
    "canvas.clipping": HelpTopic(
        "Clipping warning",
        "Paint blown highlights red and crushed shadows blue.",
        "A display-only check for lost detail. Red pixels are at or above 100% "
        "and blue pixels are at or below zero; both are unrecoverable in the "
        "export. Adjust highlights, whites, shadows or exposure until the "
        "coloured areas shrink. The warning is never baked into a file.",
    ),
    "app.shortcuts": HelpTopic(
        "Keyboard shortcuts",
        "The keys that speed up a session, grouped by where they apply.",
        "The sheet covers files, the canvas, Develop and the workspace "
        "switches; menus also list their own command keys. Space toggles "
        "before/after, F fits the frame, Z shows 100%, + and - zoom, and the "
        "arrow keys pan. In Develop, J turns the clipping warning on and off. "
        "Esc leaves the active tool.",
    ),
    "canvas.mask": HelpTopic(
        "Sky overlay",
        "Show the current sky/foreground split on the canvas.",
        "Blue is sky, orange is foreground. The overlay is display-only; it is "
        "never baked into the exported photo.",
    ),
    "canvas.streaks": HelpTopic(
        "Paint out a streak",
        "Brush over an aircraft or satellite trail, then stack.",
        "Paint a thin line over the unwanted streak. The next stack removes only "
        "elongated bright objects inside your stroke, so real star trails survive.",
    ),
    "canvas.crop": HelpTopic(
        "Crop",
        "Drag a rectangle to trim the frame.",
        "Crop is applied at export resolution and can be reset at any time. The "
        "aspect ratio is free; hold Shift while drawing for a square.",
    ),
    "canvas.pick": HelpTopic(
        "Pick neutral",
        "Set white balance from a grey or neutral patch.",
        "Click a patch of empty sky that should be neutral. Nightscape Studio "
        "measures its colour and removes the cast without touching the rest of "
        "the frame.",
    ),
    # --------------------------------------------------------------- develop
    "develop.preset": HelpTopic(
        "Presets",
        "A starting point for the whole image.",
        "Presets are mild, reversible sets of develop controls. Apply one, then "
        "adjust the sliders. Nothing is baked until you export.",
    ),
    "develop.part": HelpTopic(
        "Edit target",
        "Choose whether sliders affect the whole image, sky or foreground.",
        "Whole is applied first; Sky and Foreground are layered on top through a "
        "feathered mask. This lets you brighten the Milky Way without lifting the "
        "landscape.",
    ),
    "develop.segment": HelpTopic(
        "Auto segmentation",
        "Find the sky and foreground automatically.",
        "Uses the difference between frames to separate the moving sky from the "
        "static landscape. Correct it with the sky editor when needed.",
    ),
    "develop.feather": HelpTopic(
        "Feather",
        "Soften the transition between sky and foreground edits.",
        "0 gives a crisp horizon. Higher values blend the two treatments over a "
        "wider band, which hides small mask errors.",
    ),
    "develop.auto_stretch": HelpTopic(
        "Auto stretch",
        "A screen-transfer stretch for faint linear data.",
        "Finds the sky's black point and lifts the faint nebulosity with a "
        "midtone curve, the same preview stretch PixInsight and Siril use. "
        "Nothing is clipped at the top, so star cores keep their detail. Best "
        "for linear telescope stacks; for a nightscape it can look flat.",
    ),
    "develop.stretch": HelpTopic(
        "Linear stretch",
        "Lift the faint parts of a linear stack.",
        "An asinh stretch applied in linear light before the tone controls. "
        "All channels share one curve, so the sky stays grey and star colours "
        "keep their ratios. 0 leaves the data untouched; 50 is a good starting "
        "point for a deep-sky stack. Ignored while Auto stretch is on.",
    ),
    "develop.star_balance": HelpTopic(
        "Balance from the stars",
        "White-balance the frame using its own stars.",
        "Measures the colour of the brightest detected stars and adjusts the "
        "channels so their median is neutral. Use it when the Milky Way fills "
        "the frame and there is no clean background patch to pick. It runs "
        "after Subtract sky gradient, so the measurement sees the corrected "
        "background.",
    ),
    "develop.deconvolve": HelpTopic(
        "Deconvolve",
        "Undo some of the blur that the lens and atmosphere added.",
        "Richardson-Lucy sharpening on the linear image before any stretch. "
        "Start with 8-12 iterations; higher values recover finer detail but "
        "begin to ring around bright stars. It is only meaningful on a linear "
        "stack, and it does nothing to a JPEG that has already been stretched. "
        "The preview is a scaled-down copy, so it shows much less of the effect "
        "than the full-resolution export; judge the result once, at 100 %.",
    ),
    "develop.deconvolve_sigma": HelpTopic(
        "Deconvolve radius",
        "How wide the blur is that deconvolution should undo.",
        "The radius in pixels of the Gaussian point-spread function. Around "
        "1-2 px suits a well-focused lens; increase it if stars are visibly "
        "soft. Too large a radius sharpens noise instead of stars.",
    ),
    "develop.background": HelpTopic(
        "Subtract sky gradient",
        "Flatten the light-pollution glow.",
        "Fits a smooth surface to the darkest parts of the sky and subtracts it. "
        "Removes corner glow and sky gradients so the background is even. The "
        "landscape is included in the correction, so its brightness stays put.",
    ),
    "develop.neutralize": HelpTopic(
        "Neutral sky colour",
        "Make the sky background a neutral grey-blue.",
        "Measures the sky background and corrects the colour cast left by the "
        "camera or light pollution. Foreground colours are left alone.",
    ),
    "develop.scnr": HelpTopic(
        "Remove green cast",
        "Suppress the green channel where it dominates.",
        "A light SCNR pass that pulls green back toward the red/blue average. "
        "Useful with light-pollution filters and LED sky glow; it also settles "
        "the green cast around bright stars.",
    ),
    "develop.repair_cores": HelpTopic(
        "Repair star cores",
        "Tame clipped, flat-topped star centres.",
        "Rebuilds the very brightest star pixels with a smooth profile so they "
        "read as white points instead of coloured discs. It only touches values "
        "at the clipping point.",
    ),
    "develop.exposure": HelpTopic(
        "Exposure",
        "Brightness in stops.",
        "Applied in linear light before the tone curve, like changing the shutter "
        "speed. +1 EV doubles the light.",
    ),
    "develop.contrast": HelpTopic(
        "Contrast",
        "Separate the shadows and highlights around the midtones.",
        "A gentle S-curve. Positive values add punch; negative values flatten the "
        "image for a softer look.",
    ),
    "develop.highlights": HelpTopic(
        "Highlights",
        "Recover or brighten the brightest areas.",
        "Negative values pull bright stars and skyglow back; positive values make "
        "them glow more. The effect is masked to bright tones, so shadows stay put.",
    ),
    "develop.shadows": HelpTopic(
        "Shadows",
        "Lift or deepen the dark areas.",
        "Positive values open the foreground and faint sky; negative values add "
        "depth. Masked to dark tones to avoid flattening the whole image.",
    ),
    "develop.whites": HelpTopic(
        "Whites",
        "Move the white point.",
        "Positive values brighten the extreme highlights; negative values pull "
        "them down. Use it after exposure and highlights.",
    ),
    "develop.blacks": HelpTopic(
        "Blacks",
        "Move the black point.",
        "Negative values crush the darkest tones for a cleaner sky; positive "
        "values lift them and reduce contrast.",
    ),
    "develop.temp": HelpTopic(
        "Temperature",
        "Warm or cool the white balance.",
        "Positive values warm the image (more red, less blue); negative values "
        "cool it. Neutralize Sky picks a colour that makes the sky background grey.",
    ),
    "develop.tint": HelpTopic(
        "Tint",
        "Shift the white balance between green and magenta.",
        "Positive values add magenta; negative values add green. Use it to remove "
        "the green cast of some light-pollution filters.",
    ),
    "develop.saturation": HelpTopic(
        "Saturation",
        "Scale all colours equally.",
        "A little goes a long way in astrophotography. Over-saturation clips "
        "colour channels and creates noisy stars.",
    ),
    "develop.vibrance": HelpTopic(
        "Vibrance",
        "Boost muted colours while protecting saturated ones.",
        "A smarter saturation that leaves already vivid stars alone. Good for "
        "bringing out the Milky Way without turning the sky purple.",
    ),
    "develop.clarity": HelpTopic(
        "Clarity",
        "Medium-radius local contrast.",
        "Adds structure to dust lanes and the landscape. High values can produce "
        "halos around bright stars.",
    ),
    "develop.denoise": HelpTopic(
        "Denoise",
        "Reduce chroma and luminance noise.",
        "Applied before sharpening. Keep it low if you have many stacked frames; "
        "raise it for single frames or high-ISO shots.",
    ),
    "develop.sharpen": HelpTopic(
        "Sharpen",
        "Small-radius edge enhancement.",
        "Sharpens stars and landscape detail. Too much creates dark halos and "
        "amplifies noise.",
    ),
    "develop.vignette": HelpTopic(
        "Vignette",
        "Darken or lighten the corners.",
        "Negative values darken the edges (a natural lens look); positive values "
        "lighten them. Good for drawing the eye to the Milky Way.",
    ),
    "develop.grain": HelpTopic(
        "Grain",
        "Add fine film-like texture.",
        "A subtle monochrome grain that can hide banding in smooth skies. Use it "
        "at low strength or not at all.",
    ),
    "develop.black_point": HelpTopic(
        "Black point",
        "The input level mapped to pure black.",
        "Raise it slightly to deepen the sky. Too high clips faint stars and "
        "creates posterised shadows.",
    ),
    "develop.white_point": HelpTopic(
        "White point",
        "The input level mapped to pure white.",
        "Lower it to brighten the highlights or recover a flat-looking image. Too "
        "low clips the brightest stars.",
    ),
    "develop.midtone": HelpTopic(
        "Midtone gamma",
        "Bend the middle of the tone curve.",
        "Values above 1 brighten the midtones; below 1 darken them. The endpoints "
        "stay fixed, so it is safe for highlight detail.",
    ),
    "develop.curve": HelpTopic(
        "Tone curve",
        "Draw an exact luminance response.",
        "Drag the points; double-click the line to add a point, right-click to "
        "remove one. The curve is applied after levels, so it is the final tonal "
        "shape.",
    ),
    "develop.rotation": HelpTopic(
        "Rotation",
        "Level the horizon or add a small tilt.",
        "Rotates around the image centre with reflected edges, then applies the "
        "crop. Use it to straighten a tilted tripod.",
    ),
    "develop.crop": HelpTopic(
        "Crop",
        "Trim the frame non-destructively.",
        "Drag on the canvas to set the crop. The crop is stored in the recipe and "
        "applied at full resolution on export.",
    ),
    "develop.history": HelpTopic(
        "History",
        "Every edit is a step you can return to.",
        "Click a step to jump back. Undo and redo move through the same list. "
        "History lasts until the frame set or the stack changes; it is not "
        "saved in the recipe.",
    ),
    # ---------------------------------------------------------------- export
    "export.kind": HelpTopic(
        "What to export",
        "A single image, an image sequence, or a movie.",
        "Image writes one finished frame. Sequence writes numbered stills. Video "
        "encodes the sequence as H.264, HEVC or ProRes.",
    ),
    "export.format": HelpTopic(
        "File format",
        "The still-image format.",
        "TIFF 16-bit is the archival choice. TIFF 8-bit is compatible with more "
        "apps. JPEG is small; PNG is lossless 8-bit.",
    ),
    "export.quality": HelpTopic(
        "Quality",
        "JPEG quality and video quality.",
        "Higher is better and larger. 90-95 is visually transparent for JPEG. "
        "For video the value maps to a lower CRF (constant quality), so higher "
        "still means better.",
    ),
    "export.resize": HelpTopic(
        "Resize",
        "Scale the export as a percentage of the original.",
        "Use 50% for social sharing and 100% for the archive. Resizing happens "
        "after develop, so sharpening is applied at the final size.",
    ),
    "export.color": HelpTopic(
        "Export colour space",
        "The colour encoding written into the file.",
        "sRGB for screens and the web. Linear for technical pipelines and for "
        "continuing in another editor; it needs 16-bit TIFF or float FITS.",
    ),
    "export.codec": HelpTopic(
        "Video codec",
        "The compression used for the movie.",
        "H.264 is universal. HEVC is smaller but needs a newer player. ProRes is "
        "large and edit-friendly.",
    ),
    "export.fps": HelpTopic(
        "Frame rate",
        "Frames per second in the movie.",
        "24-30 fps looks natural for a nightscape time-lapse. Higher rates need "
        "more source frames.",
    ),
    "export.resolution": HelpTopic(
        "Video size",
        "The output resolution.",
        "Original keeps the full frame. 4K, 1080p and 720p fit within that size "
        "while preserving the aspect ratio.",
    ),
    "export.develop": HelpTopic(
        "Apply develop",
        "Bake the current develop edits into the export.",
        "Turn off to export the neutral stack. The recipe keeps the edits either "
        "way, so you can come back and export again.",
    ),
}

# ------------------------------------------------------------------ registry
def help_tooltip(topic: str, fallback: str = "") -> str:
    """Hover text for a control, using the same words as its help card."""
    info = HELP.get(topic)
    if info is None:
        return fallback
    return f"{info.title}\n{info.summary}"


def help_accessible_name(topic: str, fallback: str = "") -> str:
    info = HELP.get(topic)
    return info.title if info is not None else fallback


_visible = True
_buttons: "weakref.WeakSet[HelpButton]" = weakref.WeakSet()
_cards: list["HelpCard"] = []


def help_visible() -> bool:
    return _visible


def set_help_visible(flag: bool) -> None:
    """Show or hide every help button in the application."""
    global _visible
    _visible = bool(flag)
    for button in list(_buttons):
        try:
            button.setVisible(_visible)
        except RuntimeError:
            pass
    if not _visible:
        for card in list(_cards):
            card.close()


class HelpButton(QToolButton):
    """Small circular "i" that opens a pinned help card."""

    def __init__(self, topic: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.topic = topic
        info = HELP.get(topic)
        self.setText("i")
        self.setObjectName("helpButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(19, 19)
        if info is not None:
            self.setToolTip(f"{info.title}\n{info.summary}")
            self.setAccessibleName(f"Help: {info.title}")
            self.setAccessibleDescription(info.summary)
        self.clicked.connect(self._open)
        _buttons.add(self)
        self.setVisible(_visible)

    def _open(self):
        if self.topic in HELP:
            show_help(self.topic, self)


class HelpCard(QDialog):
    """Non-modal, closable card with the full explanation.

    The body lives in a scroll area: a long explanation is never clipped and
    can always be read to the end, even on a short screen.
    """

    WIDTH = 356
    BAR = 14            # width reserved for the vertical scrollbar

    def __init__(self, topic: HelpTopic, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(topic.title)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setModal(False)
        self.setObjectName("helpCard")
        self.setStyleSheet(
            f"QDialog#helpCard {{ background: {PANEL}; border: 1px solid {BORDER};"
            f" border-radius: 12px; }}"
            f"QLabel {{ color: {TEXT}; }}"
            f"QLabel#helpSummary {{ color: {TEXT_DIM}; font-size: 12px; }}"
            f"QLabel#helpDetail {{ color: {MUTED}; font-size: 12px; }}"
            f"QScrollArea {{ background: transparent; border: 0px; }}"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 13, 16, 12)
        outer.setSpacing(8)

        head = QHBoxLayout()
        marker = QLabel("●")
        marker.setStyleSheet(f"color: {ACCENT}; font-size: 10px;")
        title = QLabel(topic.title)
        title.setStyleSheet("font-size: 14px; font-weight: 700;")
        close = QPushButton("✕")
        close.setProperty("flat", True)
        close.setFixedSize(24, 24)
        close.setCursor(Qt.CursorShape.PointingHandCursor)
        close.setToolTip("Close this help card")
        close.setAccessibleName("Close help card")
        close.clicked.connect(self.close)
        head.addWidget(marker, 0, Qt.AlignmentFlag.AlignTop)
        head.addWidget(title, 1)
        head.addWidget(close, 0)
        outer.addLayout(head)

        body = QWidget()
        body.setAutoFillBackground(False)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(8)

        summary = QLabel(topic.summary)
        summary.setObjectName("helpSummary")
        summary.setWordWrap(True)
        summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        body_layout.addWidget(summary)

        if topic.detail:
            detail = QLabel(topic.detail)
            detail.setObjectName("helpDetail")
            detail.setWordWrap(True)
            detail.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse)
            body_layout.addWidget(detail)

        rule = QFrame()
        rule.setObjectName("separator")
        body_layout.addWidget(rule)
        footnote = QLabel(
            "Help hints can be hidden from View ▸ Show Help Buttons.")
        footnote.setObjectName("hint")
        footnote.setWordWrap(True)
        body_layout.addWidget(footnote)

        body_w = self.WIDTH - 32 - self.BAR
        body.setFixedWidth(body_w)
        body_layout.activate()
        needed = body_layout.totalHeightForWidth(body_w)
        if needed <= 0:
            needed = body.sizeHint().height()

        screen = QGuiApplication.primaryScreen()
        limit = 560
        if screen is not None:
            limit = max(240, int(screen.availableGeometry().height() * 0.62))
        body_h = int(min(max(needed, 120), limit))

        scroll = QScrollArea()
        scroll.setWidget(body)
        scroll.setWidgetResizable(False)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFixedWidth(body_w + self.BAR)
        scroll.setFixedHeight(body_h)
        scroll.viewport().setAutoFillBackground(False)
        outer.addWidget(scroll)

        head_h = head.sizeHint().height()
        self.setFixedSize(
            self.WIDTH, 13 + head_h + 8 + body_h + 12 + 2)


def show_help(topic_key: str, anchor: QWidget | None = None) -> HelpCard:
    """Open (or raise) a help card near ``anchor``."""
    topic = HELP[topic_key]
    # Clicking the same "i" again should bring its card forward rather than
    # stacking identical frameless windows on top of each other.
    for card in list(_cards):
        if getattr(card, "_topic_key", None) == topic_key and card.isVisible():
            card.raise_()
            card.activateWindow()
            return card
    card = HelpCard(topic, anchor.window() if anchor is not None else None)
    card._topic_key = topic_key
    _cards.append(card)
    card.destroyed.connect(lambda *_: _forget(card))

    position = QPoint(200, 200)
    if anchor is not None:
        position = anchor.mapToGlobal(QPoint(anchor.width() + 8, anchor.height() + 4))
    screen = QGuiApplication.screenAt(position) or QGuiApplication.primaryScreen()
    if screen is not None:
        area = screen.availableGeometry()
        x = min(max(position.x(), area.left() + 8), area.right() - card.width() - 8)
        y = min(max(position.y(), area.top() + 8), area.bottom() - card.height() - 8)
        position = QPoint(x, y)
    card.move(position)
    card.show()
    card.raise_()
    return card


def _forget(card: HelpCard) -> None:
    try:
        _cards.remove(card)
    except ValueError:
        pass


def help_label(text: str, topic: str, parent: QWidget | None = None) -> QWidget:
    """A label plus its "i" button, ready to drop into a row."""
    row = QWidget(parent)
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(5)
    label = QLabel(text)
    layout.addWidget(label)
    layout.addWidget(HelpButton(topic), 0, Qt.AlignmentFlag.AlignVCenter)
    layout.addStretch(1)
    return row
