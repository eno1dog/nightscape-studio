"""Yellow-flag suggestions that make the app easier to use."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import StackSettings
from ..mask import SkyMask


@dataclass
class Hint:
    level: str          # info | tip | warn
    text: str
    action: str = ""    # optional action id understood by the main window


def collect_hints(
    settings: StackSettings,
    n_stars: int,
    n_darks: int,
    n_flats: int,
    mask: SkyMask,
    output_path: str,
    workspace: str = "stack",
    has_result: bool = False,
    skipped: int = 0,
    total: int = 0,
    sky_fraction: float = 1.0,
) -> list[Hint]:
    hints: list[Hint] = []

    if workspace == "develop":
        # Developing cannot begin without a stack, and once one exists the
        # stacking advice below is irrelevant.
        if not has_result:
            hints.append(Hint(
                "info",
                "Stack your star frames first — Develop unlocks as soon as a "
                "stack finishes.",
                "add_stars"))
        else:
            if skipped > 0 and total > 0:
                hints.append(Hint(
                    "warn",
                    f"{skipped} of {total} frames were skipped (too few stars "
                    "or poor quality), so the stack used the rest. Marking a "
                    "sky region usually gets them back.",
                    "edit_mask"))
            if 0.0 < sky_fraction < 0.02:
                hints.append(Hint(
                    "warn",
                    "Auto sky / foreground found almost no sky. Paint the sky "
                    "region so the landscape is not stacked as stars.",
                    "edit_mask"))
            hints.append(Hint(
                "tip",
                "The Sky and Foreground targets take separate adjustments, so "
                "you can lift the Milky Way without brightening the landscape."))
            hints.append(Hint(
                "info",
                "Export writes a full-resolution JPEG for sharing or a 16-bit "
                "TIFF for further editing.",
                "choose_output"))
        return hints

    if n_stars == 0:
        hints.append(Hint("info", "Add your star photos to get started. "
                                  "RAW files from most cameras are supported.",
                          "add_stars"))
        return hints

    if n_stars == 1:
        hints.append(Hint("warn", "Only one star image: there is nothing to stack yet.",
                          "add_stars"))

    if settings.mode != "trails":
        if settings.method in ("select", "freeze") and n_stars < 4:
            hints.append(Hint(
                "warn",
                f"{'Select best pixels' if settings.method == 'select' else 'Freeze ground'} "
                f"works best with 4 or more frames; with {n_stars} the result will use "
                "simple accumulation.",
            ))
        if settings.method == "accumulate" and n_stars >= 10:
            hints.append(Hint(
                "tip",
                "Select best pixels removes satellites, planes and hot pixels. "
                "Try it with 10+ frames.",
            ))
        if getattr(settings, "align_model", "") == "complex":
            hints.append(Hint(
                "tip",
                "Complex alignment is slower. Use Rotation + lens for ordinary "
                "wide lenses.",
            ))
        if mask.is_all() and n_stars >= 2 and settings.method != "freeze":
            hints.append(Hint(
                "tip",
                "If the horizon or landscape is visible, mark the sky region so the "
                "ground is ignored during alignment.",
                "edit_mask",
            ))
        if settings.method == "freeze" and mask.is_all():
            hints.append(Hint(
                "info",
                "Freeze ground keeps the foreground sharp and stacks only the sky. "
                "Mark the sky region so the ground is excluded.",
                "edit_mask",
            ))
        if settings.mode == "milky":
            hints.append(Hint(
                "tip",
                "The landscape is taken from your chosen base frame (double-click "
                "a thumbnail), so pick one where the foreground is sharp.",
            ))
        if settings.timelapse and n_stars < settings.timelapse_frames:
            hints.append(Hint(
                "warn",
                f"Time-lapse needs at least {settings.timelapse_frames} star images "
                f"({n_stars} added). Add more frames or lower the frame count.",
            ))
        if settings.light_pollution == "uneven" and n_stars < 4:
            hints.append(Hint(
                "info",
                "Uneven light pollution removal is more reliable with several frames.",
            ))
    else:
        hints.append(Hint(
            "info",
            "Star trails: keep the camera locked on a tripod. Frames are used "
            "exactly as shot unless you turn on Align trail frames.",
        ))
        if settings.trail_comet and settings.trail_blend != "lighten":
            hints.append(Hint(
                "info",
                "Comet tails only apply to the Lighten blend mode.",
            ))

    if n_darks == 0 and n_stars >= 2:
        hints.append(Hint(
            "tip",
            "No dark frames added. Dark frames remove hot pixels and fixed noise; "
            "4–16 frames at the same exposure and temperature work well.",
            "add_darks",
        ))
    if n_flats == 0 and n_stars >= 2:
        hints.append(Hint(
            "tip",
            "No flat frames added. Flat frames correct vignetting and dust shadows.",
            "add_flats",
        ))

    if settings.method == "align_only":
        hints.append(Hint(
            "info",
            "Align only exports linear 16-bit TIFF frames into a folder — "
            "enhancement options are not applied.",
        ))
    elif settings.timelapse:
        hints.append(Hint(
            "info",
            "Time-lapse writes one numbered frame per group of images into the "
            "folder you choose when you press Stack.",
        ))
    elif settings.mode != "trails":
        hints.append(Hint(
            "tip",
            "Stack once, perfect the look in Develop, then press Export for a "
            "TIFF, JPEG, PNG, sequence or movie.",
            "choose_output",
        ))

    if settings.merge_pixels:
        hints.append(Hint(
            "info",
            "Merge pixels halves the output resolution. Use it for very large stacks "
            "or small output files.",
        ))

    order = {"warn": 0, "info": 1, "tip": 2}
    hints.sort(key=lambda h: order.get(h.level, 3))
    return hints[:5]
