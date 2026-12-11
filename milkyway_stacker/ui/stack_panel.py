"""The Stack inspector: every processing option, with explanations."""

from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    ALIGN_MODELS,
    ALIGN_MODEL_TIPS,
    COLOR_SPACES,
    LIGHT_POLLUTION,
    LIGHT_POLLUTION_TIPS,
    METHOD_TIPS,
    METHODS,
    OUTPUT_FORMAT_TIPS,
    OUTPUT_FORMATS,
    TIMELAPSE_SKIES,
    TIMELAPSE_SKY_TIPS,
    TRAIL_BLEND_TIPS,
    TRAIL_BLENDS,
    TRAIL_FADE_TIPS,
    TRAIL_FADES,
    StackSettings,
)
from ..mask import SkyMask
from .help import HelpButton
from .theme import ACCENT_SOFT, MUTED, TEXT_DIM
from .widgets import (
    ComboField,
    Section,
    SegmentedControl,
    SliderField,
    ToggleField,
    small_button,
)

MODES = {"milky": "Milky Way", "stars": "Deep sky", "trails": "Star trails"}


def _legacy_model(distortion: str) -> str:
    """Map an old Distortion value onto the new Alignment choices."""
    return {"lens": "lens", "complex": "complex"}.get(distortion, "rotation")


class StackPanel(QScrollArea):
    changed = Signal()
    output_changed = Signal()
    edit_mask_requested = Signal()
    clear_streaks_requested = Signal()
    reset_requested = Signal()

    def __init__(self, settings: StackSettings | None = None, parent=None):
        super().__init__(parent)
        self.settings = settings or StackSettings()
        self._loading = False
        self._loaded_reject = (float(self.settings.reject_low),
                               float(self.settings.reject_high))
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        inner = QWidget()
        self.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(12, 4, 10, 12)
        layout.setSpacing(2)

        layout.addWidget(self._build_stack())
        layout.addWidget(self._build_align())
        layout.addWidget(self._build_enhance())
        layout.addWidget(self._build_output())

        footer = QHBoxLayout()
        footer.setSpacing(6)
        reset = small_button(
            "Reset stack settings",
            "Return every stacking option to its recommended default")
        reset.clicked.connect(self.reset_requested.emit)
        footer.addWidget(reset)
        footer.addStretch(1)
        self.cost_label = QLabel("")
        self.cost_label.setObjectName("hint")
        self.cost_label.setWordWrap(True)
        self.cost_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        footer.addWidget(self.cost_label, 1)
        layout.addLayout(footer)
        layout.addStretch(1)

        self._connect()
        self.set_settings(self.settings)

    # ------------------------------------------------------------- building
    def _build_stack(self) -> Section:
        section = Section("Stack", "stack.mode", rule=False)
        self.mode = SegmentedControl(
            [("milky", "Milky Way"), ("stars", "Deep sky"),
             ("trails", "Star trails")], "stack.mode")
        self.mode.set_key(self.settings.mode)
        section.add(self.mode)

        self.method = ComboField("Method", "stack.method", METHODS, METHOD_TIPS)
        section.add(self.method)
        self.sigma = SliderField(
            "Sigma clip", "stack.sigma", 1.0, 5.0, self.settings.reject_low,
            step=0.1, decimals=1, default=4.0)
        section.add(self.sigma)

        self.trail_blend = ComboField(
            "Blend", "trails.blend", TRAIL_BLENDS, TRAIL_BLEND_TIPS)
        section.add(self.trail_blend)
        self.trail_comet = ToggleField(
            "Comet tails", "trails.comet", self.settings.trail_comet)
        section.add(self.trail_comet)
        self.trail_tail = SliderField(
            "Tail length", "trails.tail", 1, 100, self.settings.trail_tail,
            step=1, default=25)
        section.add(self.trail_tail)
        self.trail_fade = ComboField(
            "Fade", "trails.fade", TRAIL_FADES, TRAIL_FADE_TIPS)
        section.add(self.trail_fade)
        self.trail_align = ToggleField(
            "Align trail frames", "trails.align", self.settings.trail_align)
        section.add(self.trail_align)

        self.gap_fill = ToggleField(
            "Fill gaps", "trails.gap", self.settings.gap_fill)
        section.add(self.gap_fill)
        self.gap_auto = ToggleField(
            "Detect gap length", "trails.gap_auto", self.settings.gap_auto)
        section.add(self.gap_auto)
        self.gap_length = SliderField(
            # fill_gaps clamps every value to 3..101, so a wider slider only
            # offered settings that silently did nothing.
            "Gap length", "trails.gap_length", 3, 101, self.settings.gap_length,
            # 21 is the engine's "measure the gap automatically" sentinel;
            # resetting to 12 used to switch auto detection off silently.
            step=1, default=21, suffix=" px")
        section.add(self.gap_length)
        self.gap_sensitivity = SliderField(
            "Gap sensitivity", "trails.gap_sensitivity", 0, 100,
            self.settings.gap_sensitivity, step=1, default=50)
        section.add(self.gap_sensitivity)
        self.gap_amount = SliderField(
            "Gap fill amount", "trails.gap_amount", 0, 100,
            self.settings.gap_amount, step=1, default=100, suffix="%")
        section.add(self.gap_amount)

        self.auto_segment = ToggleField(
            "Auto sky / foreground", "trails.segment", self.settings.auto_segment)
        section.add(self.auto_segment)
        self.show_mask = ToggleField(
            "Show sky overlay", "trails.show_mask", self.settings.show_mask)
        section.add(self.show_mask)

        streak_row = QHBoxLayout()
        streak_row.setSpacing(6)
        self.streak_label = QLabel("No streak painted")
        self.streak_label.setObjectName("hint")
        self.streak_label.setWordWrap(True)
        self.streak_clear = small_button(
            "Clear", "Remove the painted streak mask")
        self.streak_clear.clicked.connect(self.clear_streaks_requested.emit)
        streak_row.addWidget(self.streak_label, 1)
        streak_row.addWidget(self.streak_clear, 0)
        section.add_layout(streak_row)
        streak_hint = QLabel(
            "Brush over an aircraft on the canvas; the next stack removes it.")
        streak_hint.setObjectName("hint")
        streak_hint.setWordWrap(True)
        section.add(streak_hint)
        return section

    def _build_align(self) -> Section:
        section = Section("Align + sky", "align.distortion", expanded=False)
        self.distortion = ComboField(
            "Alignment", "align.distortion", ALIGN_MODELS, ALIGN_MODEL_TIPS)
        section.add(self.distortion)

        mask_row = QHBoxLayout()
        mask_row.setSpacing(6)
        label = QLabel("Sky region")
        label.setStyleSheet(f"color: {TEXT_DIM};")
        mask_row.addWidget(label)
        mask_row.addWidget(HelpButton("align.sky_region"))
        mask_row.addStretch(1)
        self.mask_label = QLabel("All sky")
        self.mask_label.setObjectName("hint")
        self.mask_label.setAlignment(Qt.AlignmentFlag.AlignRight
                                     | Qt.AlignmentFlag.AlignVCenter)
        mask_row.addWidget(self.mask_label)
        self.mask_button = small_button("Edit…", "Draw the sky / horizon")
        self.mask_button.clicked.connect(self.edit_mask_requested.emit)
        mask_row.addWidget(self.mask_button)
        section.add_layout(mask_row)

        self.noise = ToggleField(
            "Reduce dynamic noise", "align.noise", self.settings.reduce_dynamic_noise)
        section.add(self.noise)
        self.local_norm = ToggleField(
            "Normalise sky background", "align.localnorm",
            self.settings.local_norm)
        section.add(self.local_norm)
        self.auto_streaks = ToggleField(
            "Remove satellite trails", "align.streaks",
            self.settings.auto_streaks)
        section.add(self.auto_streaks)
        self.wcs = ToggleField(
            "Use FITS plate solution", "align.wcs", self.settings.wcs_align)
        section.add(self.wcs)
        self.unify = ToggleField(
            "Unify exposure", "align.unify", self.settings.unify_exposure)
        section.add(self.unify)
        self.frame_weight = ToggleField(
            "Weight by sky noise", "align.weight", self.settings.frame_weight)
        section.add(self.frame_weight)
        self.homogenize = ToggleField(
            "Homogenize flats", "align.homogenize", self.settings.homogenize_flats)
        section.add(self.homogenize)
        return section

    def _build_enhance(self) -> Section:
        section = Section("Enhance", "enhance.auto", expanded=False)
        self.auto_brightness = ToggleField(
            "Auto brightness", "enhance.auto", self.settings.auto_brightness)
        section.add(self.auto_brightness)
        self.hdr = ToggleField("HDR tone mapping", "enhance.hdr", self.settings.hdr)
        section.add(self.hdr)
        self.lp = ComboField(
            "Light pollution", "enhance.lp", LIGHT_POLLUTION, LIGHT_POLLUTION_TIPS)
        section.add(self.lp)
        self.lp_strength = SliderField(
            "Strength", "enhance.lp_strength", 0, 100,
            self.settings.light_pollution_strength * 100, step=1, default=50,
            suffix="%")
        section.add(self.lp_strength)
        self.iaa = ToggleField("Adaptive flat field (IAA)", "enhance.iaa",
                               self.settings.iaa)
        section.add(self.iaa)
        self.enhance_stars = ToggleField(
            "Enhance star light", "enhance.stars", self.settings.enhance_stars)
        section.add(self.enhance_stars)
        self.enhance_amount = SliderField(
            "Star amount", "enhance.stars_amount", 0, 100,
            self.settings.enhance_strength * 100, step=1, default=50, suffix="%")
        section.add(self.enhance_amount)
        self.merge_pixels = ToggleField(
            "Merge pixels (half resolution)", "enhance.merge",
            self.settings.merge_pixels)
        section.add(self.merge_pixels)
        return section

    def _build_output(self) -> Section:
        section = Section("Output", "output.format", expanded=False)
        self.format = ComboField(
            "Format", "output.format", OUTPUT_FORMATS, OUTPUT_FORMAT_TIPS)
        section.add(self.format)
        self.color = ComboField("Colour", "output.color", COLOR_SPACES)
        section.add(self.color)
        # The Export dialog is the single place a finished still is written, so
        # these two only act as its defaults.  Without the signal they were
        # silently inert for everything except time-lapse frames.
        self.format.changed.connect(lambda *_: self.output_changed.emit())
        self.color.changed.connect(lambda *_: self.output_changed.emit())
        self.timelapse = ToggleField(
            "Time-lapse sequence", "output.timelapse", self.settings.timelapse)
        section.add(self.timelapse)

        row = QHBoxLayout()
        row.setSpacing(6)
        label = QLabel("Frames / step")
        label.setStyleSheet(f"color: {TEXT_DIM};")
        row.addWidget(label)
        row.addWidget(HelpButton("output.tl_frames"))
        row.addStretch(1)
        self.tl_frames = QSpinBox()
        self.tl_frames.setRange(2, 500)
        self.tl_frames.setValue(int(self.settings.timelapse_frames))
        self.tl_frames.setFixedWidth(78)
        row.addWidget(self.tl_frames)
        section.add_layout(row)

        self.tl_sky = ComboField(
            "Sky per step", "output.tl_sky", TIMELAPSE_SKIES,
            TIMELAPSE_SKY_TIPS)
        self.tl_sky.set_key(self.settings.timelapse_sky)
        section.add(self.tl_sky)

        self.tl_video = ToggleField(
            "Encode movie when done", "output.tl_video",
            self.settings.timelapse_video)
        section.add(self.tl_video)

        fps_row = QHBoxLayout()
        fps_row.setSpacing(6)
        fps_label = QLabel("Movie frame rate")
        fps_label.setStyleSheet(f"color: {TEXT_DIM};")
        fps_row.addWidget(fps_label)
        fps_row.addWidget(HelpButton("output.tl_fps"))
        fps_row.addStretch(1)
        self.tl_fps = QSpinBox()
        self.tl_fps.setRange(1, 120)
        self.tl_fps.setValue(int(self.settings.timelapse_fps))
        self.tl_fps.setSuffix(" fps")
        self.tl_fps.setFixedWidth(92)
        fps_row.addWidget(self.tl_fps)
        self.tl_fps_widget = QWidget()
        self.tl_fps_widget.setLayout(fps_row)
        section.add(self.tl_fps_widget)

        self.tl_note = QLabel(
            "A time-lapse is finished by the Develop profile: light pollution, "
            "tone, star, merge, weighting and colour controls above do not "
            "apply to its frames.")
        self.tl_note.setObjectName("hint")
        self.tl_note.setWordWrap(True)
        section.add(self.tl_note)
        return section

    # ------------------------------------------------------------- wiring
    def _connect(self):
        for widget in (
            self.sigma, self.trail_tail, self.gap_length, self.gap_sensitivity,
            self.gap_amount, self.lp_strength, self.enhance_amount,
        ):
            widget.changed.connect(self._changed)
        for combo in (self.method, self.trail_blend, self.trail_fade,
                      self.distortion, self.lp, self.format, self.color,
                      self.tl_sky):
            combo.changed.connect(self._changed)
        for toggle in (
            self.trail_comet, self.trail_align, self.gap_fill, self.gap_auto,
            self.auto_segment, self.show_mask, self.noise, self.wcs, self.unify,
            self.homogenize, self.auto_brightness, self.hdr, self.iaa,
            self.enhance_stars, self.merge_pixels, self.timelapse,
            self.tl_video,
        ):
            toggle.changed.connect(self._changed)
        self.mode.changed.connect(self._mode_changed)
        self.tl_frames.valueChanged.connect(self._changed)
        self.tl_fps.valueChanged.connect(self._changed)
        self.gap_fill.changed.connect(self._update_enabled)
        self.gap_auto.changed.connect(self._update_enabled)
        self.trail_align.changed.connect(self._update_enabled)
        self.trail_comet.changed.connect(self._update_enabled)
        self.trail_blend.changed.connect(self._update_enabled)
        self.lp.changed.connect(self._update_enabled)
        self.enhance_stars.changed.connect(self._update_enabled)
        self.timelapse.changed.connect(self._update_enabled)
        self.method.changed.connect(self._update_enabled)
        self.mode.changed.connect(self._update_enabled)

    def _changed(self, *_):
        if self._loading:
            return
        self.settings = self.collect()
        self._update_enabled()
        self.changed.emit()

    def _mode_changed(self, mode: str):
        if mode == "trails":
            self.method.set_key("select")
        elif mode == "milky":
            # A nightscape is the one scene where the landscape must survive:
            # default to the freeze method so the ground comes from the
            # reference frame instead of smearing across the sequence.
            self.method.set_key("freeze")
            self.auto_segment.setChecked(True)
        self.settings = self.collect()
        self._update_enabled()
        self.changed.emit()

    def _update_enabled(self, *_):
        mode = self.mode.key() or "milky"
        trails = mode == "trails"
        milky = mode == "milky"
        method = self.method.key() or "select"
        align_only = method == "align_only"

        self.method.setVisible(not trails)
        self.sigma.setVisible(not trails)
        for widget in (
            self.trail_blend, self.trail_comet, self.trail_fade,
            self.trail_align, self.gap_fill, self.gap_auto, self.gap_length,
            self.gap_sensitivity, self.gap_amount,
        ):
            widget.setVisible(trails)
        # The sky/ground mask controls belong to any scene that keeps the
        # landscape: star trails for the sky-only blend, Milky Way for freeze.
        ground_scene = trails or (milky and method == "freeze")
        self.auto_segment.setVisible(ground_scene)
        self.show_mask.setVisible(ground_scene)
        self.trail_tail.setVisible(trails and self.trail_comet.isChecked()
                                   and (self.trail_blend.key() == "lighten"))
        self.trail_fade.setVisible(trails and self.trail_comet.isChecked()
                                   and (self.trail_blend.key() == "lighten"))
        self.trail_comet.setEnabled(trails and self.trail_blend.key() == "lighten")
        gap_on = trails and self.gap_fill.isChecked()
        self.gap_auto.setVisible(gap_on)
        self.gap_length.setVisible(gap_on)
        self.gap_sensitivity.setVisible(gap_on)
        self.gap_amount.setVisible(gap_on)
        self.gap_length.setEnabled(trails and self.gap_fill.isChecked()
                                   and not self.gap_auto.isChecked())
        self.gap_sensitivity.setEnabled(trails and self.gap_fill.isChecked())
        self.gap_amount.setEnabled(trails and self.gap_fill.isChecked())
        self.sigma.setEnabled(not trails and method in ("select", "freeze"))
        stars = not trails
        star_ops = stars and not align_only
        timelapse_on = star_ops and self.timelapse.isChecked()
        self.local_norm.setEnabled(star_ops and not timelapse_on)
        self.auto_streaks.setEnabled(star_ops and not timelapse_on)
        self.frame_weight.setEnabled(
            not trails and method in ("select", "freeze", "accumulate")
            and not timelapse_on)
        self.distortion.setEnabled((not trails) or self.trail_align.isChecked())

        lp_on = self.lp.key() not in ("", "off")
        self.lp.setEnabled(star_ops and not timelapse_on)
        self.lp_strength.setEnabled(star_ops and lp_on and not timelapse_on)
        self.iaa.setEnabled(star_ops and lp_on and not timelapse_on)
        self.auto_brightness.setEnabled(not align_only and not timelapse_on)
        self.hdr.setEnabled(not align_only and not timelapse_on)
        self.enhance_stars.setEnabled(star_ops and not timelapse_on)
        self.enhance_amount.setEnabled(
            star_ops and self.enhance_stars.isChecked() and not timelapse_on)
        self.merge_pixels.setEnabled(not align_only and not timelapse_on)
        # Align only always writes 16-bit linear TIFFs; format and colour are
        # only Export-dialog defaults, so leaving them live would lie.
        self.format.setEnabled(not align_only)
        self.color.setEnabled(not timelapse_on and not align_only)
        # The time-lapse is rendered through the Develop profile, so the
        # stack-time Enhance stage and the colour-space choice never run.
        self.tl_note.setVisible(timelapse_on)
        self.timelapse.setEnabled(star_ops)
        self.tl_frames.setEnabled(timelapse_on)
        self.tl_sky.setEnabled(timelapse_on)
        self.tl_video.setEnabled(timelapse_on)
        self.tl_fps.setEnabled(timelapse_on and self.tl_video.isChecked())

        # Keep irrelevant controls out of sight so the inspector stays calm.
        self.distortion.setVisible(stars or self.trail_align.isChecked())
        for widget in (self.lp, self.enhance_stars, self.merge_pixels,
                       self.timelapse):
            widget.setVisible(stars)
        self.lp_strength.setVisible(stars and lp_on)
        self.iaa.setVisible(stars and lp_on)
        self.enhance_amount.setVisible(stars and self.enhance_stars.isChecked())
        self.tl_frames.setVisible(stars and self.timelapse.isChecked())
        self.tl_sky.setVisible(stars and self.timelapse.isChecked())
        self.tl_video.setVisible(stars and self.timelapse.isChecked())
        self.tl_fps_widget.setVisible(
            stars and self.timelapse.isChecked() and self.tl_video.isChecked())

    # --------------------------------------------------------------- state
    def set_settings(self, settings: StackSettings):
        self._loading = True
        self.settings = settings
        self.mode.set_key(settings.mode)
        self.method.set_key(settings.method)
        self.sigma.set_value(settings.reject_low)
        self._loaded_reject = (float(settings.reject_low),
                               float(settings.reject_high))
        self.trail_blend.set_key(settings.trail_blend)
        self.trail_comet.setChecked(settings.trail_comet)
        self.trail_tail.set_value(settings.trail_tail)
        self.trail_fade.set_key(settings.trail_fade)
        self.trail_align.setChecked(settings.trail_align)
        self.gap_fill.setChecked(settings.gap_fill)
        self.gap_auto.setChecked(settings.gap_auto)
        self.gap_length.set_value(settings.gap_length)
        self.gap_sensitivity.set_value(settings.gap_sensitivity)
        self.gap_amount.set_value(settings.gap_amount)
        self.auto_segment.setChecked(settings.auto_segment)
        self.show_mask.setChecked(settings.show_mask)
        self.distortion.set_key(
            settings.align_model or _legacy_model(settings.distortion))
        self.noise.setChecked(settings.reduce_dynamic_noise)
        self.local_norm.setChecked(settings.local_norm)
        self.auto_streaks.setChecked(settings.auto_streaks)
        self.wcs.setChecked(settings.wcs_align)
        self.unify.setChecked(settings.unify_exposure)
        self.frame_weight.setChecked(settings.frame_weight)
        self.homogenize.setChecked(settings.homogenize_flats)
        self.auto_brightness.setChecked(settings.auto_brightness)
        self.hdr.setChecked(settings.hdr)
        self.lp.set_key(settings.light_pollution)
        self.lp_strength.set_value(settings.light_pollution_strength * 100)
        self.iaa.setChecked(settings.iaa)
        self.enhance_stars.setChecked(settings.enhance_stars)
        self.enhance_amount.set_value(settings.enhance_strength * 100)
        self.merge_pixels.setChecked(settings.merge_pixels)
        self.format.set_key(settings.output_format)
        self.color.set_key(settings.color_space)
        self.timelapse.setChecked(settings.timelapse)
        self.tl_frames.setValue(int(settings.timelapse_frames))
        self.tl_sky.set_key(settings.timelapse_sky)
        self.tl_video.setChecked(settings.timelapse_video)
        self.tl_fps.setValue(int(settings.timelapse_fps))
        self._loading = False
        self._update_enabled()

    def collect(self) -> StackSettings:
        mode = self.mode.key() or "milky"
        method = self.method.key() or "select"
        trails = mode == "trails"
        if trails:
            method = "select"
        # Controls that are hidden in trails mode must not keep influencing the
        # result (they used to: a checked "Merge pixels" from stars mode still
        # shrank the trails output, and a hidden Time-lapse made Stack fail).
        # Rebuild from the current settings object so every field that has no
        # widget (rejection, screening, preview limits) survives a recipe.
        return dataclasses.replace(
            self.settings,
            mode=mode,
            method=method,
            trail_blend=self.trail_blend.key() or "lighten",
            trail_comet=self.trail_comet.isChecked(),
            trail_tail=self.trail_tail.value(),
            trail_fade=self.trail_fade.key() or "end",
            trail_align=self.trail_align.isChecked(),
            gap_fill=self.gap_fill.isChecked(),
            gap_auto=self.gap_auto.isChecked(),
            gap_length=int(round(self.gap_length.value())),
            gap_sensitivity=self.gap_sensitivity.value(),
            gap_amount=self.gap_amount.value(),
            auto_segment=self.auto_segment.isChecked(),
            show_mask=self.show_mask.isChecked(),
            auto_brightness=False if trails else self.auto_brightness.isChecked(),
            hdr=False if trails else self.hdr.isChecked(),
            reduce_dynamic_noise=self.noise.isChecked(),
            local_norm=False if (
                trails or method == "align_only"
                or self.timelapse.isChecked()
            ) else self.local_norm.isChecked(),
            auto_streaks=False if (
                trails or method == "align_only"
                or self.timelapse.isChecked()
            ) else self.auto_streaks.isChecked(),
            wcs_align=self.wcs.isChecked(),
            unify_exposure=self.unify.isChecked(),
            frame_weight=self.frame_weight.isChecked(),
            homogenize_flats=self.homogenize.isChecked(),
            distortion={"lens": "lens", "complex": "complex"}.get(
                self.distortion.key() or "", "off"),
            align_model=self.distortion.key() or "rotation",
            light_pollution="off" if trails else (self.lp.key() or "off"),
            light_pollution_strength=self.lp_strength.value() / 100.0,
            iaa=False if trails else self.iaa.isChecked(),
            enhance_stars=False if trails else self.enhance_stars.isChecked(),
            enhance_strength=self.enhance_amount.value() / 100.0,
            merge_pixels=False if trails else self.merge_pixels.isChecked(),
            color_space=self.color.key() or "srgb",
            output_format=self.format.key() or "tiff",
            timelapse=False if trails else self.timelapse.isChecked(),
            timelapse_frames=int(self.tl_frames.value()),
            timelapse_sky=self.tl_sky.key() or "moving",
            timelapse_video=self.tl_video.isChecked(),
            timelapse_fps=int(self.tl_fps.value()),
            # The single "Sigma clip" slider drives both rejection tails.  It
            # used to write a ``sigma`` field that the stacker never read, so
            # moving it changed nothing.  Keep an independently loaded high
            # tail until the slider is actually moved, so a recipe with asymmetric
            # rejection survives a load/save round-trip.
            reject_low=float(self.sigma.value()),
            reject_high=(
                float(self._loaded_reject[1])
                if abs(float(self.sigma.value()) - self._loaded_reject[0]) < 1e-9
                else float(self.sigma.value())
            ),
        )

    def set_mask_label(self, mask: SkyMask):
        self.mask_label.setText(mask.label())

    def set_streak_state(self, has_mask: bool):
        if has_mask:
            self.streak_label.setText("Streak mask ready")
            self.streak_label.setStyleSheet(f"color: {ACCENT_SOFT}; font-size: 11px;")
        else:
            self.streak_label.setText("No streak painted")
            self.streak_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        self.streak_clear.setEnabled(bool(has_mask))

    def set_busy(self, busy: bool):
        self.setEnabled(not busy)
