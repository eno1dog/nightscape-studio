"""The Develop inspector: a full non-destructive editing stack."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..config import PRESET_LABELS, PRESET_NAMES, Adjustments, DevelopSettings
from ..develop import PRESETS, preset_settings
from .help import HelpButton
from .widgets import (
    HistogramView,
    Section,
    SegmentedControl,
    SliderField,
    ToggleField,
    ToneCurve,
    small_button,
)

SLIDER_SPECS = {
    "exposure": ("Exposure", "develop.exposure", -5.0, 5.0, 0.05, 2, " EV"),
    "contrast": ("Contrast", "develop.contrast", -100.0, 100.0, 1, 0, ""),
    "highlights": ("Highlights", "develop.highlights", -100.0, 100.0, 1, 0, ""),
    "shadows": ("Shadows", "develop.shadows", -100.0, 100.0, 1, 0, ""),
    "whites": ("Whites", "develop.whites", -100.0, 100.0, 1, 0, ""),
    "blacks": ("Blacks", "develop.blacks", -100.0, 100.0, 1, 0, ""),
    "saturation": ("Saturation", "develop.saturation", -100.0, 100.0, 1, 0, ""),
    "vibrance": ("Vibrance", "develop.vibrance", -100.0, 100.0, 1, 0, ""),
    "clarity": ("Clarity", "develop.clarity", -100.0, 100.0, 1, 0, ""),
    "denoise": ("Denoise", "develop.denoise", 0.0, 100.0, 1, 0, ""),
    "sharpen": ("Sharpen", "develop.sharpen", 0.0, 100.0, 1, 0, ""),
    "vignette": ("Vignette", "develop.vignette", -100.0, 100.0, 1, 0, ""),
    "grain": ("Grain", "develop.grain", 0.0, 100.0, 1, 0, ""),
    "black_point": ("Black point", "develop.black_point", 0.0, 0.25, 0.005, 3, ""),
    "white_point": ("White point", "develop.white_point", 0.5, 1.0, 0.005, 3, ""),
    "midtone": ("Midtone gamma", "develop.midtone", 0.2, 3.0, 0.01, 2, ""),
}


class DevelopPanel(QScrollArea):
    """Scrollable inspector editing a :class:`DevelopSettings`."""

    changed = Signal()
    preset_applied = Signal(str)
    neutralize_requested = Signal()
    pick_requested = Signal()
    edit_mask_requested = Signal()
    crop_requested = Signal()
    crop_reset_requested = Signal()
    reset_requested = Signal()

    def __init__(self, settings: DevelopSettings | None = None, parent=None):
        super().__init__(parent)
        self.develop = settings or DevelopSettings()
        self._part = self.develop.part or "whole"
        self._loading = False
        self._sliders: dict[str, SliderField] = {}
        self._preset_buttons: dict[str, QPushButton] = {}

        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        inner = QWidget()
        self.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(12, 4, 10, 12)
        layout.setSpacing(2)

        layout.addWidget(self._build_presets())
        self.histogram = HistogramView()
        layout.addWidget(self.histogram)
        layout.addWidget(self._build_target())
        layout.addWidget(self._build_light())
        layout.addWidget(self._build_color())
        layout.addWidget(self._build_calibration())
        layout.addWidget(self._build_detail())
        layout.addWidget(self._build_effects())
        layout.addWidget(self._build_levels())
        layout.addWidget(self._build_curve())
        layout.addWidget(self._build_geometry())

        footer = QHBoxLayout()
        footer.setSpacing(6)
        reset = small_button("Reset all develop", "Return every control to neutral")
        reset.clicked.connect(self.reset_requested.emit)
        footer.addWidget(reset)
        footer.addStretch(1)
        layout.addLayout(footer)
        layout.addStretch(1)

        self._refresh_controls()

    # ------------------------------------------------------------- building
    def _build_presets(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("section")
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(2, 9, 2, 3)
        outer.setSpacing(8)
        head = QHBoxLayout()
        head.setContentsMargins(2, 2, 0, 0)
        title = QLabel("PRESETS")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addWidget(HelpButton("develop.preset"))
        head.addStretch(1)
        outer.addLayout(head)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        group = QButtonGroup(frame)
        group.setExclusive(True)
        for index, name in enumerate(PRESET_NAMES):
            button = QPushButton(PRESET_LABELS.get(name, name))
            button.setCheckable(True)
            button.setProperty("preset", True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _=False, n=name: self.apply_preset(n))
            group.addButton(button)
            self._preset_buttons[name] = button
            grid.addWidget(button, index // 2, index % 2)
        outer.addLayout(grid)
        return frame

    def _build_target(self) -> Section:
        section = Section("Target", "develop.part")
        self.part_control = SegmentedControl(
            [("whole", "Whole"), ("sky", "Sky"), ("foreground", "Foreground")],
            "develop.part")
        self.part_control.set_key(self._part)
        self.part_control.changed.connect(self._part_changed)
        section.add(self.part_control)

        self.segment_toggle = ToggleField(
            "Auto sky / foreground", "develop.segment",
            self.develop.segmentation)
        self.segment_toggle.changed.connect(self._segment_changed)
        section.add(self.segment_toggle)

        self.feather = SliderField(
            "Feather", "develop.feather", 0, 100, self.develop.edge, step=1,
            default=25.0)
        self.feather.changed.connect(self._feather_changed)
        section.add(self.feather)

        mask_row = QHBoxLayout()
        mask_row.setSpacing(6)
        edit = small_button("Edit sky region…", "Correct the auto mask")
        edit.clicked.connect(self.edit_mask_requested.emit)
        mask_row.addWidget(edit)
        mask_row.addStretch(1)
        self.parts_hint = QLabel("")
        self.parts_hint.setObjectName("hint")
        mask_row.addWidget(self.parts_hint)
        section.add_layout(mask_row)

        self.auto_stretch = ToggleField(
            "Auto stretch (deep sky)", "develop.auto_stretch",
            self.develop.auto_stretch)
        self.auto_stretch.changed.connect(self._auto_stretch_changed)
        section.add(self.auto_stretch)

        self.stretch = SliderField(
            "Linear stretch", "develop.stretch", 0, 100,
            float(getattr(self.develop, "stretch", 0.0)), step=1,
            default=0.0)
        self.stretch.changed.connect(self._stretch_changed)
        section.add(self.stretch)
        self.stretch.setEnabled(not self.develop.auto_stretch)
        return section

    def _build_light(self) -> Section:
        section = Section("Light", "develop.exposure")
        for key in ("exposure", "contrast", "highlights", "shadows", "whites",
                    "blacks"):
            section.add(self._make_slider(key))
        return section

    def _build_color(self) -> Section:
        section = Section("Colour", "develop.temp")
        self.temp_slider = SliderField(
            "Temperature", "develop.temp", -100, 100, 0, step=1)
        self.temp_slider.changed.connect(self._temperature_changed)
        self.tint_slider = SliderField(
            "Tint", "develop.tint", -100, 100, 0, step=1)
        self.tint_slider.changed.connect(self._tint_changed)
        section.add(self.temp_slider)
        section.add(self.tint_slider)
        for key in ("saturation", "vibrance"):
            section.add(self._make_slider(key))

        wb_row = QHBoxLayout()
        wb_row.setSpacing(6)
        neutral = small_button("Neutralize sky", "Make the sky background neutral")
        neutral.clicked.connect(self.neutralize_requested.emit)
        pick = small_button("Pick neutral", "Click a neutral patch on the canvas")
        pick.clicked.connect(self.pick_requested.emit)
        wb_row.addWidget(neutral)
        wb_row.addWidget(pick)
        wb_row.addStretch(1)
        section.add_layout(wb_row)
        return section

    def _build_calibration(self) -> Section:
        section = Section("Pre-processing", "develop.background",
                          expanded=False)
        for key, label in (
            ("background", "Subtract sky gradient"),
            ("neutralize", "Neutral sky colour"),
            ("scnr", "Remove green cast"),
            ("repair_cores", "Repair star cores"),
            ("star_balance", "Balance from the stars"),
        ):
            field = ToggleField(label, f"develop.{key}",
                                bool(getattr(self.develop, key)))
            field.changed.connect(
                lambda value, k=key: self._flag_changed(k, value))
            section.add(field)
            setattr(self, f"flag_{key}", field)

        self.deconvolve = SliderField(
            "Deconvolve (linear)", "develop.deconvolve", 0.0, 40.0,
            float(getattr(self.develop, "deconvolve", 0)), step=1,
            default=0.0)
        self.deconvolve.changed.connect(self._deconvolve_changed)
        section.add(self.deconvolve)
        self.deconvolve_sigma = SliderField(
            "Deconvolve radius", "develop.deconvolve_sigma", 0.6, 3.0,
            float(getattr(self.develop, "deconvolve_sigma", 1.2)),
            step=0.1, decimals=1, suffix=" px", default=1.2)
        self.deconvolve_sigma.changed.connect(self._deconvolve_sigma_changed)
        section.add(self.deconvolve_sigma)
        deconv_hint = QLabel(
            "Deconvolution runs at full resolution on export; this proxy "
            "preview shows only a small part of it.")
        deconv_hint.setObjectName("hint")
        deconv_hint.setWordWrap(True)
        section.add(deconv_hint)
        return section

    def _build_detail(self) -> Section:
        section = Section("Detail", "develop.clarity")
        for key in ("clarity", "denoise", "sharpen"):
            section.add(self._make_slider(key))
        return section

    def _build_effects(self) -> Section:
        section = Section("Effects", "develop.vignette", expanded=False)
        for key in ("vignette", "grain"):
            section.add(self._make_slider(key))
        return section

    def _build_levels(self) -> Section:
        section = Section("Levels", "develop.black_point", expanded=False)
        for key in ("black_point", "white_point", "midtone"):
            section.add(self._make_slider(key))
        return section

    def _build_curve(self) -> Section:
        section = Section("Curve", "develop.curve", expanded=False)
        self.curve = ToneCurve()
        self.curve.set_points(self.develop.adjustments(self._part).curve_points)
        self.curve.changed.connect(self._curve_changed)
        section.add(self.curve)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.curve_reset = small_button("Reset curve", "Return the curve to a straight line")
        self.curve_reset.clicked.connect(self.curve.reset)
        row.addWidget(self.curve_reset)
        row.addStretch(1)
        section.add_layout(row)
        return section

    def _build_geometry(self) -> Section:
        section = Section("Geometry", "develop.rotation", expanded=False)
        self.rotation = SliderField(
            "Rotation", "develop.rotation", -45.0, 45.0,
            self.develop.rotation, step=0.1, decimals=1, suffix="°",
            default=0.0)
        self.rotation.changed.connect(self._rotation_changed)
        section.add(self.rotation)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.crop_button = small_button("Crop…", "Drag a crop rectangle on the canvas")
        self.crop_button.clicked.connect(self.crop_requested.emit)
        self.crop_reset = small_button("Reset crop", "Remove the crop")
        self.crop_reset.clicked.connect(self.crop_reset_requested.emit)
        row.addWidget(self.crop_button)
        row.addWidget(self.crop_reset)
        row.addStretch(1)
        section.add_layout(row)
        hint = QLabel("Crop and rotation are applied at full resolution on export.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        section.add(hint)
        return section

    def _make_slider(self, key: str) -> SliderField:
        label, topic, low, high, step, decimals, suffix = SLIDER_SPECS[key]
        neutral = float(Adjustments().__dict__.get(key, 0.0))
        field = SliderField(
            label, topic, low, high,
            self.develop.adjustments(self._part).__dict__.get(key, neutral),
            step=step, decimals=decimals, suffix=suffix, default=neutral)
        field.changed.connect(lambda value, k=key: self._slider_changed(k, value))
        self._sliders[key] = field
        return field

    # ---------------------------------------------------------------- state
    def collect(self) -> DevelopSettings:
        self.develop.part = self._part
        return self.develop

    def set_develop(self, settings: DevelopSettings):
        self._loading = True
        self.develop = settings
        if settings.part not in ("whole", "sky", "foreground"):
            settings.part = "whole"
        self._part = settings.part
        self.part_control.set_key(self._part)
        self._refresh_controls()
        self._loading = False

    def part(self) -> str:
        return self._part

    def set_parts_available(self, sky: bool, foreground: bool = True):
        self.part_control.set_option_enabled("sky", sky)
        self.part_control.set_option_enabled("foreground", foreground)
        self.edit_mask_enabled = sky
        # Without a mask the segmentation controls cannot do anything, so keep
        # the inspector quiet until one exists.
        self.segment_toggle.setVisible(sky)
        self.feather.setVisible(sky)
        if not sky and self._part in ("sky", "foreground"):
            self._part = "whole"
            self.part_control.set_key("whole")
            self._refresh_controls()
        self.parts_hint.setText("" if sky else "No sky mask")

    def set_crop(self, crop: list[float] | None):
        self.develop.crop = list(map(float, crop)) if crop else None
        self._update_crop_button()

    def set_histogram(self, data: dict | None):
        self.histogram.set_histogram(data)

    def set_busy(self, busy: bool):
        self.setEnabled(not busy)

    def set_preset_name(self, name: str):
        button = self._preset_buttons.get(name)
        if button is not None:
            button.setChecked(True)

    # --------------------------------------------------------------- helpers
    def _refresh_controls(self):
        self._loading = True
        adj = self.develop.adjustments(self._part)
        for key, field in self._sliders.items():
            field.set_value(float(getattr(adj, key, field.value())))
        self.segment_toggle.setChecked(self.develop.segmentation)
        self.feather.set_value(self.develop.edge)
        self.auto_stretch.setChecked(self.develop.auto_stretch)
        self.stretch.set_value(float(getattr(self.develop, "stretch", 0.0)))
        self.stretch.setEnabled(not self.develop.auto_stretch)
        for key in ("background", "neutralize", "scnr", "repair_cores",
                    "star_balance"):
            field = getattr(self, f"flag_{key}", None)
            if field is not None:
                field.setChecked(bool(getattr(self.develop, key)))
        self.deconvolve.set_value(float(getattr(self.develop, "deconvolve", 0)))
        self.deconvolve_sigma.set_value(
            float(getattr(self.develop, "deconvolve_sigma", 1.2)))
        self.rotation.set_value(self.develop.rotation)
        self.curve.set_points(adj.curve_points)
        self._refresh_temp_tint(adj)
        self._update_crop_button()
        self.set_preset_name(self.develop.preset)
        self._loading = False

    def _refresh_temp_tint(self, adj: Adjustments):
        ratio = max(1e-6, adj.wb_r / max(1e-6, adj.wb_b))
        temp = 150.0 * math.log2(ratio)
        tint = -200.0 * math.log2(max(1e-6, adj.wb_g))
        self.temp_slider.set_value(max(-100.0, min(100.0, temp)))
        self.tint_slider.set_value(max(-100.0, min(100.0, tint)))

    def _update_crop_button(self):
        self.crop_button.setText("Crop set…" if self.develop.crop else "Crop…")
        self.crop_reset.setEnabled(self.develop.crop is not None)

    # -------------------------------------------------------------- handlers
    def _slider_changed(self, key: str, value: float):
        if self._loading:
            return
        adj = self.develop.adjustments(self._part)
        setattr(adj, key, float(value))
        self.changed.emit()

    def _temperature_changed(self, value: float):
        if self._loading:
            return
        adj = self.develop.adjustments(self._part)
        tint = -200.0 * math.log2(max(1e-6, adj.wb_g))
        tint = max(-100.0, min(100.0, tint))
        self._set_wb(adj, value, tint)

    def _tint_changed(self, value: float):
        if self._loading:
            return
        adj = self.develop.adjustments(self._part)
        temp = 150.0 * math.log2(max(1e-6, adj.wb_r / max(1e-6, adj.wb_b)))
        temp = max(-100.0, min(100.0, temp))
        self._set_wb(adj, temp, value)

    def _set_wb(self, adj: Adjustments, temp: float, tint: float):
        adj.wb_r = float(2.0 ** (temp / 150.0))
        adj.wb_b = float(2.0 ** (-temp / 150.0))
        adj.wb_g = float(2.0 ** (-tint / 200.0))
        self.changed.emit()

    def set_white_balance(self, r: float, g: float, b: float):
        adj = self.develop.adjustments(self._part)
        adj.wb_r, adj.wb_g, adj.wb_b = float(r), float(g), float(b)
        self._refresh_temp_tint(adj)
        self._loading = False
        self.changed.emit()

    def _part_changed(self, part: str):
        self._part = part
        self.develop.part = part
        self._refresh_controls()

    def _segment_changed(self, flag: bool):
        if self._loading:
            return
        self.develop.segmentation = bool(flag)
        self.changed.emit()

    def _feather_changed(self, value: float):
        if self._loading:
            return
        self.develop.edge = float(value)
        self.changed.emit()

    def _auto_stretch_changed(self, flag: bool):
        if self._loading:
            return
        self.develop.auto_stretch = bool(flag)
        self.stretch.setEnabled(not flag)
        self.changed.emit()

    def _stretch_changed(self, value: float):
        if self._loading:
            return
        self.develop.stretch = float(value)
        self.changed.emit()

    def _flag_changed(self, key: str, value: bool):
        if self._loading:
            return
        setattr(self.develop, key, bool(value))
        self.changed.emit()

    def _deconvolve_changed(self, value: float):
        if self._loading:
            return
        self.develop.deconvolve = int(round(float(value)))
        self.changed.emit()

    def _deconvolve_sigma_changed(self, value: float):
        if self._loading:
            return
        self.develop.deconvolve_sigma = float(value)
        self.changed.emit()

    def _rotation_changed(self, value: float):
        if self._loading:
            return
        self.develop.rotation = float(value)
        self.changed.emit()

    def _curve_changed(self, points):
        if self._loading:
            return
        self.develop.adjustments(self._part).curve_points = [list(p) for p in points]
        self.changed.emit()

    def apply_preset(self, name: str):
        old = self.develop
        new = preset_settings(name)
        new.crop = old.crop
        new.rotation = old.rotation
        new.segmentation = old.segmentation
        new.edge = old.edge
        new.part = self._part
        new.preset = name if name in PRESETS else "Neutral"
        self.set_develop(new)
        self.preset_applied.emit(name)
        self.changed.emit()
