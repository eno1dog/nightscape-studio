"""Nightscape Studio main window: stack, develop and export."""

from __future__ import annotations

import json
import os
import time

import numpy as np
from PySide6.QtCore import QSettings, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    APP_NAME,
    APP_VERSION,
    FILTER_IMAGES,
    IMAGE_EXTENSIONS,
    MODES,
    DevelopSettings,
    ExportSettings,
    StackSettings,
)
from ..deconv import richardson_lucy
from ..develop import (
    histogram,
    neutralize_sky,
    neutralize_sky_image,
    pick_neutral,
    preset_settings,
    remove_green,
    render_develop,
    render_preview,
    star_white_balance,
    repair_star_cores,
    subtract_background,
)
from ..export import encode_video, save_image, save_sequence, video_available
from ..imageops import preview_from_linear, resize, resize_to_max, to_float
from ..mask import SkyMask
from ..narrowband import (
    CHANNEL_NAMES,
    PALETTES,
    CombineError,
    combine_narrowband,
    preview_of,
)
from ..output import format_extension
from ..pipeline import StackJob, StackResult, estimate_stack
from ..rawio import decode_image
from ..recipe import RECIPE_FILTER, Recipe, RecipeError, default_recipe_path
from ..samples import ensure_samples
from ..segmentation import segmentation_overlay
from ..sequence import iter_sequence
from .canvas import ImageCanvas
from .combine_dialog import CombineDialog
from .develop_panel import DevelopPanel
from .export_dialog import ExportDialog
from .filelist import FileListPanel
from .frame_report import FrameReportDialog
from .gallery import FrameGallery
from .help import set_help_visible
from .hints import Hint, collect_hints
from .mask_editor import edit_mask
from .shortcuts import ShortcutsDialog
from .stack_panel import StackPanel
from .theme import ACCENT, MUTED, OK, WARN, brand_pixmap
from .widgets import (
    ElidedLabel,
    HelpButton,
    Pill,
    SegmentedControl,
    small_button,
)
from .worker import JobWorker, TaskWorker

HINT_ACTIONS = {
    "add_stars": "Add photos",
    "edit_mask": "Edit sky",
    "add_darks": "Add darks",
    "add_flats": "Add flats",
    "choose_output": "Export…",
}
HINT_COLORS = {"warn": WARN, "info": "#7fb4ff", "tip": OK}


def format_eta(seconds: float) -> str:
    """Short, glanceable 'time left' text for the action bar."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(value) or value < 0:
        return ""
    total = int(round(value))
    if total < 60:
        return f"~{total}s left"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"~{minutes}:{secs:02d} left"
    hours, minutes = divmod(minutes, 60)
    return f"~{hours}:{minutes:02d}:{secs:02d} left"


class HintBar(QFrame):
    """One subtle, dismissible insight strip above the action bar."""

    action_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("hintBox")
        self._hints: list[Hint] = []
        self._index = 0

        row = QHBoxLayout(self)
        row.setContentsMargins(11, 7, 8, 7)
        row.setSpacing(8)
        self.dot = QLabel("●")
        self.dot.setStyleSheet(
            f"color: {MUTED}; font-size: 9px;")
        self.dot.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.text = ElidedLabel("")
        self.text.setStyleSheet("font-size: 11px;")
        self.text.setWordWrap(False)
        self.action_button = QPushButton("Fix")
        self.action_button.setProperty("flat", True)
        self.action_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action_button.setToolTip("Apply the suggested fix")
        self.action_button.setAccessibleName("Apply the suggested fix")
        self.action_button.clicked.connect(self._trigger_action)
        self.more_button = QPushButton("")
        self.more_button.setProperty("flat", True)
        self.more_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more_button.setToolTip("Show the next hint")
        self.more_button.setAccessibleName("Next hint")
        self.more_button.clicked.connect(self._next)
        self.close_button = QPushButton("✕")
        self.close_button.setProperty("flat", True)
        self.close_button.setFixedSize(22, 22)
        self.close_button.setStyleSheet("padding: 0px; font-size: 11px;")
        self.close_button.setToolTip("Dismiss hints")
        self.close_button.setAccessibleName("Dismiss hints")
        self.close_button.clicked.connect(self.hide)
        row.addWidget(self.dot, 0)
        row.addWidget(self.text, 1)
        row.addWidget(self.action_button, 0)
        row.addWidget(self.more_button, 0)
        row.addWidget(self.close_button, 0)
        self.hide()

    def set_hints(self, hints: list[Hint]):
        self._hints = list(hints)
        self._index = 0
        if not self._hints:
            self.hide()
            return
        self._render()
        self.show()

    def _render(self):
        hint = self._hints[self._index]
        self.dot.setStyleSheet(
            f"color: {HINT_COLORS.get(hint.level, MUTED)}; font-size: 9px;")
        self.text.setText(hint.text)
        if hint.action:
            self.action_button.setText(HINT_ACTIONS.get(hint.action, "Fix"))
            self.action_button.show()
        else:
            self.action_button.hide()
        if len(self._hints) > 1:
            self.more_button.setText(
                f"{self._index + 1}/{len(self._hints)}  ›")
            self.more_button.show()
        else:
            self.more_button.hide()

    def _next(self):
        if not self._hints:
            return
        self._index = (self._index + 1) % len(self._hints)
        self._render()

    def _trigger_action(self):
        if not self._hints:
            return
        action = self._hints[self._index].action
        if action:
            self.action_requested.emit(action)


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(APP_NAME)
        self.setWindowModified(False)
        self.resize(1420, 900)
        self.setMinimumSize(1080, 700)
        self.setAcceptDrops(True)

        self.stack_settings = StackSettings()
        self.develop_settings = preset_settings("Milky Way")
        self.export_settings = ExportSettings()
        self.mask = SkyMask()

        self._worker: JobWorker | None = None
        self._task: TaskWorker | None = None
        self._task_kind = ""
        self._busy = False
        self._workspace = "stack"
        self._live_token = 0

        self._result: StackResult | None = None
        self._dev_linear: np.ndarray | None = None
        self._dev_alpha: np.ndarray | None = None
        self._dev_valid: np.ndarray | None = None
        self._dev_source_id: int | None = None
        self._before_display: np.ndarray | None = None
        self._before_key = None
        self._dev_base: np.ndarray | None = None
        self._dev_base_key = None
        self._dev_user_edited = False
        self._detail_on = False
        self._detail_centre: tuple[int, int] | None = None

        self._recipe_path: str | None = None
        self._recipe_dirty = False
        self._export_folder = ""

        self._streak_mask: np.ndarray | None = None
        self._base_preview: np.ndarray | None = None
        self._base_preview_key = None
        self._base_dims: tuple[int, int] | None = None

        self._history: list[DevelopSettings] = []
        self._history_index = -1
        self._history_time = 0.0
        self._history_lock = False

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(150)
        self._render_timer.timeout.connect(self._render_develop)

        self._base_timer = QTimer(self)
        self._base_timer.setSingleShot(True)
        self._base_timer.setInterval(120)
        self._base_timer.timeout.connect(self._load_base_preview)

        self._hint_timer = QTimer(self)
        self._hint_timer.setSingleShot(True)
        self._hint_timer.setInterval(180)
        self._hint_timer.timeout.connect(self._refresh_hints)

        self._bar_timer = QTimer(self)
        self._bar_timer.setSingleShot(True)
        self._bar_timer.setInterval(60)
        self._bar_timer.timeout.connect(self._update_tool_visibility)

        self._job_started = 0.0
        self._job_eta: float | None = None
        self._last_idle_status = ""
        self._preflight_text = ""

        self._build_ui()
        self._build_menus()
        self._connect()
        self._show_workspace("stack")
        self._refresh_hints()
        self._update_buttons()
        self._restore_window_state()
        self._update_title()
        self._tour = None
        if os.environ.get("NIGHTSCAPE_TOUR", "1") != "0":
            self._tour_timer = QTimer(self)
            self._tour_timer.setSingleShot(True)
            self._tour_timer.timeout.connect(self._maybe_first_run_tour)
            self._tour_timer.start(700)

    def _settings_store(self) -> QSettings:
        return QSettings("Nightscape Studio", "Nightscape Studio")

    def _restore_window_state(self):
        store = self._settings_store()
        geometry = store.value("window/geometry")
        if geometry is not None:
            try:
                self.restoreGeometry(geometry)
            except Exception:
                pass
        sizes = store.value("window/splitter")
        if sizes:
            try:
                self.splitter.setSizes([int(v) for v in sizes])
            except Exception:
                pass
        state = store.value("window/splitterState")
        if state is not None:
            try:
                self.splitter.restoreState(state)
            except Exception:
                pass

    def _save_window_state(self):
        store = self._settings_store()
        store.setValue("window/geometry", self.saveGeometry())
        store.setValue("window/splitter", self.splitter.sizes())
        store.setValue("window/splitterState", self.splitter.saveState())

    # ------------------------------------------------------------------- UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_topbar())

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(14, 12, 14, 8)
        body_layout.setSpacing(10)
        body_layout.addWidget(self.splitter, 1)
        root.addWidget(body, 1)

        self.left_column = self._build_left_column()
        self.splitter.addWidget(self.left_column)
        self.splitter.addWidget(self._build_center_column())
        self.splitter.addWidget(self._build_right_column())
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([292, 780, 350])

        root.addWidget(self._build_actionbar())
        root.addWidget(self._build_log_drawer())


    def _build_topbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(16, 9, 16, 9)
        row.setSpacing(9)

        brand = QWidget()
        brand_row = QHBoxLayout(brand)
        brand_row.setContentsMargins(0, 0, 0, 0)
        brand_row.setSpacing(9)
        mark = QLabel()
        mark.setObjectName("brandMark")
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setFixedSize(28, 28)
        mark.setPixmap(brand_pixmap())
        brand_row.addWidget(mark)
        word = QLabel(
            f"Nightscape <span style='color:{ACCENT}'>Studio</span>")
        word.setObjectName("wordmark")
        word.setTextFormat(Qt.TextFormat.RichText)
        word.setToolTip(f"{APP_NAME} {APP_VERSION}")
        brand_row.addWidget(word)
        row.addWidget(brand)

        row.addStretch(1)
        self.workspace_toggle = SegmentedControl(
            [("stack", "Stack"), ("develop", "Develop")], "")
        self.workspace_toggle.setObjectName("workspaceToggle")
        self.workspace_toggle._buttons["stack"].setToolTip(
            "Stack workspace: choose the scene, align and combine frames")
        self.workspace_toggle._buttons["develop"].setToolTip(
            "Develop workspace: stretch, colour and detail, non-destructively")
        row.addWidget(self.workspace_toggle)
        row.addStretch(1)

        self.add_button = small_button("＋  Add frames", "Add light frames")
        self.add_button.setProperty("flat", False)
        self.add_button.setProperty("secondary", True)
        self.add_button.clicked.connect(self._pick_frames)
        row.addWidget(self.add_button)

        self.sample_button = small_button(
            "Samples", "Open the built-in demo nightscape")
        self.sample_button.clicked.connect(self._open_sample)
        row.addWidget(self.sample_button)

        self.help_button = QPushButton("?")
        self.help_button.setProperty("flat", True)
        self.help_button.setCheckable(True)
        self.help_button.setChecked(True)
        self.help_button.setFixedSize(28, 28)
        self.help_button.setToolTip("Show or hide every ⓘ explanation button")
        self.help_button.setAccessibleName("Show help buttons")
        self.help_button.toggled.connect(self._set_help)
        row.addWidget(self.help_button)
        return bar

    def _build_left_column(self) -> QWidget:
        column = QWidget()
        column.setMinimumWidth(236)
        # The thumbnail grid is a fixed width; letting the rail grow past that
        # only adds dead space beside the frames.
        column.setMaximumWidth(320)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(9)

        self.gallery = FrameGallery()
        layout.addWidget(self.gallery, 1)

        # Calibration frames are optional, so they live in tabs: three stacked
        # lists would squeeze the gallery on a laptop screen.  Each tab keeps
        # the same panel (and its drag-and-drop list) as before.
        self.bias_panel = FileListPanel("Bias frames", show_title=False)
        self.bias_panel.setToolTip(
            "Shortest possible exposures with the lens cap on. Used to remove "
            "the sensor pedestal from darks and flats before they are built.")
        self.dark_panel = FileListPanel("Dark frames", show_title=False)
        self.dark_panel.setToolTip(
            "Lens-cap frames at the same exposure and temperature as the "
            "lights; subtracted to remove dark current and hot pixels.")
        self.flat_panel = FileListPanel("Flat frames", show_title=False)
        self.flat_panel.setToolTip(
            "Evenly lit frames that record vignetting and dust; divided into "
            "the lights so the corners and dust shadows are corrected.")
        self.calibration_tabs = QTabWidget()
        self.calibration_tabs.setObjectName("calibrationTabs")
        self.calibration_tabs.setDocumentMode(True)
        self._calibration_tab_targets = {
            self.bias_panel: 0, self.dark_panel: 1, self.flat_panel: 2}
        for panel, label in ((self.bias_panel, "Bias"),
                             (self.dark_panel, "Darks"),
                             (self.flat_panel, "Flats")):
            self.calibration_tabs.addTab(panel, label)
            panel.changed.connect(
                lambda p=panel: self._update_calibration_tab(p))
        self.calibration_tabs.setMaximumHeight(196)
        layout.addWidget(self.calibration_tabs)
        return column

    def _update_calibration_tab(self, panel):
        """Show the frame count in the calibration tab label."""
        index = self._calibration_tab_targets.get(panel)
        if index is None:
            return
        label = ("Bias", "Darks", "Flats")[index]
        count = panel.count()
        self.calibration_tabs.setTabText(
            index, f"{label} ({count})" if count else label)

    def _build_center_column(self) -> QWidget:
        column = QWidget()
        layout = QVBoxLayout(column)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(8)

        bar = QFrame()
        bar.setObjectName("canvasBar")
        self.canvas_bar = bar
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 4, 8, 4)
        row.setSpacing(2)

        def group_rule() -> QFrame:
            line = QFrame()
            line.setObjectName("vSeparator")
            line.setFixedWidth(1)
            return line

        self.fit_button = small_button("Fit", "Fit the whole frame on screen")
        self.fit_button.clicked.connect(self._zoom_fit)
        self.actual_button = small_button("1:1", "Show pixels at 100%")
        self.actual_button.clicked.connect(self._zoom_actual)
        self.zoom_out_button = small_button("−", "Zoom out")
        self.zoom_out_button.clicked.connect(self._zoom_out)
        self.zoom_in_button = small_button("＋", "Zoom in")
        self.zoom_in_button.clicked.connect(self._zoom_in)
        for widget in (self.fit_button, self.actual_button,
                       self.zoom_out_button, self.zoom_in_button):
            row.addWidget(widget)
        self.zoom_help = HelpButton("canvas.zoom")
        row.addWidget(self.zoom_help)
        self.zoom_rule = group_rule()
        row.addWidget(self.zoom_rule)

        self.compare = SegmentedControl(
            [("off", "After"), ("split", "Split"), ("toggle", "Before")],
            "canvas.compare")
        row.addWidget(self.compare)
        self.compare_rule = group_rule()
        row.addWidget(self.compare_rule)

        # When the toolbar is short the three-way control costs too much room,
        # so it collapses to one Before/After toggle.  Same behaviour, less
        # width; the full control comes back as soon as there is space.
        self.compare_compact = QPushButton("Before")
        self.compare_compact.setProperty("flat", True)
        self.compare_compact.setCheckable(True)
        self.compare_compact.setToolTip(
            "Toggle the original frame against the processed one")
        self.compare_compact.setAccessibleName("Compare before and after")
        self.compare_compact.toggled.connect(self._compact_compare)
        self.compare_compact.setVisible(False)
        row.addWidget(self.compare_compact)

        self.detail_button = QPushButton("1:1 Detail")
        self.detail_button.setProperty("flat", True)
        self.detail_button.setCheckable(True)
        self.detail_button.setToolTip(
            "Render the region under the pointer at full resolution")
        self.detail_button.setAccessibleName("Full-resolution detail preview")
        self.detail_button.toggled.connect(self._toggle_detail)
        self.detail_button.setVisible(False)
        row.addWidget(self.detail_button)

        self.overlay_button = QPushButton("Sky")
        self.overlay_button.setProperty("flat", True)
        self.overlay_button.setCheckable(True)
        self.overlay_button.setToolTip("Show the sky / foreground overlay")
        self.overlay_button.clicked.connect(self._toggle_overlay)
        row.addWidget(self.overlay_button)
        self.overlay_help = HelpButton("canvas.mask")
        row.addWidget(self.overlay_help)

        self.brush_button = QPushButton("Streaks")
        self.brush_button.setProperty("flat", True)
        self.brush_button.setCheckable(True)
        self.brush_button.setToolTip("Paint an aircraft or satellite streak to remove")
        self.brush_button.setShortcut(QKeySequence("B"))
        self.brush_button.clicked.connect(self._toggle_brush)
        row.addWidget(self.brush_button)
        self.brush_help = HelpButton("canvas.streaks")
        row.addWidget(self.brush_help)

        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(6, 140)
        self.brush_slider.setValue(28)
        self.brush_slider.setFixedWidth(62)
        self.brush_slider.setToolTip("Streak brush size")
        self.brush_slider.setAccessibleName("Streak brush size")
        self.brush_slider.valueChanged.connect(self._brush_size_changed)
        row.addWidget(self.brush_slider)

        self.crop_button = QPushButton("Crop")
        self.crop_button.setProperty("flat", True)
        self.crop_button.setCheckable(True)
        self.crop_button.setToolTip("Drag a crop rectangle on the canvas")
        self.crop_button.setShortcut(QKeySequence("C"))
        self.crop_button.clicked.connect(self._toggle_crop)
        row.addWidget(self.crop_button)
        self.crop_help = HelpButton("canvas.crop")
        row.addWidget(self.crop_help)

        self.pick_button = QPushButton("Pick")
        self.pick_button.setProperty("flat", True)
        self.pick_button.setCheckable(True)
        self.pick_button.setToolTip("Click a neutral sky patch for white balance")
        self.pick_button.setShortcut(QKeySequence("K"))
        self.pick_button.clicked.connect(self._start_pick)
        row.addWidget(self.pick_button)
        self.pick_help = HelpButton("canvas.pick")
        row.addWidget(self.pick_help)

        row.addStretch(1)
        self.cursor_label = QLabel("")
        self.cursor_label.setObjectName("hint")
        # A fixed width keeps the read-out from nudging the splitter (and
        # repainting the whole sidebar) every time the pointer gains a digit.
        self.cursor_label.setFixedWidth(88)
        self.cursor_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.cursor_label)

        # The toolbar lives inside the image shell now: one framed surface
        # instead of two stacked boxes, which makes the picture feel like the
        # workspace rather than a panel dropped between rails.
        shell = QFrame()
        shell.setObjectName("canvasShell")
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        shell_layout.addWidget(bar)
        host = QWidget()
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(8, 8, 8, 8)
        self.canvas = ImageCanvas()
        host_layout.addWidget(self.canvas)
        shell_layout.addWidget(host, 1)
        layout.addWidget(shell, 1)

        self.hint_bar = HintBar()
        layout.addWidget(self.hint_bar)
        return column

    def _build_right_column(self) -> QWidget:
        wrapper = QWidget()
        wrapper.setMinimumWidth(272)
        wrapper.setMaximumWidth(446)
        outer = QVBoxLayout(wrapper)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        rail = QFrame()
        rail.setObjectName("rail")
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        head = QWidget()
        head_layout = QVBoxLayout(head)
        head_layout.setContentsMargins(15, 13, 13, 10)
        head_layout.setSpacing(3)
        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        self.inspector_title = QLabel("Stack")
        self.inspector_title.setObjectName("inspectorTitle")
        title_row.addWidget(self.inspector_title)
        title_row.addStretch(1)
        title_row.addWidget(Pill(f"v{APP_VERSION}"))
        head_layout.addLayout(title_row)
        self.inspector_subtitle = QLabel("Alignment, calibration & star trails")
        self.inspector_subtitle.setObjectName("subtitle")
        head_layout.addWidget(self.inspector_subtitle)
        layout.addWidget(head)

        divider = QFrame()
        divider.setObjectName("separator")
        layout.addWidget(divider)

        self.stack_panel = StackPanel(self.stack_settings)
        self.develop_panel = DevelopPanel(self.develop_settings)
        self.develop_panel.setEnabled(False)
        self.inspector = QStackedWidget()
        self.inspector.addWidget(self.stack_panel)
        self.inspector.addWidget(self.develop_panel)
        layout.addWidget(self.inspector, 1)

        self.history_bar = QWidget()
        self.history_bar.setObjectName("historyBar")
        self.history_bar.setAttribute(
            Qt.WidgetAttribute.WA_StyledBackground, True)
        hist = QHBoxLayout(self.history_bar)
        hist.setContentsMargins(12, 6, 12, 8)
        hist.setSpacing(3)
        self.undo_button = small_button("↶ Undo", "Undo the last develop change")
        self.undo_button.clicked.connect(self._undo_develop)
        self.redo_button = small_button("↷ Redo", "Redo the next develop change")
        self.redo_button.clicked.connect(self._redo_develop)
        self.history_picker = QComboBox()
        self.history_picker.setObjectName("historyPicker")
        self.history_picker.setMaximumWidth(178)
        self.history_picker.setToolTip(
            "Jump back to any earlier develop step")
        self.history_picker.setAccessibleName("Develop history")
        self.history_picker.activated.connect(self._jump_history)
        hist.addWidget(self.undo_button)
        hist.addWidget(self.redo_button)
        hist.addWidget(self.history_picker, 1)
        hist.addStretch(0)
        layout.addWidget(self.history_bar)

        self.history_bar.hide()
        outer.addWidget(rail, 1)
        return wrapper

    def _build_actionbar(self) -> QFrame:
        """One calm commit dock: status on the left, actions on the right."""
        bar = QFrame()
        bar.setObjectName("actionBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(16, 8, 14, 8)
        row.setSpacing(8)

        self.status_label = ElidedLabel("")
        self.status_label.setObjectName("statusLine")
        self.status_label.setAccessibleName("Status")
        self.status_label.setMinimumWidth(0)
        self.status_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        row.addWidget(self.status_label, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(150)
        self.progress.setVisible(False)
        self.progress.setAccessibleName("Job progress")
        row.addWidget(self.progress)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setProperty("flat", True)
        self.cancel_button.setToolTip("Stop the job after the current step")
        self.cancel_button.setAccessibleName("Cancel job")
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self._cancel)
        row.addWidget(self.cancel_button)

        self.details_button = QPushButton("Details")
        self.details_button.setProperty("flat", True)
        self.details_button.setCheckable(True)
        self.details_button.setToolTip("Show the processing log")
        self.details_button.setAccessibleName("Processing log")
        self.details_button.toggled.connect(self._toggle_details)
        self.report_button = small_button(
            "Frame report",
            "Per-frame stars, sky noise, integration weight and status")
        self.report_button.setEnabled(False)
        self.report_button.clicked.connect(self._show_frame_report)
        row.addWidget(self.report_button)
        row.addWidget(self.details_button)

        rule = QFrame()
        rule.setObjectName("vSeparator")
        rule.setFixedWidth(1)
        row.addWidget(rule)

        self.stack_actions = QWidget()
        stack_row = QHBoxLayout(self.stack_actions)
        stack_row.setContentsMargins(0, 0, 0, 0)
        stack_row.setSpacing(6)
        self.preview_button = QPushButton("Preview")
        self.preview_button.setProperty("flat", True)
        self.preview_button.setToolTip(
            "Fast stack of a few frames (no files written)")
        self.preview_button.setAccessibleName("Preview stack")
        self.stack_button = QPushButton("Stack")
        self.stack_button.setProperty("accent", True)
        self.stack_button.setToolTip(
            "Run the full-resolution stack, then develop and export")
        self.stack_button.setAccessibleName("Stack at full resolution")
        self.preview_button.clicked.connect(lambda: self._start(preview=True))
        self.stack_button.clicked.connect(lambda: self._start(preview=False))
        stack_row.addWidget(self.preview_button)
        stack_row.addWidget(self.stack_button)
        row.addWidget(self.stack_actions)

        self.develop_actions = QWidget()
        dev_row = QHBoxLayout(self.develop_actions)
        dev_row.setContentsMargins(0, 0, 0, 0)
        dev_row.setSpacing(6)
        self.back_button = small_button(
            "Stack workspace", "Go back to the stack workspace")
        self.back_button.clicked.connect(lambda: self._show_workspace("stack"))
        self.develop_export_button = QPushButton("Export…")
        self.develop_export_button.setProperty("accent", True)
        self.develop_export_button.setToolTip(
            "Export the developed image, a sequence or a movie")
        self.develop_export_button.setAccessibleName("Export developed image")
        self.develop_export_button.clicked.connect(self._export)
        dev_row.addWidget(self.back_button)
        dev_row.addWidget(self.develop_export_button)
        row.addWidget(self.develop_actions)
        return bar

    def _build_log_drawer(self) -> QFrame:
        self.log_drawer = QFrame()
        self.log_drawer.setObjectName("logDrawer")
        layout = QVBoxLayout(self.log_drawer)
        layout.setContentsMargins(16, 5, 16, 10)
        layout.setSpacing(4)
        head = QHBoxLayout()
        title = QLabel("DETAILS")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        copy = small_button("Copy", "Copy the log to the clipboard")
        copy.clicked.connect(
            lambda: QApplication.clipboard().setText(self.log_view.toPlainText()))
        head.addWidget(copy)
        clear = small_button("Clear", "Clear the log")
        clear.clicked.connect(lambda: self.log_view.clear())
        head.addWidget(clear)
        layout.addLayout(head)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("Processing messages appear here…")
        self.log_view.setMaximumHeight(128)
        layout.addWidget(self.log_view)
        self.log_drawer.hide()
        return self.log_drawer

    def _build_menus(self):
        bar = self.menuBar()
        bar.setNativeMenuBar(True)

        file_menu = bar.addMenu("&File")
        add = QAction("Add Light Frames…", self)
        add.setShortcut(QKeySequence.StandardKey.Open)
        add.triggered.connect(self._pick_frames)
        file_menu.addAction(add)
        darks = QAction("Add Dark Frames…", self)
        darks.triggered.connect(self._pick_darks)
        file_menu.addAction(darks)
        flats = QAction("Add Flat Frames…", self)
        flats.triggered.connect(self._pick_flats)
        file_menu.addAction(flats)
        bias = QAction("Add Bias Frames…", self)
        bias.triggered.connect(self._pick_bias)
        file_menu.addAction(bias)
        folder = QAction("Add Light Folder…", self)
        folder.setShortcut(QKeySequence("Ctrl+Shift+A"))
        folder.triggered.connect(self._pick_folder)
        file_menu.addAction(folder)
        self._frame_actions = [add, darks, flats, bias, folder]
        file_menu.addSeparator()

        self.reopen_action = QAction("Reopen Last Session", self)
        self.reopen_action.setShortcut(QKeySequence("Ctrl+Shift+R"))
        self.reopen_action.triggered.connect(self._reopen_last_session)
        self.reopen_action.setEnabled(bool(self._stored_paths("session/lights")))
        file_menu.addAction(self.reopen_action)
        file_menu.addSeparator()

        open_recipe = QAction("Open Recipe…", self)
        open_recipe.setShortcut(QKeySequence("Ctrl+Shift+O"))
        open_recipe.triggered.connect(self._open_recipe)
        file_menu.addAction(open_recipe)
        save_recipe = QAction("Save Recipe…", self)
        save_recipe.setShortcut(QKeySequence.StandardKey.Save)
        save_recipe.triggered.connect(self._save_recipe)
        file_menu.addAction(save_recipe)
        file_menu.addSeparator()

        combine = QAction("Combine Narrowband Masters…", self)
        combine.setShortcut(QKeySequence("Ctrl+Shift+N"))
        combine.triggered.connect(self._combine_narrowband)
        file_menu.addAction(combine)
        file_menu.addSeparator()

        export = QAction("Export…", self)
        export.setShortcut(QKeySequence("Ctrl+E"))
        export.triggered.connect(self._export)
        file_menu.addAction(export)
        self.export_action = export
        file_menu.addSeparator()

        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        edit_menu = bar.addMenu("&Edit")
        clear_all = QAction("Clear All", self)
        clear_all.triggered.connect(self._clear_all)
        edit_menu.addAction(clear_all)
        undo = QAction("Undo Develop", self)
        undo.setShortcut(QKeySequence.StandardKey.Undo)
        undo.triggered.connect(self._undo_develop)
        edit_menu.addAction(undo)
        self.undo_action = undo
        redo = QAction("Redo Develop", self)
        redo.setShortcut(QKeySequence.StandardKey.Redo)
        redo.triggered.connect(self._redo_develop)
        edit_menu.addAction(redo)
        self.redo_action = redo
        edit_menu.addSeparator()
        copy_dev = QAction("Copy Develop Settings", self)
        copy_dev.setShortcut(QKeySequence("Ctrl+Shift+C"))
        copy_dev.triggered.connect(self._copy_develop_settings)
        edit_menu.addAction(copy_dev)
        paste_dev = QAction("Paste Develop Settings", self)
        paste_dev.setShortcut(QKeySequence("Ctrl+Shift+V"))
        paste_dev.triggered.connect(self._paste_develop_settings)
        edit_menu.addAction(paste_dev)

        view_menu = bar.addMenu("&View")
        fit = QAction("Zoom to Fit", self)
        fit.setShortcut(QKeySequence("Ctrl+0"))
        fit.triggered.connect(self._zoom_fit)
        view_menu.addAction(fit)
        actual = QAction("Actual Size", self)
        actual.setShortcut(QKeySequence("Ctrl+1"))
        actual.triggered.connect(self._zoom_actual)
        view_menu.addAction(actual)
        self.report_action = QAction("Frame Report…", self)
        self.report_action.triggered.connect(self._show_frame_report)
        self.report_action.setEnabled(False)
        view_menu.addAction(self.report_action)
        self.clipping_action = QAction("Clipping Warning", self)
        self.clipping_action.setCheckable(True)
        self.clipping_action.setShortcut(QKeySequence("J"))
        self.clipping_action.setToolTip(
            "Paint blown highlights red and crushed shadows blue")
        self.clipping_action.toggled.connect(self._set_clipping)
        view_menu.addAction(self.clipping_action)
        stack_ws = QAction("Stack Workspace", self)
        stack_ws.setShortcut(QKeySequence("Ctrl+2"))
        stack_ws.triggered.connect(lambda: self._show_workspace("stack"))
        view_menu.addAction(stack_ws)
        dev_ws = QAction("Develop Workspace", self)
        dev_ws.setShortcut(QKeySequence("Ctrl+3"))
        dev_ws.triggered.connect(lambda: self._show_workspace("develop"))
        view_menu.addAction(dev_ws)
        view_menu.addSeparator()
        details = QAction("Show Details", self)
        details.setCheckable(True)
        details.toggled.connect(self.details_button.setChecked)
        view_menu.addAction(details)
        self.details_action = details
        self.details_button.toggled.connect(details.setChecked)
        help_action = QAction("Show Help Buttons", self)
        help_action.setCheckable(True)
        help_action.setChecked(True)
        help_action.toggled.connect(self._set_help)
        view_menu.addAction(help_action)
        self.help_action = help_action

        help_menu = bar.addMenu("&Help")
        tour = QAction("Guided Tour…", self)
        tour.setShortcut(QKeySequence("Ctrl+Shift+T"))
        tour.triggered.connect(self._show_tour)
        help_menu.addAction(tour)
        keys = QAction("Keyboard Shortcuts", self)
        keys.setShortcut(QKeySequence("Ctrl+/"))
        keys.triggered.connect(self._show_shortcuts)
        help_menu.addAction(keys)
        help_menu.addSeparator()
        quick = QAction("Quick Start", self)
        quick.triggered.connect(self._quick_start)
        help_menu.addAction(quick)
        sample = QAction("Open Sample Project", self)
        sample.triggered.connect(self._open_sample)
        help_menu.addAction(sample)
        about = QAction(f"About {APP_NAME}", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)
        self.help_button.toggled.connect(help_action.setChecked)

    # -------------------------------------------------------------- signals
    def _connect(self):
        self.workspace_toggle.changed.connect(self._show_workspace)
        self.gallery.changed.connect(self._on_gallery_changed)
        self.gallery.selection_changed.connect(self._on_gallery_selection)
        self.gallery.base_changed.connect(self._on_base_changed)
        for panel in (self.bias_panel, self.dark_panel, self.flat_panel):
            panel.changed.connect(self._schedule_hints)
            panel.changed.connect(lambda *_: self._mark_dirty())
            panel.changed.connect(self._update_buttons)

        self.stack_panel.changed.connect(self._on_stack_changed)
        self.stack_panel.output_changed.connect(self._on_output_changed)
        self.stack_panel.edit_mask_requested.connect(self._edit_sky_mask)
        self.stack_panel.clear_streaks_requested.connect(self._clear_streaks)
        self.stack_panel.reset_requested.connect(self._reset_stack_settings)

        self.develop_panel.changed.connect(self._on_develop_changed)
        self.develop_panel.preset_applied.connect(self._on_preset_applied)
        self.develop_panel.neutralize_requested.connect(self._neutralize_sky)
        self.develop_panel.pick_requested.connect(self._start_pick)
        self.develop_panel.edit_mask_requested.connect(self._edit_sky_mask)
        self.develop_panel.crop_requested.connect(self._start_crop)
        self.develop_panel.crop_reset_requested.connect(self._reset_crop)
        self.develop_panel.reset_requested.connect(self._reset_develop)

        self.canvas.compare_changed.connect(self._on_compare_changed)
        self.canvas.compare_toggle_requested.connect(self._toggle_quick_compare)
        self.canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self._canvas_menu)
        self.canvas.streak_painted.connect(self._on_streak_painted)
        self.canvas.crop_changed.connect(self._on_crop_changed)
        self.canvas.point_picked.connect(self._on_point_picked)
        self.canvas.mode_cancelled.connect(self._on_mode_cancelled)
        self.canvas.cursor_info.connect(self._on_cursor_info)
        self.canvas.message.connect(self.log)
        self.compare.changed.connect(self._canvas_compare)
        self.hint_bar.action_requested.connect(self._hint_action)
        self._zoom_buttons = (self.fit_button, self.actual_button,
                              self.zoom_in_button, self.zoom_out_button)

    # -------------------------------------------------------------- workspace
    def _show_workspace(self, key: str):
        self._workspace = key if key in ("stack", "develop") else "stack"
        self.workspace_toggle.set_key(self._workspace)
        develop = self._workspace == "develop"
        if not develop and self._detail_on:
            self._detail_on = False
            self._detail_centre = None
            self.detail_button.blockSignals(True)
            self.detail_button.setChecked(False)
            self.detail_button.blockSignals(False)
        # Frame lists only matter while stacking; in Develop the canvas gets
        # the space back so the image is as large as possible.
        self.left_column.setVisible(not develop)
        self.inspector.setCurrentWidget(
            self.develop_panel if develop else self.stack_panel)
        self.inspector_title.setText("Develop" if develop else "Stack")
        self.inspector_subtitle.setText(
            "Non-destructive light & colour" if develop
            else "Scene, alignment & calibration")
        self._refresh_inspector_chrome()
        self.stack_actions.setVisible(not develop)
        self.develop_actions.setVisible(develop)
        self.history_bar.setVisible(develop)
        # Toolbar visibility is owned by _update_tool_visibility(), which knows
        # the workspace, the scene and whether a frame exists.
        self._update_tool_visibility()
        self._sync_compare_controls()

        if develop:
            self.canvas.set_crop_mode(False)
            self.canvas.set_pick_mode(False)
            self.canvas.set_paint_mode("none")
            self.brush_button.setChecked(False)
            self.crop_button.setChecked(False)
            self.pick_button.setChecked(False)
            if not self._ensure_develop_source():
                self.canvas.clear(
                    "Stack your frames to start developing",
                    "The Develop workspace appears as soon as a stack finishes.")
                self.develop_panel.setEnabled(False)
                self.develop_export_button.setEnabled(False)
            else:
                self.develop_panel.setEnabled(not self._busy)
                self.develop_export_button.setEnabled(not self._busy)
                if not self._history:
                    self._seed_history()
                self._render_develop()
        else:
            self.canvas.set_crop_mode(False)
            self.canvas.set_pick_mode(False)
            self.crop_button.setChecked(False)
            self.pick_button.setChecked(False)
            if self._result is not None and self._result.preview is not None:
                self.canvas.set_images(self._result.preview, None,
                                       detail=self._result_detail())
            else:
                self._load_base_preview()
            if self.brush_button.isChecked():
                self.canvas.set_paint_mode("streak", self.brush_slider.value())
        self._refresh_hints()
        self._update_buttons()
        if not self._busy:
            self.status_label.setText(self._idle_status_text())

    def _update_tool_visibility(self):
        develop = self._workspace == "develop"
        trails = self.stack_panel.settings.mode == "trails"
        has_image = self._result is not None and self._result.image is not None
        width = self.canvas_bar.width()
        help_action = getattr(self, "help_action", None)
        show_help = width >= 700 and (
            help_action is None or help_action.isChecked())
        narrow = width < 690

        # Crop, pick and before/after only mean something once a frame exists.
        # 400 px is the measured width of the whole control row (including the
        # Streaks button and slider) at the window minimum; below that the
        # compact toggle would clip, so Space and the context menu take over.
        show_compare = has_image and width >= 400
        self.compare.setVisible(show_compare and not narrow)
        self.compare_rule.setVisible(has_image and not narrow)
        self.compare_compact.setVisible(show_compare and narrow)
        if show_compare and narrow:
            self.compare_compact.blockSignals(True)
            self.compare_compact.setChecked(
                self.canvas.compare_mode() != "off")
            self.compare_compact.blockSignals(False)
        self.zoom_rule.setVisible(show_compare and not narrow)
        self.overlay_button.setVisible(has_image)
        self.overlay_help.setVisible(has_image and show_help)
        self.cursor_label.setVisible(width >= 620)
        crop = develop and has_image
        self.crop_button.setVisible(crop)
        self.crop_help.setVisible(crop and show_help)
        self.pick_button.setVisible(crop)
        self.pick_help.setVisible(crop and show_help)
        self.detail_button.setVisible(crop)
        self.zoom_help.setVisible(show_help)

        brush = trails and not develop
        self.brush_button.setVisible(brush)
        self.brush_help.setVisible(brush and show_help)
        self.brush_slider.setVisible(brush)
        # The streak tool only makes sense while stacking trails.
        self.brush_button.setEnabled(brush and not self._busy)

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if hasattr(self, "canvas_bar"):
            self._bar_timer.start()

    # ------------------------------------------------------------------ state
    def _result_detail(self) -> str:
        if self._result is None:
            return ""
        stats = self._result.stats or {}
        bits = []
        if stats.get("frames_used"):
            bits.append(f"{stats['frames_used']} frames")
        if stats.get("wcs_frames"):
            bits.append(f"{stats['wcs_frames']} plate-solved")
        stack = stats.get("stack") or {}
        blend = stack.get("blend")
        if blend:
            bits.append(str(blend))
        if stack.get("palette"):
            bits.append(str(stack["palette"]))
        if stack.get("weighted"):
            bits.append(
                f"weighted {stack['weight_min']:.2f}-{stack['weight_max']:.2f}×"
            )
        if stats.get("output_paths"):
            bits.append(os.path.basename(stats["output_paths"][0]))
        return " · ".join(bits)

    def _on_gallery_changed(self):
        self._invalidate_result()
        self._mark_dirty()
        self._schedule_hints()
        self._update_buttons()
        self._base_timer.start()
        if self._result is None and not self._busy:
            self.status_label.setText(self._idle_status_text())

    def _on_gallery_selection(self, _row: int):
        pass

    def _on_base_changed(self, _index: int):
        self._invalidate_result()
        self._mark_dirty()
        self._base_timer.start()
        if not self._busy:
            self.status_label.setText(self._idle_status_text())

    def _invalidate_result(self):
        self._result = None
        self.gallery.clear_badges()
        self._dev_linear = None
        self._dev_scale = 1.0
        self._dev_alpha = None
        self._dev_valid = None
        self._dev_source_id = None
        self._before_display = None
        self._before_key = None
        self._dev_base = None
        self._dev_base_key = None
        self._detail_centre = None
        self._history = []
        self._history_index = -1
        self._history_time = 0.0
        self._base_preview = None
        self._base_preview_key = None
        self._base_dims = None
        self._update_overlay()
        self._update_history_ui()
        self.develop_panel.setEnabled(False)
        self.develop_export_button.setEnabled(False)
        action = getattr(self, "clipping_action", None)
        if action is not None and action.isChecked():
            action.setChecked(False)
        if self._detail_on:
            self._detail_on = False
            self.detail_button.blockSignals(True)
            self.detail_button.setChecked(False)
            self.detail_button.blockSignals(False)
        self._update_buttons()
        self._update_tool_visibility()

    def _reset_stack_settings(self):
        self.stack_settings = StackSettings()
        self.stack_panel.set_settings(self.stack_settings)
        self.stack_panel.set_mask_label(self.mask)
        self._on_stack_changed()
        self._status("Stack settings reset to defaults")

    def _on_stack_changed(self):
        self.stack_settings = self.stack_panel.collect()
        self._mark_dirty()
        self._schedule_hints()
        self._update_buttons()
        trails = self.stack_settings.mode == "trails"
        self.brush_button.setVisible(trails and self._workspace == "stack")
        self.brush_help.setVisible(self.brush_button.isVisible())
        self.brush_slider.setVisible(self.brush_button.isVisible())
        self.brush_button.setEnabled(trails and not self._busy)
        if not trails and self.brush_button.isChecked():
            self.brush_button.setChecked(False)
            self.canvas.set_paint_mode("none")
        self.stack_settings.show_mask = self.stack_panel.show_mask.isChecked()
        if self.overlay_button.isChecked() != self.stack_settings.show_mask:
            self.overlay_button.blockSignals(True)
            self.overlay_button.setChecked(self.stack_settings.show_mask)
            self.overlay_button.blockSignals(False)
        self._update_overlay()

    def _on_output_changed(self):
        """Make the Stack panel's Format/Colour the Export dialog defaults."""
        fmt = self.stack_panel.format.key() or "tiff"
        space = self.stack_panel.color.key() or "srgb"
        if space == "linear" and fmt not in ("tiff", "fits"):
            # Linear output is only legal as 16-bit TIFF or float FITS.
            # Prefer keeping the format the user just picked and fall back to
            # sRGB.
            space = "srgb"
            self.stack_panel.color.set_key("srgb")
        self.export_settings.format = fmt
        self.export_settings.color_space = space
        self._mark_dirty()

    def _update_buttons(self):
        n = self.gallery.count()
        busy = self._busy
        has_result = self._result is not None
        self.preview_button.setEnabled(n > 0 and not busy)
        self.stack_button.setEnabled(n > 0 and not busy)
        self.add_button.setEnabled(not busy)
        self.sample_button.setEnabled(not busy)
        self.develop_export_button.setEnabled(has_result and not busy)
        self.detail_button.setEnabled(has_result and not busy)
        self.report_button.setEnabled(
            has_result and not busy and bool(self._result.stats.get("frames")))
        report_action = getattr(self, "report_action", None)
        if report_action is not None:
            report_action.setEnabled(self.report_button.isEnabled())
        clipping_action = getattr(self, "clipping_action", None)
        if clipping_action is not None:
            clipping_action.setEnabled(has_result)
        self.workspace_toggle.setEnabled(not busy)
        # The file list is locked into the running job, so changing it from
        # the menu mid-stack would only confuse the session afterwards.
        for action in getattr(self, "_frame_actions", []):
            action.setEnabled(not busy)
        export_action = getattr(self, "export_action", None)
        if export_action is not None:
            export_action.setEnabled(n > 0 and not busy)
        self.brush_button.setEnabled(
            not busy and self._workspace == "stack"
            and self.stack_settings.mode == "trails")
        self._update_tool_visibility()

    # ------------------------------------------------------------------ hints
    def _schedule_hints(self):
        self._hint_timer.start()

    def _idle_status_text(self) -> str:
        """A useful one-liner for the dock whenever no job is running."""
        if self._workspace == "develop":
            if self._result is None or self._result.image is None:
                text = "Stack your frames to start developing"
            else:
                steps = max(1, len(self._history))
                text = (f"Editing · {steps} history step"
                        f"{'' if steps == 1 else 's'}")
            self._last_idle_status = text
            return text
        frames = self.gallery.count()
        if frames <= 0:
            text = "Add light frames to begin"
        else:
            scene = MODES.get(self.stack_settings.mode, "Stack")
            cost = self._preflight_text
            if cost:
                text = f"{scene} · {cost}"
            else:
                text = (f"{scene} · {frames} frame"
                        f"{'' if frames == 1 else 's'}")
        self._last_idle_status = text
        return text

    def _refresh_inspector_chrome(self):
        """Keep the rail header in step with the scene and the session."""
        if self._workspace == "develop":
            steps = max(1, len(self._history))
            preset = (self.develop_settings.preset or "Custom").strip()
            self.inspector_subtitle.setText(
                f"{preset} · {steps} history step"
                f"{'' if steps == 1 else 's'}")
            return
        scene = MODES.get(self.stack_settings.mode, "Stack")
        bits = [scene]
        frames = self.gallery.count()
        if frames:
            bits.append(f"{frames} frame{'' if frames == 1 else 's'}")
        if self._base_dims:
            width, height = self._base_dims
            bits.append(f"{width}×{height}")
        self.inspector_subtitle.setText(" · ".join(bits))

    def _refresh_hints(self):
        stats = (self._result.stats or {}) if self._result is not None else {}
        sky_fraction = 1.0
        if self._result is not None and self._result.sky_alpha is not None:
            # Cheap subsample: the hint strip refreshes on every edit.
            sky_fraction = float(np.mean(self._result.sky_alpha[::8, ::8]))
        total = int(stats.get("frames_total", 0) or 0)
        used = int(stats.get("frames_used", 0) or 0)
        # Screening rejects frames before stacking, but alignment can drop one
        # more (too few matched stars); both leave the stack short, so report
        # whichever count is larger.
        skipped = int(stats.get("skipped", 0) or 0)
        if total > 0 and 0 < used < total:
            skipped = max(skipped, total - used)
        hints = collect_hints(
            self.stack_settings,
            self.gallery.count(),
            self.dark_panel.count(),
            self.flat_panel.count(),
            self.mask,
            "",
            self._workspace,
            has_result=(
                self._result is not None and self._result.image is not None),
            skipped=skipped,
            total=total,
            sky_fraction=sky_fraction,
        )
        self.hint_bar.set_hints(hints)
        self.stack_panel.set_mask_label(self.mask)
        self._refresh_preflight()
        self._refresh_inspector_chrome()
        self._maybe_refresh_idle_status()

    def _maybe_refresh_idle_status(self):
        """Fill the dock with live readiness text, never over a real message."""
        if self._busy:
            return
        text = self.status_label.text()
        idle = (not text or text == getattr(self, "_last_idle_status", "")
                or text.startswith("Add light")
                or text.startswith("Editing") or text.startswith("Stack your")
                or text[:1].isdigit())
        if idle:
            replacement = self._idle_status_text()
            if replacement != text:
                self.status_label.setText(replacement)

    def _refresh_preflight(self):
        """Show the approximate price of the next stack before it starts."""
        if self._workspace != "stack" or self._base_dims is None:
            self._preflight_text = ""
            self.stack_panel.cost_label.setText("")
            return
        frames = self.gallery.count()
        if frames <= 0:
            self._preflight_text = ""
            self.stack_panel.cost_label.setText("")
            return
        width, height = self._base_dims
        gb, seconds = estimate_stack(frames, width, height,
                                     self.stack_panel.collect())
        eta = format_eta(seconds)
        # The rail keeps the short form (the inspector header already carries
        # the frame count and dimensions); the dock can afford the full line.
        self._preflight_text = (
            f"{frames} frames · {width}×{height} · ≈ {gb:.1f} GB · {eta}")
        self.stack_panel.cost_label.setText(
            f"{gb:.1f} GB · {eta.replace(' left', '')}")
        self.stack_panel.cost_label.setToolTip(
            "Estimated peak memory and run time for the full-resolution stack. "
            "Actual figures depend on the machine and the frames.")

    def _hint_action(self, action: str):
        if action == "add_stars":
            self._pick_frames()
        elif action == "add_darks":
            self._pick_darks()
        elif action == "add_flats":
            self._pick_flats()
        elif action == "edit_mask":
            self._edit_sky_mask()
        elif action == "choose_output":
            self._export()

    # ------------------------------------------------------------------ picks
    def _pick_frames(self):
        if self._busy:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add light frames", "", FILTER_IMAGES)
        if not paths:
            return
        added = self.gallery.add_paths(paths)
        if not added:
            QMessageBox.information(
                self, APP_NAME,
                "No new supported images were added (duplicates are skipped).")

    def _pick_darks(self):
        if self._busy:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add dark frames", "", FILTER_IMAGES)
        if paths:
            self.dark_panel.add_paths(paths)

    def _pick_flats(self):
        if self._busy:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add flat frames", "", FILTER_IMAGES)
        if paths:
            self.flat_panel.add_paths(paths)

    def _pick_bias(self):
        if self._busy:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add bias frames", "", FILTER_IMAGES)
        if paths:
            self.bias_panel.add_paths(paths)

    def _pick_folder(self):
        if self._busy:
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Add every light frame in a folder")
        if not folder:
            return
        added = self.gallery.add_paths([folder])
        if not added:
            QMessageBox.information(
                self, APP_NAME,
                "No new supported images were found in that folder "
                "(duplicates are skipped).")

    # ------------------------------------------------------------- session
    def _stored_paths(self, key: str) -> list[str]:
        value = self._settings_store().value(key, [])
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return []
        return [str(p) for p in value if os.path.isfile(str(p))]

    @staticmethod
    def _same_file(a: str, b: str) -> bool:
        try:
            return (os.path.normcase(os.path.realpath(a))
                    == os.path.normcase(os.path.realpath(b)))
        except (OSError, ValueError):
            return a == b

    def _apply_base_path(self, base_path: str, base_index: int,
                         origin: str) -> None:
        """Restore the reference frame by file name, not by position.

        ``gallery.paths()`` has already dropped missing files, so a stored
        index can point at a different frame.  The saved path is authoritative;
        the index is only a fallback for sessions that predate it.
        """
        paths = self.gallery.paths()
        target = -1
        if base_path:
            for index, path in enumerate(paths):
                if self._same_file(path, base_path):
                    target = index
                    break
        if target >= 0:
            self.gallery.set_base_index(target)
            if (0 <= base_index < len(paths)
                    and not self._same_file(paths[base_index], base_path)):
                self.log(
                    f"{origin}: reference frame resolved by name to "
                    f"{os.path.basename(base_path)}; the saved position would "
                    f"have chosen {os.path.basename(paths[base_index])}.")
            return
        if 0 <= base_index < len(paths):
            self.gallery.set_base_index(base_index)
            if base_path:
                self.log(
                    f"{origin}: saved reference frame "
                    f"{os.path.basename(base_path)} is no longer in the frame "
                    f"list; using frame {base_index + 1} instead.")

    def _save_session(self):
        """Remember the file list so a long project survives a restart."""
        store = self._settings_store()
        lights = self.gallery.paths()
        if lights:
            store.setValue("session/lights", lights)
            store.setValue("session/base", int(self.gallery.base_index()))
            # Positions shift when a file disappears, so remember the actual
            # reference frame too and resolve it by path on reopen.
            base_path = self.gallery.base_path()
            if base_path:
                store.setValue("session/base_path", base_path)
            else:
                store.remove("session/base_path")
        else:
            store.remove("session/lights")
            store.remove("session/base")
            store.remove("session/base_path")
        # The mask editor promises the sky region is saved with the session.
        if lights and not self.mask.is_all():
            store.setValue(
                "session/mask",
                json.dumps(self.mask.to_dict(), separators=(",", ":")))
        else:
            store.remove("session/mask")
        store.setValue("session/darks", self.dark_panel.paths())
        store.setValue("session/flats", self.flat_panel.paths())
        store.setValue("session/bias", self.bias_panel.paths())

    def _reopen_last_session(self):
        if self._busy:
            return
        store = self._settings_store()
        stored = store.value("session/lights", [])
        if isinstance(stored, str):
            stored = [stored]
        stored = ([str(p) for p in stored]
                  if isinstance(stored, (list, tuple)) else [])
        lights = self._stored_paths("session/lights")
        if not lights:
            self._status("No previous session to reopen")
            return
        self.gallery.add_paths(lights)
        self.dark_panel.add_paths(self._stored_paths("session/darks"))
        self.flat_panel.add_paths(self._stored_paths("session/flats"))
        self.bias_panel.add_paths(self._stored_paths("session/bias"))
        base = store.value("session/base", -1)
        try:
            base = int(base)
        except (TypeError, ValueError):
            base = -1
        # Older sessions only stored the position; the unfiltered list still
        # tells us which file that position was meant to reference.
        base_path = str(store.value("session/base_path", "") or "")
        if not base_path and 0 <= base < len(stored):
            base_path = stored[base]
        self._apply_base_path(base_path, base, "Session")
        raw_mask = self._settings_store().value("session/mask", "")
        if raw_mask:
            try:
                self.mask = SkyMask.from_dict(json.loads(str(raw_mask)))
            except (ValueError, TypeError):
                self.mask = SkyMask()
        self._on_gallery_changed()
        self._status(f"Reopened {self.gallery.count()} frames")
        self.log(f"Reopened last session: {self.gallery.count()} frames.")

    # ------------------------------------------------------------------ sample
    def _open_sample(self):
        if self._busy:
            return

        def task(worker):
            lights, darks, folder = ensure_samples(
                progress=worker.report, cancel=worker.is_cancelled)
            worker.note(f"Sample project: {folder}")
            return lights, darks

        self._start_task("sample", task, "Preparing the sample nightscape…")

    def _on_sample_ready(self, payload):
        lights, darks = payload
        self.gallery.set_paths(lights)
        self.bias_panel.set_paths([])
        self.dark_panel.set_paths(darks)
        self.flat_panel.set_paths([])
        self.stack_settings.mode = "milky"
        self.stack_panel.set_settings(self.stack_settings)
        self._show_workspace("stack")
        self.status_label.setText(f"Sample loaded · {len(lights)} frames")
        self._status("Sample project loaded", 5000)
        self.log(f"Sample loaded: {len(lights)} lights, {len(darks)} darks.")

    # --------------------------------------------------------------- sky mask
    def _edit_sky_mask(self):
        if self._busy:
            return
        image = None
        if self._workspace == "develop" and self._dev_linear is not None:
            image = preview_from_linear(self._dev_linear, max_dim=1200)
        if image is None and self._result is not None:
            image = self._result.preview
        if image is None:
            image = self._base_preview_display()
        if image is None:
            QMessageBox.information(
                self, "No image", "Add light frames before editing the sky region.")
            return
        new_mask = edit_mask(image, self.mask, self)
        if new_mask is not None:
            self.mask = new_mask
            self._mark_dirty()
            self.stack_panel.set_mask_label(new_mask)
            self._refresh_hints()
            self._update_overlay()
            self.log(f"Sky region: {new_mask.label()}")
            if self._result is not None:
                self.log("Stack again to apply the new sky region.")

    def _update_overlay(self):
        if not self.overlay_button.isChecked():
            self.canvas.set_show_overlay(False)
            return
        alpha = None
        if self._result is not None and self._result.sky_alpha is not None:
            alpha = self._result.sky_alpha
        elif self._base_preview is not None:
            h, w = self._base_preview.shape[:2]
            alpha = self.mask.alpha(h, w)
        if alpha is None or (float(alpha.min()) > 0.999 and self.mask.is_all()):
            self.canvas.set_show_overlay(False)
            return
        # The canvas only ever shows a preview-sized image, so rasterise the
        # overlay at that scale instead of at full stack resolution (a 24 MP
        # mask would otherwise keep ~96 MB alive and be rescaled on every
        # repaint).
        alpha, _ = resize_to_max(alpha, 1400)
        overlay = segmentation_overlay(alpha, 0.45)
        self.canvas.set_overlay(overlay, 0.55)
        self.canvas.set_show_overlay(True)

    def _toggle_overlay(self, checked: bool):
        self.stack_settings.show_mask = bool(checked)
        if self.stack_panel.show_mask.isChecked() != bool(checked):
            self.stack_panel.show_mask.check.blockSignals(True)
            self.stack_panel.show_mask.setChecked(bool(checked))
            self.stack_panel.show_mask.check.blockSignals(False)
        self._update_overlay()

    # --------------------------------------------------------------- previews
    def _base_preview_display(self):
        if self._base_preview is None:
            self._load_base_preview(force=True)
        return self._base_preview

    def _load_base_preview(self, force: bool = False):
        paths = self.gallery.paths()
        if not paths or self._result is not None:
            return
        base = self.gallery.base_index()
        if not (0 <= base < len(paths)):
            base = len(paths) // 2
        path = paths[base]
        try:
            key = (path, os.path.getmtime(path))
        except OSError:
            key = (path, 0)
        if not force and key == self._base_preview_key and self._base_preview is not None:
            display = self._base_preview
        else:
            try:
                arr, info = decode_image(path, half_size=True, max_dim=1500)
                display = preview_from_linear(
                    to_float(arr), max_dim=1500,
                    stretch=bool(info.get("is_raw")))
                scale = float(info.get("scale", 1.0)) or 1.0
                self._base_dims = (
                    max(1, int(round(arr.shape[1] / scale))),
                    max(1, int(round(arr.shape[0] / scale))),
                )
            except Exception as exc:
                self.canvas.clear("Could not load the base frame", str(exc))
                return
            self._base_preview = display
            self._base_preview_key = key
            if self._workspace == "stack" and self._result is None:
                self.canvas.set_images(
                    display, None, detail=os.path.basename(path))
        if self._workspace == "stack" and self._result is None:
            self.canvas.set_images(display, None, detail=os.path.basename(path))
            self._update_overlay()

    # ------------------------------------------------------------------- run
    def _source_paths(self) -> list[str]:
        return self.gallery.paths()

    def _base_index(self) -> int:
        return self.gallery.base_index()

    def _start(self, preview: bool):
        if self._busy:
            return
        paths = self._source_paths()
        if not paths:
            QMessageBox.information(
                self, APP_NAME, "Add at least one light frame first.")
            return
        self.stack_settings = self.stack_panel.collect()
        self.stack_settings.show_mask = self.overlay_button.isChecked()
        problems = self.stack_settings.validate()
        if problems:
            QMessageBox.warning(self, APP_NAME, "\n".join(problems))
            return

        base = self._base_index()
        if not (0 <= base < len(paths)):
            base = len(paths) // 2
        if preview:
            limit = max(2, int(self.stack_settings.preview_max_images))
            if len(paths) > limit:
                idx = sorted({int(round(v))
                              for v in np.linspace(0, len(paths) - 1, limit)})
                if base not in idx:
                    idx = sorted(set(idx) | {base})
                base = idx.index(base)
                paths = [paths[i] for i in idx]

        # Align-only and time-lapse write files directly, so they need a folder.
        output_path = ""
        if not preview:
            start_dir = os.path.dirname(paths[0]) if paths else os.path.expanduser("~")
            if self.stack_settings.method == "align_only":
                folder = QFileDialog.getExistingDirectory(
                    self, "Choose a folder for the aligned frames", start_dir)
                if not folder:
                    return
                output_path = folder
            elif self.stack_settings.timelapse:
                folder = QFileDialog.getExistingDirectory(
                    self, "Choose a folder for the time-lapse frames", start_dir)
                if not folder:
                    return
                stem = os.path.splitext(os.path.basename(paths[0]))[0]
                ext = format_extension(self.stack_settings.output_format)
                output_path = os.path.join(folder, f"{stem}_timelapse{ext}")

        job = StackJob(
            star_paths=paths,
            base_index=base,
            dark_paths=self.dark_panel.paths(),
            flat_paths=self.flat_panel.paths(),
            bias_paths=self.bias_panel.paths(),
            output_path=output_path,
            settings=self.stack_settings,
            mask=self.mask,
            preview=preview,
            preview_max_dim=1500,
            keep_image=True,
            streak_mask=self._streak_mask,
            develop=(self.develop_panel.collect()
                     if self.stack_settings.timelapse else None),
        )
        self.log_view.clear()
        self.progress.setValue(0)
        self.status_label.setText("Starting…")
        self.canvas.set_message(
            "Previewing…" if preview else "Stacking…",
            "This can take a while for many large RAW frames.")
        self._set_running(True)
        self._live_token += 1
        token = self._live_token

        worker = JobWorker(job, self)
        worker.progress.connect(self._on_progress)
        worker.preview.connect(
            lambda image, t=token: self._on_live_preview(image, t))
        worker.log.connect(self.log)
        worker.done.connect(lambda result, p=preview: self._on_done(result, p))
        worker.failed.connect(self._on_failed)
        worker.canceled.connect(self._on_canceled)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _combine_narrowband(self):
        """Read three filter masters, combine them and open the result."""
        if self._busy:
            return
        dialog = CombineDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        opts = dialog.settings()
        if not opts["paths"]:
            return

        def task(worker):
            started = time.time()
            arrays: dict[str, np.ndarray] = {}
            for step, name in enumerate(("ha", "o3", "sii")):
                path = opts["paths"].get(name)
                if not path:
                    continue
                if worker.is_cancelled():
                    raise InterruptedError
                worker.report(0.05 + 0.15 * step,
                              f"Reading {CHANNEL_NAMES.get(name, name)}…")
                arr, info = decode_image(path)
                if not info.get("linear") and not info.get("is_raw"):
                    raise CombineError(
                        f"{os.path.basename(path)} is not a linear image. "
                        "Combine 16-bit linear TIFF or FITS masters, not a "
                        "JPEG or display-encoded TIFF.")
                arrays[name] = arr
                worker.note(
                    f"Read {CHANNEL_NAMES.get(name, name)} · "
                    f"{arr.shape[1]}×{arr.shape[0]}")
            if worker.is_cancelled():
                raise InterruptedError
            worker.report(0.58, "Aligning and combining channels…")
            rgb, info = combine_narrowband(
                arrays["ha"], arrays.get("o3"), arrays.get("sii"),
                palette=opts["palette"], normalize=opts["normalize"],
                align=opts["align"], log=worker.note,
            )
            del arrays
            worker.report(0.92, "Building the preview…")
            preview = preview_of(rgb)
            stats = {
                "frames_total": len(opts["paths"]),
                "frames_used": len(opts["paths"]),
                "failed": [],
                "source": "narrowband",
                "preview": False,
                "elapsed": time.time() - started,
                "align_model": "",
                "wcs_frames": 0,
                "quality": {},
                "frames": [],
                "stack": {
                    "method": "narrowband",
                    "frames": len(opts["paths"]),
                    "palette": PALETTES[opts["palette"]].name,
                    "channels": info.to_dict(),
                },
            }
            return StackResult(preview=preview, image=rgb, stats=stats)

        self.log_view.clear()
        self._start_task("narrowband", task, "Combining narrowband channels…")

    def _on_done(self, result: StackResult, preview: bool):
        self._finish_worker()
        self._result = result
        self.progress.setValue(1000)
        stats = result.stats or {}
        used = stats.get("frames_used", 0)
        total = stats.get("frames_total", used)
        elapsed = float(stats.get("elapsed", 0.0))
        if preview:
            self.status_label.setText(f"Preview · {used}/{total} frames")
            self.canvas.set_images(result.preview, None,
                                   detail=self._result_detail())
            self.log(f"Preview finished in {elapsed:.1f}s — {used}/{total} frames.")
        elif stats.get("align_only"):
            out_dir = stats.get("output_dir", "")
            self.status_label.setText(f"Aligned · {used}/{total} frames")
            self.canvas.set_images(result.preview, None,
                                   detail=self._result_detail())
            self.log(
                f"Aligned {used} frame(s) in {elapsed:.1f}s → {out_dir}")
            self._show_workspace("stack")
        elif (stats.get("stack") or {}).get("method") == "timelapse":
            tl = stats.get("stack") or {}
            groups = int(tl.get("groups", 0) or 0)
            self.status_label.setText(
                f"Time-lapse ready · {groups} steps")
            self.log(
                f"Time-lapse finished in {elapsed:.1f}s — {groups} steps "
                f"of {tl.get('frames', 0)} frames.")
            if tl.get("video"):
                self.log(f"Movie: {tl['video']}")
            self._adopt_result(result)
        else:
            self.status_label.setText(f"Stack ready · {used}/{total} frames")
            self.log(f"Stack finished in {elapsed:.1f}s — {used}/{total} frames.")
            self._adopt_result(result)
        if stats.get("failed"):
            self.log("Skipped: " + ", ".join(stats["failed"]))
        self._refresh_hints()
        self._update_buttons()

    def _adopt_result(self, result: StackResult):
        """Make ``result`` the develop source and open the Develop workspace."""
        self._auto_preset_for_mode()
        self._ensure_develop_source()
        self.gallery.set_badges(result.stats.get("frames") or [])
        self._history = []
        self._history_index = -1
        self._seed_history()
        self._show_workspace("develop")

    def _on_failed(self, message: str):
        trace = self._worker.error_trace if self._worker is not None else ""
        self._finish_worker()
        self.progress.setValue(0)
        self.status_label.setText("Failed")
        self._status("Failed")
        self.canvas.set_message("Something went wrong", message)
        self.log("ERROR: " + message)
        if trace:
            self.log(trace)
        QMessageBox.critical(self, APP_NAME, message)

    def _on_canceled(self):
        self._finish_worker()
        self.progress.setValue(0)
        self.status_label.setText("Cancelled")
        self._status("Cancelled")
        self.canvas.set_message(
            "Cancelled",
            "A normal stack keeps nothing until it finishes; Align only and "
            "Time-lapse keep frames already saved.")
        self.log("Cancelled.")

    def _set_running(self, running: bool):
        self._busy = running
        if running:
            self._job_started = time.monotonic()
            self._job_eta = None
        else:
            self._job_started = 0.0
            self._job_eta = None
        for widget in (self.gallery, self.calibration_tabs,
                       self.stack_panel):
            widget.setEnabled(not running)
        self.develop_panel.setEnabled(not running and self._result is not None)
        self.preview_button.setEnabled(not running and self.gallery.count() > 0)
        self.stack_button.setEnabled(not running and self.gallery.count() > 0)
        self.cancel_button.setVisible(running)
        self.cancel_button.setEnabled(running)
        self.progress.setVisible(running)
        self.workspace_toggle.setEnabled(not running)
        self.add_button.setEnabled(not running)
        self.sample_button.setEnabled(not running)
        self.develop_export_button.setEnabled(
            not running and self._result is not None)
        self._update_tool_visibility()
        self._update_buttons()

    def _finish_worker(self):
        self._worker = None
        self._set_running(False)

    def _cancel(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
        if self._task is not None and self._task.isRunning():
            self._task.cancel()
        self.cancel_button.setEnabled(False)
        self.status_label.setText("Cancelling…")
        self.log("Cancelling — finishing the current step…")

    def _on_live_preview(self, image, token: int):
        """Show the running integration while the real stack is still working."""
        if (image is None or not self._busy or token != self._live_token):
            return
        self.canvas.set_images(
            image, None, detail="Live preview · stacking",
            preserve_view=True)

    def _on_progress(self, frac: float, message: str):
        frac = float(np.clip(frac, 0.0, 1.0))
        self.progress.setValue(int(round(frac * 1000)))
        eta = ""
        if self._job_started > 0.0 and 0.03 <= frac < 0.999:
            elapsed = time.monotonic() - self._job_started
            if elapsed >= 2.0:
                estimate = elapsed * (1.0 - frac) / frac
                if self._job_eta is not None:
                    # Phase changes make the instantaneous rate jumpy; keep
                    # the read-out calm instead of flickering every frame.
                    estimate = 0.7 * self._job_eta + 0.3 * estimate
                self._job_eta = estimate
                eta = format_eta(estimate)
        self.status_label.setText(f"{message} · {eta}" if eta else message)
        self.status_label.setToolTip(message)

    def _status(self, message: str, timeout: int = 0):
        """Show a short status message in the action bar."""
        if message:
            self.status_label.setText(message)

    def log(self, message: str):
        if not message:
            return
        self.log_view.appendPlainText(message)
        bar = self.log_view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _toggle_details(self, checked: bool):
        self.log_drawer.setVisible(bool(checked))

    def _show_frame_report(self):
        rows = (self._result.stats or {}).get("frames") if self._result else None
        if not rows:
            return
        FrameReportDialog(rows, self).exec()

    def _show_shortcuts(self):
        ShortcutsDialog(self).exec()

    # ------------------------------------------------------------------ tour
    def _maybe_first_run_tour(self):
        """Offer the walkthrough once, the first time the window is opened."""
        if self._busy or self._tour is not None or not self.isVisible():
            return
        store = self._settings_store()
        try:
            seen = bool(store.value("ui/tour_seen", False, type=bool))
        except TypeError:
            seen = bool(store.value("ui/tour_seen", False))
        if not seen:
            self._show_tour(first_run=True)

    def _show_tour(self, *_args, first_run: bool = False):
        from .tour import TourDialog

        if self._tour is not None:
            self._tour.raise_()
            self._tour.activateWindow()
            return
        dialog = TourDialog(self, first_run=first_run)
        self._tour = dialog
        dialog.finished.connect(self._on_tour_finished)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_tour_finished(self, *_args):
        self._tour = None
        try:
            self._settings_store().setValue("ui/tour_seen", True)
        except Exception:
            pass

    def _set_clipping(self, checked: bool):
        self.canvas.set_clipping(bool(checked) and self.canvas.has_image())
        if checked and self._workspace == "develop":
            self.canvas.setFocus()

    def _set_help(self, checked: bool):
        checked = bool(checked)
        set_help_visible(checked)
        # The topbar button and the View menu item are the same switch; keep
        # both showing the truth whichever one the user touched.
        for widget in (self.help_button, getattr(self, "help_action", None)):
            if widget is None:
                continue
            widget.blockSignals(True)
            widget.setChecked(checked)
            widget.blockSignals(False)
        self._update_tool_visibility()

    # --------------------------------------------------------------- develop
    def _ensure_develop_source(self) -> bool:
        if self._result is None:
            return False
        if self._dev_source_id == id(self._result) and self._dev_linear is not None:
            return True
        # Develop starts from the un-enhanced stack.  HDR tone mapping and
        # auto brightness already stretch the finished preview; stretching
        # that result again here amplified the sky noise and made an
        # 11-frame stack look noisier than a single frame.
        image = getattr(self._result, "linear_image", None)
        if image is None:
            image = self._result.image
        if image is None:
            return False
        proxy, _ = resize_to_max(image, 1500, area=True)
        if proxy.ndim == 2:
            proxy = np.repeat(proxy[..., None], 3, axis=2)
        h, w = proxy.shape[:2]
        alpha = None
        if self._result.sky_alpha is not None:
            alpha = self._result.sky_alpha
            if alpha.shape[:2] != (h, w):
                alpha = resize(alpha, w, h)
        valid = None
        if self._result.valid is not None:
            valid = self._result.valid
            if valid.shape[:2] != (h, w):
                valid = resize(valid.astype(np.float32), w, h) > 0.5
        sky_ok = alpha is not None and not bool(np.all(alpha > 0.999))
        self._dev_linear = np.ascontiguousarray(proxy.astype(np.float32))
        # Ratio of proxy pixels to master pixels.  Operations specified in
        # sensor pixels (deconvolution) must be scaled by this on the proxy, or
        # the preview lies about how strong they are.
        source_dim = max(1, max(image.shape[:2]))
        self._dev_scale = min(1.0, float(max(proxy.shape[:2])) / source_dim)
        self._dev_alpha = alpha if sky_ok else None
        self._dev_valid = valid
        self._dev_source_id = id(self._result)
        self._detail_centre = None
        self._before_display = None
        self._before_key = None
        self._dev_base = None
        self._dev_base_key = None
        self.develop_panel.set_parts_available(
            sky_ok, sky_ok)
        return True

    def _on_develop_changed(self):
        self._dev_user_edited = True
        self._mark_dirty()
        self.develop_settings = self.develop_panel.collect()
        self._render_timer.start()

    def _on_preset_applied(self, _name: str):
        self._dev_user_edited = True
        self._mark_dirty()
        self.develop_settings = self.develop_panel.collect()
        self._render_timer.start(10)

    def _auto_preset_for_mode(self):
        """Pick the preset that suits the stack mode unless the user chose one.

        A lighten-blended trail stack keeps every trail pixel, so its sky
        background sits about twice as high as a deep-sky stack's.  Showing it
        with the Milky Way preset turns it into flat grey, which reads like a
        broken render; the Star Trails preset pulls the background back to a
        true night level.  Both presets stay available in Develop.
        """
        wanted = {
            "trails": "Star Trails",
            "stars": "Deep Sky",
            "milky": "Milky Way",
        }.get(self.stack_settings.mode, "Milky Way")
        if self._dev_user_edited or self.develop_settings.preset == wanted:
            return
        self.develop_panel.apply_preset(wanted)
        self.develop_settings = self.develop_panel.collect()
        self._dev_user_edited = False

    def _develop_base(self, settings, alpha):
        """Linear input with the calibration steps applied, cached.

        Background subtraction, sky neutralisation, SCNR and star-core repair
        depend only on the source image and those four switches, but they cost
        about as much as the rest of the preview put together.  Dragging a
        Light or Colour slider reuses the last result instead of refitting the
        sky gradient on every frame.
        """
        key = (
            settings.background, settings.neutralize, settings.scnr,
            settings.repair_cores, id(alpha),
            int(getattr(settings, "deconvolve", 0) or 0),
            float(getattr(settings, "deconvolve_sigma", 1.2)),
            bool(getattr(settings, "star_balance", False)),
        )
        if self._dev_base_key == key and self._dev_base is not None:
            return self._dev_base
        img = self._dev_linear
        try:
            if settings.background:
                img = subtract_background(img, alpha)
            if int(getattr(settings, "deconvolve", 0) or 0) > 0:
                # The PSF radius is in master pixels; the preview is a smaller
                # proxy, so scale it down or a 1.2 px kernel would be four
                # times wider than a whole preview star.  At proxy scale the
                # result is nearly identical to the input, which is honest:
                # deconvolution restores detail that only exists at full size.
                img = richardson_lucy(
                    img,
                    sigma=float(getattr(settings, "deconvolve_sigma", 1.2))
                    * float(getattr(self, "_dev_scale", 1.0)),
                    iterations=int(settings.deconvolve))
            if getattr(settings, "star_balance", False):
                img = star_white_balance(img, alpha)
            # Same order as render_develop: SCNR first, then the background
            # balance, so the two steps cannot undo each other.
            if settings.scnr:
                img = remove_green(img, alpha)
            if settings.neutralize:
                img = neutralize_sky_image(img, alpha)
            if settings.repair_cores:
                img = repair_star_cores(img)
        except Exception as exc:
            self.log(f"Calibration step failed: {exc}")
            return self._dev_linear
        self._dev_base = img
        self._dev_base_key = key
        return img

    def _toggle_detail(self, checked: bool):
        """Switch the develop canvas between the proxy and a 1:1 loupe."""
        if checked and (self._result is None or self._result.image is None):
            self.detail_button.blockSignals(True)
            self.detail_button.setChecked(False)
            self.detail_button.blockSignals(False)
            return
        self._detail_on = bool(checked)
        if self._detail_on:
            self._render_detail()
        else:
            self._detail_centre = None
            self._render_develop()
            self.canvas.zoom_fit()

    def _render_detail(self):
        """Render a full-resolution window around the pointer, then show it 1:1."""
        if self._result is None:
            return
        image = getattr(self._result, "linear_image", None)
        if image is None:
            image = self._result.image
        if image is None:
            return
        h, w = image.shape[:2]
        original = self.develop_panel.collect()
        self.develop_settings = original
        # The stored crop is normalised to the whole frame; it cannot be reused
        # on a window, so the loupe shows the uncropped (still rotated) frame.
        local = DevelopSettings.from_dict(original.to_dict())
        local.crop = None

        # Keep one source-pixel anchor.  The canvas usually shows a 1400-px
        # proxy, and while the loupe is open it shows the detail window, so its
        # pointer coordinates are not full-resolution coordinates.  Convert the
        # proxy position once, then reuse the anchor across edits.
        if self._detail_centre is None:
            point = (self.canvas.hover_image_position()
                     or self.canvas.view_centre_image())
            size = self.canvas.image_size()
            if point is not None and size.width() > 0 and size.height() > 0:
                fx = point.x() / float(size.width())
                fy = point.y() / float(size.height())
            else:
                fx = fy = 0.5
            sx, sy = self._display_to_source(fx, fy)
            ph, pw = self._dev_linear.shape[:2]
            self._detail_centre = (
                int(round(sx * w / max(1, pw))),
                int(round(sy * h / max(1, ph))),
            )
        cx, cy = self._detail_centre
        span = max(320, min(1600, w, h))
        x0 = max(0, min(w - span, cx - span // 2))
        y0 = max(0, min(h - span, cy - span // 2))
        x1, y1 = min(w, x0 + span), min(h, y0 + span)
        crop = np.ascontiguousarray(image[y0:y1, x0:x1])

        alpha = self._result.sky_alpha
        if alpha is not None and alpha.shape[:2] == (h, w):
            alpha = np.ascontiguousarray(alpha[y0:y1, x0:x1])
        else:
            alpha = None
        valid = self._result.valid
        if valid is not None and valid.shape[:2] == (h, w):
            valid = np.ascontiguousarray(valid[y0:y1, x0:x1])
        else:
            valid = None
        if not local.segmentation:
            alpha = None
        try:
            display = render_preview(
                crop, local, sky_alpha=alpha, valid=valid, max_dim=None,
                background=local.background, neutralize=local.neutralize,
                scnr=local.scnr,
                repair_cores=local.repair_cores, deconvolve=True,
                star_balance=None)
        except Exception as exc:
            self.log(f"Detail preview failed: {exc}")
            return
        self.canvas.set_images(
            display, None,
            detail=f"1:1 detail · {display.shape[1]}×{display.shape[0]} px")
        self.canvas.zoom_actual()
        self.develop_panel.set_histogram(histogram(display))
        self._record_history(original)

    def _render_develop(self):
        if self._dev_linear is None:
            return
        if self._detail_on:
            self._render_detail()
            return
        settings = self.develop_panel.collect()
        self.develop_settings = settings
        alpha = self._dev_alpha if settings.segmentation else None
        try:
            display = render_preview(
                self._develop_base(settings, alpha), settings,
                sky_alpha=alpha, valid=self._dev_valid, max_dim=1400,
                deconvolve=False, star_balance=False)
        except Exception as exc:
            self.log(f"Develop preview failed: {exc}")
            return
        key = (round(float(settings.rotation), 3),
               tuple(settings.crop) if settings.crop else None)
        if self._before_display is None or key != self._before_key:
            neutral = DevelopSettings(
                segmentation=False, auto_stretch=True,
                rotation=settings.rotation, crop=settings.crop)
            try:
                self._before_display = render_preview(
                    self._dev_linear, neutral, max_dim=1400)
                self._before_key = key
            except Exception:
                self._before_display = None
        self.canvas.set_images(display, self._before_display,
                               detail=self._result_detail())
        self.develop_panel.set_histogram(histogram(display))
        self._record_history(settings)

    # --------------------------------------------------------------- history
    def _seed_history(self):
        settings = self.develop_panel.collect()
        self._history = [DevelopSettings.from_dict(settings.to_dict())]
        self._history_index = 0
        # The next edit always starts a new history step instead of merging
        # into the freshly seeded baseline.
        self._history_time = 0.0
        self._update_history_ui()

    def _record_history(self, settings: DevelopSettings):
        if self._history_lock:
            return
        snapshot = DevelopSettings.from_dict(settings.to_dict())
        if 0 <= self._history_index < len(self._history):
            if self._history[self._history_index].to_dict() == snapshot.to_dict():
                return
        now = time.time()
        if (self._history
                and self._history_index == len(self._history) - 1
                and now - self._history_time < 0.9):
            self._history[self._history_index] = snapshot
        else:
            del self._history[self._history_index + 1:]
            self._history.append(snapshot)
            self._history_index = len(self._history) - 1
        self._history_time = now
        self._update_history_ui()

    def _apply_history(self, settings: DevelopSettings):
        self._history_lock = True
        try:
            self.develop_panel.set_develop(
                DevelopSettings.from_dict(settings.to_dict()))
            self.develop_settings = self.develop_panel.collect()
            self._render_develop()
        finally:
            self._history_lock = False
        self._history_time = 0.0
        self._update_history_ui()

    def _copy_develop_settings(self):
        """Put the current develop recipe on the clipboard as readable JSON."""
        text = json.dumps(self.develop_settings.to_dict(), indent=2,
                          sort_keys=True)
        QApplication.clipboard().setText(text)
        self._status("Develop settings copied")
        self.log("Copied develop settings to the clipboard as JSON.")

    def _paste_develop_settings(self):
        """Apply a develop recipe copied from another stack as JSON."""
        text = QApplication.clipboard().text().strip()
        if not text:
            QMessageBox.information(
                self, APP_NAME, "The clipboard is empty.")
            return
        try:
            data = json.loads(text)
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            settings = DevelopSettings.from_dict(data)
        except (ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(
                self, APP_NAME,
                "The clipboard does not contain valid develop settings.\n\n"
                f"{exc}")
            return
        self._apply_history(settings)
        # _apply_history resets the merge timer, so this lands as a new step.
        self._record_history(self.develop_settings)
        self._dev_user_edited = True
        self._mark_dirty()
        self._status("Develop settings pasted")
        self.log("Pasted develop settings from the clipboard.")

    def _undo_develop(self):
        if self._history_index > 0:
            self._history_index -= 1
            self._apply_history(self._history[self._history_index])

    def _redo_develop(self):
        if self._history_index + 1 < len(self._history):
            self._history_index += 1
            self._apply_history(self._history[self._history_index])

    def _update_history_ui(self):
        self.undo_button.setEnabled(self._history_index > 0)
        self.redo_button.setEnabled(
            0 <= self._history_index + 1 < len(self._history))
        labels = ["1 · Original"]
        for i in range(1, len(self._history)):
            step = self._describe_history_step(
                self._history[i - 1], self._history[i])
            labels.append(f"{i + 1} · {step}")
        picker = self.history_picker
        picker.blockSignals(True)
        picker.clear()
        picker.addItems(labels)
        if self._history:
            picker.setCurrentIndex(
                max(0, min(self._history_index, len(labels) - 1)))
        picker.blockSignals(False)
        picker.setEnabled(len(self._history) > 1)
        # Keep the Edit menu honest: an Undo that cannot undo should be grey.
        for action, available in (
                (getattr(self, "undo_action", None), self._history_index > 0),
                (getattr(self, "redo_action", None),
                 0 <= self._history_index + 1 < len(self._history))):
            if action is not None:
                action.setEnabled(available)
        self._refresh_inspector_chrome()

    @staticmethod
    def _describe_history_step(before: DevelopSettings,
                               after: DevelopSettings) -> str:
        """A short, human name for what one history step changed."""
        old, new = before.to_dict(), after.to_dict()
        names: list[str] = []
        if new.get("preset") != old.get("preset"):
            names.append(str(new.get("preset") or "Neutral"))

        fields = (
            ("exposure", "Exposure"), ("contrast", "Contrast"),
            ("highlights", "Highlights"), ("shadows", "Shadows"),
            ("whites", "Whites"), ("blacks", "Blacks"),
            ("saturation", "Saturation"), ("vibrance", "Vibrance"),
            ("clarity", "Clarity"), ("denoise", "Denoise"),
            ("sharpen", "Sharpen"), ("vignette", "Vignette"),
            ("grain", "Grain"), ("black_point", "Black point"),
            ("white_point", "White point"), ("midtone", "Midtone"),
            ("curve_points", "Curve"),
            ("wb_r", "White balance"), ("wb_g", "White balance"),
            ("wb_b", "White balance"),
        )
        for part in ("whole", "sky", "foreground"):
            a = new.get(part) or {}
            b = old.get(part) or {}
            for field, label in fields:
                if a.get(field) == b.get(field):
                    continue
                prefix = "" if part == "whole" else f"{part.title()} "
                names.append(prefix + label)
        for field, label in (
            ("auto_stretch", "Auto stretch"), ("stretch", "Stretch"),
            ("background", "Background"), ("neutralize", "Neutralise"),
            ("star_balance", "Star balance"), ("scnr", "Green removal"),
            ("repair_cores", "Core repair"), ("deconvolve", "Deconvolution"),
            ("edge", "Sky mask edge"), ("segmentation", "Sky mask"),
            ("rotation", "Rotation"), ("crop", "Crop"),
        ):
            if new.get(field) != old.get(field):
                names.append(label)

        unique: list[str] = []
        for name in names:
            if name not in unique:
                unique.append(name)
        if not unique:
            return "Edit"
        text = " · ".join(unique[:2])
        if len(unique) > 2:
            text += f" +{len(unique) - 2}"
        return text

    def _jump_history(self, index: int):
        if 0 <= index < len(self._history) and index != self._history_index:
            self._history_index = index
            self._apply_history(self._history[index])

    def _reset_develop(self):
        neutral = DevelopSettings(segmentation=True)
        self._history_lock = True
        try:
            self.develop_panel.set_develop(neutral)
            self.develop_settings = self.develop_panel.collect()
            self._render_develop()
        finally:
            self._history_lock = False
        self._history_time = 0.0
        self._record_history(neutral)

    def _neutralize_sky(self):
        if self._dev_linear is None:
            return
        alpha = self._dev_alpha if self.develop_panel.collect().segmentation else None
        try:
            gains = neutralize_sky(self._dev_linear, alpha)
        except Exception as exc:
            self.log(f"Neutralize failed: {exc}")
            return
        self.develop_panel.set_white_balance(*gains)
        self._render_timer.start(10)

    def _start_pick(self):
        if self._dev_linear is None:
            return
        if not self.pick_button.isChecked():
            self.pick_button.setChecked(True)
        self.canvas.set_pick_mode(True)
        self.canvas.setFocus()
        self.status_label.setText("Click a neutral sky patch")

    def _display_frame_rect(self, settings) -> tuple[float, float, float, float]:
        """Return the visible rectangle in the resized, rotated frame.

        ``render_develop`` resizes first, rotates about the centre, then either
        applies the explicit crop or insets to the largest upright rectangle.
        Anything that maps between the canvas and the linear source has to undo
        exactly those steps; using the raw image width/height was off by the
        crop and rotation.
        """
        h, w = self._dev_linear.shape[:2]
        longest = max(h, w)
        if longest > 1400:
            scale = 1400.0 / float(longest)
            rw = max(1, int(round(w * scale)))
            rh = max(1, int(round(h * scale)))
        else:
            rw, rh = w, h
        crop = settings.crop
        if crop is not None and len(crop) >= 4:
            x0, y0, x1, y1 = (float(v) for v in crop[:4])
            x0, x1 = sorted((np.clip(x0, 0.0, 1.0), np.clip(x1, 0.0, 1.0)))
            y0, y1 = sorted((np.clip(y0, 0.0, 1.0), np.clip(y1, 0.0, 1.0)))
            px0 = max(0, min(rw - 1, int(round(x0 * rw))))
            py0 = max(0, min(rh - 1, int(round(y0 * rh))))
            px1 = max(px0 + 1, min(rw, int(round(x1 * rw))))
            py1 = max(py0 + 1, min(rh, int(round(y1 * rh))))
            return float(px0), float(py0), float(px1 - px0), float(py1 - py0)
        if abs(float(settings.rotation) % 360.0) > 1e-6:
            from ..develop import _largest_inside_rect
            keep_w, keep_h = _largest_inside_rect(rw, rh, settings.rotation)
            keep_w = int(max(1, min(rw, round(keep_w))))
            keep_h = int(max(1, min(rh, round(keep_h))))
            return (
                float((rw - keep_w) // 2), float((rh - keep_h) // 2),
                float(keep_w), float(keep_h),
            )
        return 0.0, 0.0, float(rw), float(rh)

    def _display_to_source(self, fx: float, fy: float) -> tuple[int, int]:
        """Map a normalized displayed pixel back onto ``_dev_linear``.

        ``_display_frame_rect`` works in the ≤1400-px proxy frame that the
        canvas displays.  That rectangle must be scaled back to source pixels
        (it used to happen only on the rotation branch, so a cropped or plain
        6000-px frame was addressed in proxy coordinates).
        """
        settings = self.develop_panel.collect()
        h, w = self._dev_linear.shape[:2]
        longest = max(h, w)
        scale = 1400.0 / float(longest) if longest > 1400 else 1.0
        rw = max(1, int(round(w * scale)))
        rh = max(1, int(round(h * scale)))
        x0, y0, dw, dh = self._display_frame_rect(settings)
        px = x0 + float(fx) * max(0.0, dw - 1.0)
        py = y0 + float(fy) * max(0.0, dh - 1.0)
        angle = float(settings.rotation)
        if abs(angle % 360.0) > 1e-6:
            import cv2
            matrix = cv2.getRotationMatrix2D(
                (rw * 0.5 - 0.5, rh * 0.5 - 0.5), angle, 1.0)
            inv = cv2.invertAffineTransform(matrix)
            px, py = (
                inv[0, 0] * px + inv[0, 1] * py + inv[0, 2],
                inv[1, 0] * px + inv[1, 1] * py + inv[1, 2],
            )
        # The rectangle is in the proxy frame; scale it back to the source.
        px *= w / float(rw)
        py *= h / float(rh)
        x = int(round(np.clip(px, 0, w - 1)))
        y = int(round(np.clip(py, 0, h - 1)))
        return x, y

    def _crop_to_frame(self, crop):
        """Express a crop drawn on screen in the rotated frame's coordinates."""
        if crop is None:
            return None
        settings = self.develop_panel.collect()
        x0, y0, x1, y1 = (float(v) for v in crop[:4])
        old = settings.crop
        if old is not None and len(old) >= 4:
            a0, b0, a1, b1 = (float(v) for v in old[:4])
            return [
                a0 + x0 * (a1 - a0), b0 + y0 * (b1 - b0),
                a0 + x1 * (a1 - a0), b0 + y1 * (b1 - b0),
            ]
        if abs(float(settings.rotation) % 360.0) <= 1e-6:
            return [x0, y0, x1, y1]
        if self._dev_linear is None:
            return [x0, y0, x1, y1]
        h, w = self._dev_linear.shape[:2]
        # The crop is applied to the resized, rotated frame, so normalise
        # against that frame (rw x rh), not against the proxy.  The proxy is up
        # to 1500 px while the render is capped at 1400, and dividing by the
        # proxy made every crop about 7 % too small and biased to the corner.
        longest = max(h, w)
        if longest > 1400:
            scale = 1400.0 / float(longest)
            rw = max(1, int(round(w * scale)))
            rh = max(1, int(round(h * scale)))
        else:
            rw, rh = w, h
        rx0, ry0, dw, dh = self._display_frame_rect(settings)
        nx0, ny0 = rx0 / rw, ry0 / rh
        nx1, ny1 = (rx0 + dw) / rw, (ry0 + dh) / rh
        return [
            nx0 + x0 * (nx1 - nx0), ny0 + y0 * (ny1 - ny0),
            nx0 + x1 * (nx1 - nx0), ny0 + y1 * (ny1 - ny0),
        ]

    def _on_point_picked(self, fx: float, fy: float):
        self.pick_button.setChecked(False)
        if self._dev_linear is None:
            return
        x, y = self._display_to_source(fx, fy)
        h, w = self._dev_linear.shape[:2]
        radius = max(4, min(h, w) // 90)
        try:
            gains = pick_neutral(self._dev_linear, x, y, radius=radius)
        except Exception as exc:
            self.log(f"Pick failed: {exc}")
            return
        self.develop_panel.set_white_balance(*gains)
        self._render_timer.start(10)

    # ------------------------------------------------------------------ crop
    def _start_crop(self):
        if self._dev_linear is None:
            return
        self.crop_button.setChecked(True)
        self.canvas.set_crop_mode(True)
        self.canvas.setFocus()
        self.status_label.setText("Drag a crop rectangle · Esc cancels")

    def _toggle_crop(self, checked: bool):
        if checked:
            self._start_crop()
        else:
            self.canvas.set_crop_mode(False)

    def _on_crop_changed(self, crop):
        self.crop_button.setChecked(False)
        self.canvas.set_crop_mode(False)
        crop = self._crop_to_frame(crop)
        self.develop_panel.set_crop(crop)
        self._dev_user_edited = True
        self._mark_dirty()
        self.develop_settings = self.develop_panel.collect()
        self._render_timer.start(10)

    def _on_mode_cancelled(self):
        """Escape on the canvas must also release the toolbar toggles."""
        for button in (self.crop_button, self.pick_button, self.brush_button):
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
        if self._detail_on:
            self.detail_button.setChecked(False)
        if not self._busy:
            self.status_label.setText(self._idle_status_text())
        self._refresh_hints()

    def _reset_crop(self):
        self.canvas.clear_crop()
        self.develop_panel.set_crop(None)
        self._dev_user_edited = True
        self._mark_dirty()
        self.develop_settings = self.develop_panel.collect()
        self._render_timer.start(10)

    # --------------------------------------------------------------- streaks
    def _toggle_brush(self, checked: bool):
        if checked:
            if self._workspace == "develop":
                self.brush_button.setChecked(False)
                return
            self.canvas.set_paint_mode("streak", self.brush_slider.value())
            self.canvas.setFocus()
            self.status_label.setText("Paint over the streak · right-drag erases")
        else:
            self.canvas.set_paint_mode("none")

    def _brush_size_changed(self, value: int):
        self.canvas.set_brush_size(float(value))

    def _on_streak_painted(self, mask):
        if mask is None or not np.any(mask):
            self._streak_mask = None
        else:
            self._streak_mask = np.asarray(mask)
        self._mark_dirty()
        self.stack_panel.set_streak_state(self._streak_mask is not None)
        if self._streak_mask is not None:
            self.log("Streak mask painted — stack again to remove it.")
        else:
            self.log("Streak mask cleared.")

    def _clear_streaks(self):
        self.canvas.clear_strokes()
        self._streak_mask = None
        self._mark_dirty()
        self.stack_panel.set_streak_state(False)

    # ---------------------------------------------------------------- canvas
    def _zoom_fit(self):
        self.canvas.zoom_fit()

    def _zoom_actual(self):
        self.canvas.zoom_actual()

    def _zoom_in(self):
        self.canvas.zoom_in()

    def _zoom_out(self):
        self.canvas.zoom_out()

    def _on_cursor_info(self, x: int, y: int):
        if (x, y) == getattr(self, "_cursor_xy", None):
            return
        self._cursor_xy = (x, y)
        self.cursor_label.setText(f"x {x}  y {y}")

    def _canvas_compare(self, mode: str):
        self.canvas.set_compare(mode)
        if mode == "toggle":
            self.canvas.set_show_before(True)
        elif mode == "off":
            self.canvas.set_show_before(False)

    def _toggle_quick_compare(self):
        """Space shows the before image, like holding a proof in Lightroom."""
        if not self.canvas.has_image():
            return
        mode = "off" if self.canvas.compare_mode() != "off" else "toggle"
        self._canvas_compare(mode)
        self._sync_compare_controls()

    def _compact_compare(self, checked: bool):
        """The narrow-toolbar stand-in for the After/Split/Before control."""
        mode = "toggle" if checked else "off"
        self.compare.set_key(mode)
        self._canvas_compare(mode)

    def _sync_compare_controls(self):
        mode = self.canvas.compare_mode()
        self.compare.set_key(mode)
        self.compare_compact.blockSignals(True)
        self.compare_compact.setChecked(mode != "off")
        self.compare_compact.blockSignals(False)

    def _canvas_menu(self, position):
        """Right-click menu for the gestures that have no visible button."""
        if self.canvas.paint_mode() != "none":
            return
        if not self.canvas.has_image():
            return
        menu = QMenu(self)
        menu.addAction("Fit to window", self._zoom_fit)
        menu.addAction("Actual size (100%)", self._zoom_actual)
        if self.canvas.compare_mode() != "off" or self._workspace == "develop":
            label = ("Show after" if self.canvas.compare_mode() != "off"
                     else "Show before")
            menu.addAction(label, self._toggle_quick_compare)
        develop = self._workspace == "develop" and self._result is not None
        if develop:
            menu.addSeparator()
            crop = menu.addAction("Crop…", lambda: self.crop_button.click())
            crop.setCheckable(True)
            crop.setChecked(self.crop_button.isChecked())
            pick = menu.addAction("Pick neutral sky…",
                                  lambda: self.pick_button.click())
            pick.setCheckable(True)
            pick.setChecked(self.pick_button.isChecked())
            clip = menu.addAction("Clipping warning", self._set_clipping)
            clip.setCheckable(True)
            clip.setChecked(bool(self.clipping_action.isChecked()))
            clip.setEnabled(self.clipping_action.isEnabled())
        menu.exec(self.canvas.mapToGlobal(position))

    def _on_compare_changed(self, mode: str):
        self.compare.set_key(mode)
        self.compare_compact.blockSignals(True)
        self.compare_compact.setChecked(mode != "off")
        self.compare_compact.blockSignals(False)
        if mode == "toggle":
            self.canvas.set_show_before(True)

    # ---------------------------------------------------------------- recipes
    def _mark_dirty(self):
        if self._recipe_dirty:
            return
        self._recipe_dirty = True
        self._update_title()

    def _update_title(self):
        label = APP_NAME
        if self._recipe_path:
            label = f"{APP_NAME} — {os.path.basename(self._recipe_path)}"
        self.setWindowTitle(label + "[*]")
        # Qt renders [*] as the platform's modified marker (a dot in the
        # close button on macOS) instead of a trailing asterisk.
        self.setWindowModified(bool(self._recipe_dirty))

    def _maybe_save_recipe(self) -> bool:
        """Offer to keep unsaved recipe edits.  False means "cancel".

        Only recipes that came from a file are prompted for, like any document
        window; an unsaved scratch session is not a document the user named.
        """
        if not self._recipe_dirty or self._recipe_path is None:
            return True
        reply = QMessageBox.question(
            self, APP_NAME,
            "Save the changes to this recipe before closing it?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            return False
        if reply == QMessageBox.StandardButton.Save:
            return self._save_recipe()
        return True

    def _save_recipe(self) -> bool:
        start = self._recipe_path or default_recipe_path(self.gallery.paths())
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Nightscape recipe", start, RECIPE_FILTER)
        if not path:
            return False
        recipe = Recipe(
            star_paths=self.gallery.paths(),
            dark_paths=self.dark_panel.paths(),
            flat_paths=self.flat_panel.paths(),
            bias_paths=self.bias_panel.paths(),
            base_index=self.gallery.base_index(),
            output_path=self._export_folder,
            mask=self.mask,
            stack=self.stack_panel.collect(),
            develop=self.develop_panel.collect(),
            export=self.export_settings,
        )
        try:
            path = recipe.save(path)
        except (OSError, RecipeError) as exc:
            QMessageBox.critical(self, "Could not save the recipe", str(exc))
            return False
        self._recipe_path = path
        self._recipe_dirty = False
        self._update_title()
        self._status(f"Recipe saved to {path}", 5000)
        self.log(f"Recipe saved: {path}")
        return True

    def _open_recipe(self):
        if self._busy:
            return
        if not self._maybe_save_recipe():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Nightscape recipe", "", RECIPE_FILTER)
        if not path:
            return
        self.open_recipe(path)

    def open_recipe(self, path: str):
        if self._busy:
            return
        try:
            recipe = Recipe.load(path)
        except RecipeError as exc:
            QMessageBox.critical(self, "Could not open the recipe", str(exc))
            return
        self._recipe_path = path
        self._recipe_dirty = False
        if recipe.output_path:
            self._export_folder = recipe.output_path
        # The recipe's develop settings are an explicit choice, so a later
        # stack must not replace them with the mode's automatic preset.
        self._dev_user_edited = True
        # The recipe stores the unfiltered list, so an index still names a file
        # even when some of them are missing.  Resolve it by name afterwards.
        base_path = ""
        if 0 <= recipe.base_index < len(recipe.star_paths):
            base_path = recipe.star_paths[recipe.base_index]
        self.gallery.set_paths(recipe.star_paths)
        self._apply_base_path(base_path, recipe.base_index, "Recipe")
        self.bias_panel.set_paths(recipe.bias_paths)
        self.dark_panel.set_paths(recipe.dark_paths)
        self.flat_panel.set_paths(recipe.flat_paths)
        self.mask = recipe.mask
        self.stack_settings = recipe.stack
        self.develop_settings = recipe.develop
        self.export_settings = recipe.export
        self.stack_panel.set_settings(recipe.stack)
        self.develop_panel.set_develop(recipe.develop)
        self.stack_panel.set_mask_label(self.mask)
        self.overlay_button.setChecked(bool(recipe.stack.show_mask))
        self._refresh_hints()
        self._update_overlay()
        self._recipe_dirty = False
        self._update_title()
        self._status(
            f"Recipe opened: {os.path.basename(path)}", 5000)
        self.log(f"Recipe opened: {path}")
        missing = recipe.missing_files()
        if missing:
            QMessageBox.warning(
                self, "Some files are missing",
                f"{len(missing)} file(s) from this recipe could not be found. "
                "Re-add them before stacking.")

    # ---------------------------------------------------------------- export
    def _default_export_path(self, kind: str) -> str:
        paths = self.gallery.paths()
        if paths:
            folder = os.path.dirname(paths[0])
            stem = os.path.splitext(os.path.basename(paths[0]))[0]
        else:
            folder = os.path.expanduser("~")
            stem = "nightscape"
        if self._export_folder:
            folder = self._export_folder
        if kind == "sequence":
            return os.path.join(folder, f"{stem}_sequence")
        if kind == "video":
            return os.path.join(folder, f"{stem}_nightscape.mp4")
        ext = {"tiff": ".tif", "tiff8": ".tif", "jpeg": ".jpg",
               "png": ".png"}.get(self.export_settings.format, ".tif")
        return os.path.join(folder, f"{stem}_nightscape{ext}")

    def _export(self):
        if self._busy:
            return
        if not self.gallery.paths():
            QMessageBox.information(
                self, APP_NAME, "Add frames before exporting.")
            return
        if self._result is not None and self._result.image is not None:
            source_size = (int(self._result.image.shape[1]),
                           int(self._result.image.shape[0]))
        else:
            source_size = self._base_dims
        dialog = ExportDialog(
            self.export_settings,
            self._default_export_path(self.export_settings.kind),
            self,
            source_size=source_size,
            frame_count=self.gallery.count())
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.export_settings = dialog.settings()
        # Keep the inspector's Format/Colour in step with the export dialog so
        # the two never disagree about what "Output" means.
        self.stack_panel.format.set_key(self.export_settings.format)
        self.stack_panel.color.set_key(self.export_settings.color_space)
        path = dialog.path()
        kind = self.export_settings.kind
        # Remember the destination for the recipe and the next Export.  A
        # sequence path is the folder itself; stills and movies name a file.
        self._export_folder = (
            path if os.path.splitext(path)[1] == "" else os.path.dirname(path))
        if kind == "image" and (self._result is None
                                or self._result.image is None):
            QMessageBox.information(
                self, APP_NAME,
                "Stack the frames before exporting a finished image.\n\n"
                "You can still export the source frames as a sequence or movie.")
            return
        if (kind == "image" and self._result is not None
                and self._result.stats.get("preview")):
            QMessageBox.information(
                self, APP_NAME,
                "This is a preview stack. Press Stack for the full-resolution "
                "result, then export the finished image.")
            return
        if kind == "video" and not video_available():
            QMessageBox.warning(
                self, APP_NAME,
                "ffmpeg was not found. Install it with Homebrew to export video.")
            return

        settings = self.export_settings
        develop = self.develop_panel.collect()
        if not settings.apply_develop:
            develop = DevelopSettings(
                rotation=develop.rotation, crop=develop.crop,
                segmentation=False, auto_stretch=False,
                background=False, neutralize=False, scnr=False,
                repair_cores=False)
        result = self._result
        app_name = f"{APP_NAME} {APP_VERSION}"
        # Read every widget/state value on the GUI thread before the worker
        # starts; Qt widgets must not be touched from the task thread.
        mask = self._export_mask()
        stack = self.stack_panel.collect()
        light_paths = self.gallery.paths()

        def task(worker):
            if kind == "image":
                worker.report(0.05, "Rendering the full-resolution image…")
                alpha = None
                if result is not None and result.sky_alpha is not None:
                    alpha = result.sky_alpha
                # Develop is defined on the linear stack.  Only fall back to
                # the enhanced image when Develop is switched off, so the
                # export matches what the Develop workspace showed.
                source = result.image
                if settings.apply_develop and result.linear_image is not None:
                    source = result.linear_image
                display = render_develop(
                    source, develop,
                    sky_alpha=alpha if develop.segmentation else None,
                    valid=result.valid,
                    background=develop.background,
                    neutralize=develop.neutralize,
                    scnr=develop.scnr,
                    repair_cores=develop.repair_cores,
                )
                worker.report(0.78, "Writing the image…")
                return save_image(
                    display, path,
                    fmt=settings.format,
                    quality=settings.quality,
                    color_space=settings.color_space,
                    metadata=app_name,
                    resize_percent=settings.resize,
                )

            # Sequence frames keep the source resolution; the Resize control
            # does the scaling.  A video is decoded at the delivery size so a
            # 4K movie is not silently upscaled from a 1920-px render.
            if kind == "video":
                max_dim = {
                    "1080p": 1920, "720p": 1280,
                }.get(settings.resolution, None)
            else:
                max_dim = None
            frames = iter_sequence(
                light_paths, stack, mask, develop,
                max_dim=max_dim,
                progress=worker.report,
                cancel=worker.is_cancelled,
            )
            if kind == "sequence":
                return save_sequence(
                    frames, path,
                    fmt=settings.format,
                    prefix="Nightscape",
                    quality=settings.quality,
                    color_space=settings.color_space,
                    metadata=app_name,
                    resize_percent=settings.resize,
                    progress=worker.report,
                    cancel=worker.is_cancelled,
                )
            return encode_video(
                frames, path,
                fps=settings.fps,
                codec=settings.video_codec,
                resolution=settings.resolution,
                quality=settings.quality,
                progress=worker.report,
                cancel=worker.is_cancelled,
            )

        title = {
            "image": "Rendering the image…",
            "sequence": "Rendering the sequence…",
            "video": "Rendering the movie…",
        }.get(kind, "Exporting…")
        self._start_task("export", task, title)

    def _export_mask(self) -> SkyMask:
        if self._result is not None and self._result.sky_alpha is not None:
            alpha = self._result.sky_alpha
            if not bool(np.all(alpha > 0.999)):
                step = max(1, max(alpha.shape) // 1400)
                small = np.clip(alpha[::step, ::step], 0.0, 1.0)
                return SkyMask(kind="irregular",
                               small=(small * 255.0 + 0.5).astype(np.uint8))
        return self.mask

    def _start_task(self, kind: str, fn, message: str):
        if self._busy:
            return
        self._task_kind = kind
        self.progress.setValue(0)
        self.status_label.setText(message)
        self._status(message)
        self._set_running(True)
        worker = TaskWorker(fn, self)
        worker.progress.connect(self._on_progress)
        worker.log.connect(self.log)
        worker.done.connect(self._on_task_done)
        worker.failed.connect(self._on_task_failed)
        worker.canceled.connect(self._on_task_canceled)
        worker.finished.connect(worker.deleteLater)
        self._task = worker
        worker.start()

    def _finish_task(self):
        self._task = None
        self._set_running(False)

    def _on_task_done(self, payload):
        kind = self._task_kind
        self._finish_task()
        self.progress.setValue(1000)
        if kind == "narrowband":
            self._result = payload
            self._adopt_result(payload)
            palette = (payload.stats.get("stack") or {}).get("palette", "")
            self.status_label.setText(f"Channels combined · {palette}")
            self.log(
                f"Combined narrowband channels ({palette}) in "
                f"{payload.stats.get('elapsed', 0.0):.1f} s.")
            self._refresh_hints()
            self._update_buttons()
            return
        if kind == "sample":
            self._on_sample_ready(payload)
            return
        if isinstance(payload, list):
            text = f"Exported {len(payload)} frames"
            detail = payload[0] if payload else ""
            shown = os.path.basename(os.path.dirname(detail)) if detail else ""
        else:
            text = "Export complete"
            detail = str(payload)
            shown = os.path.basename(detail.rstrip(os.sep)) if detail else ""
        if shown:
            text = f"{text} · {shown}"
        self.status_label.setText(text)
        self._status(text, 6000)
        self.log(f"{text}: {detail}")

    def _on_task_failed(self, message: str):
        trace = self._task.error_trace if self._task is not None else ""
        kind = self._task_kind
        self._finish_task()
        self.progress.setValue(0)
        self.status_label.setText("Failed")
        self._status("Failed")
        self.log("ERROR: " + message)
        if trace:
            self.log(trace)
        if kind != "sample":
            QMessageBox.critical(self, APP_NAME, message)

    def _on_task_canceled(self):
        self._finish_task()
        self.progress.setValue(0)
        self.status_label.setText("Cancelled")
        self._status("Cancelled")
        self.log("Cancelled.")

    # ------------------------------------------------------------------- misc
    def _dropped_paths(self, event) -> list[str]:
        if not event.mimeData().hasUrls():
            return []
        paths = []
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if os.path.isdir(path):
                paths.append(path)
            elif os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS:
                paths.append(path)
        return paths

    def dragEnterEvent(self, event):  # noqa: N802 - Qt API
        if not self._busy and self._dropped_paths(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):  # noqa: N802 - Qt API
        if not self._busy and self._dropped_paths(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):  # noqa: N802 - Qt API
        paths = self._dropped_paths(event)
        if not paths or self._busy:
            event.ignore()
            return
        # Dropping anywhere on the window works, not only on the frame list.
        self.gallery.add_paths(paths)
        event.acceptProposedAction()

    def _confirm_clear(self) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle("Clear all")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("Clear all frames, calibration and edits?")
        box.setInformativeText(
            "The source files on disk are not touched, but the current "
            "recipe association, stack and develop edits are discarded.")
        box.setStandardButtons(
            QMessageBox.StandardButton.Cancel
            | QMessageBox.StandardButton.Yes)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        return box.exec() == QMessageBox.StandardButton.Yes

    def _clear_all(self):
        if self._busy:
            return
        has_content = bool(
            self.gallery.count()
            or self.dark_panel.paths()
            or self.flat_panel.paths()
            or self.bias_panel.paths()
            or self._result is not None)
        if has_content and not self._confirm_clear():
            return
        self.gallery.clear()
        self.bias_panel.set_paths([])
        self.dark_panel.set_paths([])
        self.flat_panel.set_paths([])
        self.mask = SkyMask()
        self._streak_mask = None
        self.canvas.clear("Add frames to begin",
                          "Drop RAW or TIFF photos here — or open a sample project.")
        self._invalidate_result()
        # Do not leave the title claiming a recipe and Ctrl+S pointed at it.
        self._recipe_path = None
        self._recipe_dirty = False
        self._export_folder = ""
        self._update_title()
        self._refresh_hints()

    def _quick_start(self):
        QMessageBox.information(
            self, f"{APP_NAME} — quick start",
            "<b>1. Add your photos</b><br>"
            "Drop light frames onto the gallery or use <i>＋ Frames</i>. "
            "RAW files from most cameras work, and FITS or linear TIFF stacks "
            "are accepted too.<br><br>"
            "<b>2. Choose a scene</b><br>"
            "Milky Way keeps the landscape from your chosen frame sharp while "
            "it stacks the sky; Deep sky aligns and stacks stars only; Star "
            "trails keeps the frames as shot and blends them into long "
            "trails.<br><br>"
            "<b>3. Optional calibration</b><br>"
            "Add bias, dark and flat frames for cleaner results.<br><br>"
            "<b>4. Stack</b><br>"
            "Press <i>Stack</i>. The Develop workspace opens with the result.<br><br>"
            "<b>5. Develop and export</b><br>"
            "Adjust the light, colour and detail, then press <i>Export…</i> for "
            "a TIFF, JPEG, PNG, sequence or movie.",
        )

    def _about(self):
        QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h3>{APP_NAME} {APP_VERSION}</h3>"
            "<p>A Mac-native astrophotography stacker and non-destructive "
            "developer for nightscapes.</p>"
            "<p>Star and deep-sky stacking, dark/flat calibration, sigma "
            "clipping, freeze ground, six trail blends, comet tails, gap "
            "filling, streak removal, automatic sky segmentation, HDR tone "
            "mapping, light-pollution removal and a full develop workspace.</p>"
            "<p>Built with Python, NumPy, OpenCV, rawpy and PySide6.</p>",
        )

    def closeEvent(self, event):
        tour, self._tour = self._tour, None
        if tour is not None:
            tour.close()
        running = (
            (self._worker is not None and self._worker.isRunning())
            or (self._task is not None and self._task.isRunning())
        )
        if running:
            reply = QMessageBox.question(
                self, APP_NAME,
                "A job is still running. Cancel it and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            if self._worker is not None:
                self._worker.cancel()
                if not self._worker.wait(8000):
                    QMessageBox.information(
                        self, APP_NAME,
                        "The current step is still finishing. Please try closing "
                        "again in a moment.")
                    event.ignore()
                    return
            if self._task is not None:
                self._task.cancel()
                if not self._task.wait(8000):
                    QMessageBox.information(
                        self, APP_NAME,
                        "The current step is still finishing. Please try closing "
                        "again in a moment.")
                    event.ignore()
                    return
        if not self._maybe_save_recipe():
            event.ignore()
            return
        self._save_session()
        self._save_window_state()
        event.accept()


def run_app(argv: list[str] | None = None) -> int:
    """Create the Qt application and show the main window."""
    from .theme import apply_theme

    app = QApplication(argv if argv is not None else [])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    apply_theme(app)
    window = MainWindow()
    window.show()
    return app.exec()
