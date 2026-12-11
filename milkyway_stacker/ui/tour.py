"""First-run guided tour: a short, skippable walkthrough of the workflow.

Shown once when the app is first opened (unless dismissed), and always
available again from Help ▸ Guided Tour.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..config import APP_NAME
from .theme import ACCENT, BORDER, PANEL, TEXT, TEXT_DIM

# title, explanation, optional tip
STEPS: list[tuple[str, str, str]] = [
    (
        "Welcome to Nightscape Studio",
        "You have a folder of night photographs and want one finished picture. "
        "Nightscape Studio aligns the frames, stacks them and lets you develop "
        "the result — without changing a single original file.",
        "This tour takes about a minute. Leave whenever you like; it stays "
        "available under Help ▸ Guided Tour.",
    ),
    (
        "Add your frames",
        "Drop RAW, TIFF or FITS photos onto the frame gallery, or use ＋ Add. "
        "Bias, dark and flat frames are optional and live in the Calibration "
        "lists. Double-click a thumbnail to pick the frame that supplies a "
        "sharp landscape.",
        "Duplicates are skipped automatically, so dropping the same folder "
        "twice is harmless.",
    ),
    (
        "Choose the scene",
        "Milky Way keeps the landscape sharp while it stacks the sky. Deep sky "
        "aligns and stacks the stars only, for nebulae and galaxies. Star "
        "trails blends the frames into long arcs. The scene also picks a "
        "matching Develop preset.",
        "Milky Way starts with Freeze ground and automatic sky detection; both "
        "can be changed in Stack.",
    ),
    (
        "Preview, then stack",
        "Preview runs a small, fast stack so you can check framing and "
        "alignment before committing. Stack processes every frame at full "
        "resolution and keeps the result in memory; use Export to write a "
        "file. If a satellite crossed a light frame, Remove satellite trails "
        "in Align + sky replaces it from the other frames; Normalise sky "
        "background there matches each frame's gradient to the reference "
        "before clipping. Progress, time "
        "left and messages appear in the dock under the canvas; Details opens "
        "the full log and Cancel stops a job cleanly.",
        "A live preview updates in the canvas while the stack runs.",
    ),
    (
        "Develop",
        "Adjust exposure, colour and detail without touching the stacked "
        "master. Presets are a starting point; the Sky and Foreground targets "
        "let you treat each separately. Every change is a named step in the "
        "history list, so click back to any earlier look.",
        "1:1 Detail shows the true pixels, and Crop trims the frame.",
    ),
    (
        "Export",
        "Export a single image, a numbered sequence or a video. Choose the "
        "format, colour space and size; the dialog estimates the output size "
        "before anything is written. Develop edits can be baked in — or left "
        "out to keep a linear master.",
        "",
    ),
    (
        "Help is always nearby",
        "Every control with an ⓘ button explains itself in a pinned card. "
        "Help ▸ Keyboard Shortcuts lists every key, and Help ▸ Guided Tour "
        "reopens this walkthrough whenever you want it.",
        "Hide all ⓘ buttons with the ? button in the top bar or "
        "View ▸ Show Help Buttons.",
    ),
]


class TourDialog(QDialog):
    """A small, non-blocking walkthrough with Back / Next / Skip."""

    WIDTH = 620
    BAR = 14

    def __init__(self, parent=None, first_run: bool = False):
        super().__init__(parent)
        self.first_run = bool(first_run)
        self._index = 0
        self.setWindowTitle(f"Guided tour — {APP_NAME}")
        self.setObjectName("tour")
        self.setModal(False)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setStyleSheet(
            f"QDialog#tour {{ background: {PANEL}; border: 1px solid {BORDER};"
            f" border-radius: 14px; }}"
            f"QLabel {{ color: {TEXT}; }}"
            f"QLabel#tourCounter {{ color: {ACCENT}; font-size: 10px;"
            f" font-weight: 700; letter-spacing: 1px; }}"
            f"QLabel#tourTitle {{ font-size: 19px; font-weight: 700; }}"
            f"QLabel#tourBody {{ color: {TEXT_DIM}; font-size: 13px; }}"
            f"QLabel#tourTip {{ color: {TEXT}; font-size: 12px; }}"
            f"QFrame#tourTipBox {{ background: rgba(255, 255, 255, 0.04);"
            f" border: 1px solid {BORDER}; border-radius: 8px; }}"
            f"QScrollArea {{ background: transparent; border: 0px; }}"
            f"QProgressBar {{ background: #2a2f38; border: 0px;"
            f" border-radius: 2px; }}"
            f"QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 18)
        outer.setSpacing(10)

        self.counter = QLabel("")
        self.counter.setObjectName("tourCounter")
        outer.addWidget(self.counter)

        self.title = QLabel("")
        self.title.setObjectName("tourTitle")
        self.title.setWordWrap(True)
        outer.addWidget(self.title)

        body_w = self.WIDTH - 48 - self.BAR
        body = QWidget()
        body.setAutoFillBackground(False)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(8)
        self.body = QLabel("")
        self.body.setObjectName("tourBody")
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        body_layout.addWidget(self.body)

        self.tip_box = QFrame()
        self.tip_box.setObjectName("tourTipBox")
        tip_layout = QHBoxLayout(self.tip_box)
        tip_layout.setContentsMargins(10, 7, 10, 7)
        self.tip = QLabel("")
        self.tip.setObjectName("tourTip")
        self.tip.setWordWrap(True)
        tip_layout.addWidget(self.tip)
        body_layout.addWidget(self.tip_box)
        body_layout.addStretch(1)
        body.setFixedWidth(body_w)

        # One height for every step keeps the card from jumping as it pages.
        body_layout.activate()
        need = 0
        body.setFixedWidth(body_w)
        for title, text, tip in STEPS:
            self._set_text(title, text, tip)
            body_layout.activate()
            step_h = body_layout.totalHeightForWidth(body_w)
            if step_h <= 0:
                step_h = body.sizeHint().height()
            need = max(need, step_h)
        self._set_text(*STEPS[0])
        body_h = int(min(max(need, 130), 300))

        self.scroll = QScrollArea()
        self.scroll.setWidget(body)
        self.scroll.setWidgetResizable(False)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setFixedWidth(body_w + self.BAR)
        self.scroll.setFixedHeight(body_h)
        self.scroll.viewport().setAutoFillBackground(False)
        outer.addWidget(self.scroll)

        self.progress = QProgressBar()
        self.progress.setRange(1, len(STEPS))
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.setAccessibleName("Tour progress")
        outer.addWidget(self.progress)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.skip = QPushButton("Skip tour")
        self.skip.setProperty("flat", True)
        self.skip.setToolTip("Close the walkthrough; reopen it from Help")
        self.skip.setAccessibleName("Skip tour")
        self.skip.clicked.connect(self.reject)
        self.back = QPushButton("Back")
        self.back.setAccessibleName("Previous tour step")
        self.back.clicked.connect(self._back)
        self.next = QPushButton("Next")
        self.next.setProperty("accent", True)
        self.next.setDefault(True)
        self.next.setAccessibleName("Next tour step")
        self.next.clicked.connect(self._next)
        footer.addWidget(self.skip, 0)
        footer.addStretch(1)
        footer.addWidget(self.back, 0)
        footer.addWidget(self.next, 0)
        outer.addLayout(footer)

        self.setFixedWidth(self.WIDTH)
        self._render()

    # ------------------------------------------------------------- contents
    def _set_text(self, title: str, text: str, tip: str):
        self.title.setText(title)
        self.body.setText(text)
        self.tip.setText(tip)
        self.tip.setVisible(bool(tip))
        self.tip_box.setVisible(bool(tip))

    def _render(self):
        title, text, tip = STEPS[self._index]
        self._set_text(title, text, tip)
        self.counter.setText(f"STEP {self._index + 1} OF {len(STEPS)}")
        self.progress.setValue(self._index + 1)
        self.back.setEnabled(self._index > 0)
        self.next.setText("Done" if self._index == len(STEPS) - 1 else "Next")
        self.adjustSize()

    # ------------------------------------------------------------ navigation
    def _next(self):
        if self._index >= len(STEPS) - 1:
            self.accept()
            return
        self._index += 1
        self._render()
        if self.parent() is not None:
            self._centre()

    def _back(self):
        if self._index <= 0:
            return
        self._index -= 1
        self._render()

    def current_index(self) -> int:
        return self._index

    def step_count(self) -> int:
        return len(STEPS)

    def keyPressEvent(self, event):  # noqa: N802 - Qt API
        key = event.key()
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_PageDown,
                   Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._next()
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Up, Qt.Key.Key_PageUp):
            self._back()
            event.accept()
            return
        super().keyPressEvent(event)

    def _centre(self):
        parent = self.parentWidget()
        if parent is None:
            return
        frame = parent.frameGeometry()
        self.adjustSize()
        self.move(frame.center() - self.rect().center())

    def showEvent(self, event: QShowEvent):  # noqa: N802 - Qt API
        super().showEvent(event)
        if self.parentWidget() is not None:
            self._centre()
