"""A printable, searchable-in-spirit list of every keyboard shortcut.

Menus show the command keys already; this dialog also covers the canvas and
inspector gestures that never appear in a menu.  Keeping the list in one place
means the Help menu, the README and the tests cannot drift apart.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .theme import BORDER, MUTED, PANEL, TEXT, TEXT_DIM
from .widgets import small_button


def native(sequence: str) -> str:
    """Render a Qt shortcut with the platform's own symbols (⌘ on macOS)."""
    return QKeySequence(sequence).toString(QKeySequence.SequenceFormat.NativeText)


def _shortcut_groups() -> list[tuple[str, list[tuple[str, str]]]]:
    return [
        ("Files", [
            (native("Ctrl+O"), "Add light frames"),
            (native("Ctrl+Shift+A"), "Add every light in a folder"),
            (native("Ctrl+Shift+R"), "Reopen the last session"),
            (native("Ctrl+S"), "Save the current recipe"),
            (native("Ctrl+Shift+O"), "Open a recipe"),
            (native("Ctrl+Shift+N"), "Combine narrowband masters"),
            (native("Ctrl+E"), "Export the finished image"),
        ]),
        ("Canvas", [
            ("Space", "Show the image before the develop edits"),
            ("F", "Fit the whole frame"),
            ("Z  or  1", "Show pixels at 100%"),
            ("+  /  −", "Zoom in and out"),
            ("Arrows", "Pan (hold Shift for fine steps)"),
            ("Scroll", "Zoom around the pointer"),
            ("Pinch", "Zoom on a trackpad"),
            ("Drag", "Pan the frame"),
            ("Double-click", "Recentre and fit the frame"),
            ("Esc", "Leave the crop, pick or streak tool"),
        ]),
        ("Develop", [
            ("J", "Clipping warning (red highlights, blue shadows)"),
            ("C", "Crop tool"),
            ("K", "Pick a neutral sky patch"),
            (native("Ctrl+Z"), "Undo the last develop change"),
            (native("Ctrl+Shift+Z"), "Redo"),
        ]),
        ("Workspace", [
            (native("Ctrl+2"), "Stack workspace"),
            (native("Ctrl+3"), "Develop workspace"),
            (native("Ctrl+0"), "Zoom to fit"),
            (native("Ctrl+1"), "Actual size"),
            (native("Ctrl+/"), "Show this list"),
            (native("Ctrl+Shift+T"), "Guided tour"),
        ]),
    ]


class ShortcutsDialog(QDialog):
    """Two-column cheat sheet grouped by where the keys apply."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        self.setModal(True)
        self.setMinimumSize(520, 560)
        self.resize(560, 640)
        self.setObjectName("shortcutsDialog")
        self.setStyleSheet(
            f"QDialog#shortcutsDialog {{ background: {PANEL}; }}"
            f"QLabel {{ color: {TEXT}; }}"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 16)
        outer.setSpacing(12)

        title = QLabel("Keyboard shortcuts")
        title.setObjectName("title")
        outer.addWidget(title)
        subtitle = QLabel(
            "The canvas keeps focus while you work, so these keys act on the "
            "image without touching a menu.")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        outer.addWidget(subtitle)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(0, 4, 0, 4)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(7)
        grid.setColumnStretch(1, 1)

        row = 0
        self.groups = _shortcut_groups()
        for group, items in self.groups:
            heading = QLabel(group.upper())
            heading.setObjectName("sectionTitle")
            grid.addWidget(heading, row, 0, 1, 2)
            row += 1
            for keys, action in items:
                key_label = QLabel(keys)
                key_label.setStyleSheet(
                    f"color: {TEXT_DIM}; font-size: 12px;"
                    f" border: 1px solid {BORDER}; border-radius: 5px;"
                    " padding: 1px 6px;")
                key_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                action_label = QLabel(action)
                action_label.setStyleSheet(
                    f"color: {MUTED}; font-size: 12px;")
                action_label.setWordWrap(True)
                grid.addWidget(key_label, row, 0)
                grid.addWidget(action_label, row, 1)
                row += 1
            row += 1

        grid.setRowStretch(row, 1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        footer = QHBoxLayout()
        note = QLabel("Menus list the same keys next to each command.")
        note.setObjectName("hint")
        footer.addWidget(note, 1)
        close = small_button("Close", "Close this list")
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        outer.addLayout(footer)

    def row_count(self) -> int:
        return sum(len(items) for _, items in self.groups)
