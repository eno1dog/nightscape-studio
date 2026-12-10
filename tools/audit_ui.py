"""Headless UI audit: layout pressure, tooltips and accessible names.

Run it after changing the interface:

    PYTHONPATH=. QT_QPA_PLATFORM=offscreen .venv/bin/python tools/audit_ui.py

It does not take screenshots or inspect rendered pixels.  Instead it walks the
live widget tree at the window's advertised minimum size and reports:

* interactive controls with no tooltip or accessible name,
* labels wider than their allocated box,
* widgets whose minimum size no longer fits the shell,
* horizontal scrollbars in the inspector.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Keep the first-run walkthrough from opening in the middle of a test sweep.
os.environ.setdefault("NIGHTSCAPE_TOUR", "0")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSlider,
    QSpinBox,
    QWidget,
)

from milkyway_stacker.ui.main_window import MainWindow
from milkyway_stacker.ui.theme import apply_theme

INTERACTIVE = (QAbstractButton, QComboBox, QSlider, QSpinBox, QLineEdit)


def descendants(root: QWidget):
    stack = [root]
    while stack:
        widget = stack.pop()
        yield widget
        stack.extend(widget.findChildren(
            QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly))


def control_text(widget: QWidget) -> str:
    text = getattr(widget, "text", None)
    if callable(text):
        try:
            return str(text())
        except TypeError:
            return ""
    return ""


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Nightscape Studio")
    apply_theme(app)
    window = MainWindow()
    width, height = 1080, 700
    window.resize(width, height)
    window.show()
    for _ in range(6):
        app.processEvents()

    missing_tip: list[tuple[str, str]] = []
    missing_name: list[tuple[str, str]] = []
    clipped: list[tuple[str, str, int, int]] = []
    overflow: list[tuple[str, str, int, int]] = []

    for widget in descendants(window):
        if not widget.isVisible():
            continue
        label = control_text(widget)[:40] or widget.objectName() or type(widget).__name__
        if isinstance(widget, INTERACTIVE):
            if not widget.toolTip():
                missing_tip.append((type(widget).__name__, label))
            if not widget.accessibleName():
                missing_name.append((type(widget).__name__, label))
        if isinstance(widget, QLabel) and widget.text() and not widget.wordWrap():
            needed = widget.sizeHint().width()
            if needed > widget.width() + 2 > 2:
                clipped.append((widget.objectName(), widget.text()[:48],
                                needed, widget.width()))
        if (widget.minimumSizeHint().width() > widget.width() + 40
                and widget.width() > 0 and not isinstance(widget, QScrollArea)):
            overflow.append((type(widget).__name__, widget.objectName(),
                             widget.minimumSizeHint().width(), widget.width()))

    print(f"window minimumSizeHint {window.minimumSizeHint().toTuple()} "
          f"at {width}x{height}")
    print(f"visible widgets {sum(1 for w in descendants(window) if w.isVisible())}")
    print(f"canvas {window.canvas.size().toTuple()}  "
          f"bars {window.canvas_bar.size().toTuple()}")

    def report(title: str, rows: list[tuple]) -> None:
        print(f"\n{title} ({len(rows)})")
        for row in rows[:30]:
            print("  ", row)
        if len(rows) > 30:
            print(f"   … {len(rows) - 30} more")

    report("missing tooltips", missing_tip)
    report("missing accessible names", missing_name)
    report("clipped labels", clipped)
    report("widgets larger than their box", overflow)

    print("\nscrolling inspectors")
    for area in window.findChildren(QScrollArea):
        h = area.horizontalScrollBar().isVisible()
        v = area.verticalScrollBar().isVisible()
        print(f"   {type(area).__name__:18} horizontal={'yes' if h else 'ok':3}"
              f" vertical={'yes' if v else 'ok':3} size={area.size().toTuple()}")

    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
