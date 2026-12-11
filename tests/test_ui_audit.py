"""Focused checks for the UI audit fixes.

Run with:  QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_ui_audit.py
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from milkyway_stacker.config import DevelopSettings, StackSettings
from milkyway_stacker.ui.canvas import ImageCanvas
from milkyway_stacker.ui.main_window import MainWindow
from milkyway_stacker.ui.stack_panel import StackPanel


class _DummyGallery:
    def __init__(self, paths):
        self._paths = list(paths)
        self.base = -1

    def paths(self):
        return list(self._paths)

    def set_base_index(self, index):
        self.base = int(index)


def _mouse(canvas, kind, x, y, button, buttons):
    local = QPointF(float(x), float(y))
    event = QMouseEvent(
        kind, local, canvas.mapToGlobal(local.toPoint()),
        button, buttons, Qt.KeyboardModifier.NoModifier)
    if kind == QEvent.Type.MouseButtonPress:
        canvas.mousePressEvent(event)
    elif kind == QEvent.Type.MouseMove:
        canvas.mouseMoveEvent(event)
    else:
        canvas.mouseReleaseEvent(event)


def test_crop_overlay_cleared(app):
    canvas = ImageCanvas()
    canvas.resize(400, 300)
    canvas.set_images(np.zeros((150, 200, 3), dtype=np.uint8))
    canvas._crop = [0.1, 0.1, 0.9, 0.9]
    canvas.set_images(np.zeros((120, 160, 3), dtype=np.uint8))
    assert canvas._crop is None, "set_images must clear the stale crop overlay"
    canvas.close()
    print("crop overlay cleared ok")


def test_right_drag_is_gesture_local(app):
    canvas = ImageCanvas()
    canvas.resize(400, 300)
    canvas.set_images(np.zeros((150, 200, 3), dtype=np.uint8))
    canvas.set_paint_mode("streak", 20)

    _mouse(canvas, QEvent.Type.MouseButtonPress, 200, 150,
           Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
    _mouse(canvas, QEvent.Type.MouseMove, 210, 150,
           Qt.MouseButton.NoButton, Qt.MouseButton.RightButton)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, 210, 150,
           Qt.MouseButton.RightButton, Qt.MouseButton.NoButton)
    assert canvas.paint_mode() == "streak", "right-drag must not change the tool"
    assert not canvas.has_strokes()

    _mouse(canvas, QEvent.Type.MouseButtonPress, 190, 140,
           Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
    _mouse(canvas, QEvent.Type.MouseMove, 196, 146,
           Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, 196, 146,
           Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
    assert canvas.has_strokes(), "left-drag still paints after a right-drag"
    canvas.close()
    print("right-drag gesture ok")


def test_timelapse_disables_inert_controls(app):
    panel = StackPanel(StackSettings(timelapse=True))
    for widget in (panel.lp, panel.hdr, panel.auto_brightness,
                   panel.enhance_stars, panel.merge_pixels,
                   panel.frame_weight, panel.auto_streaks, panel.local_norm,
                   panel.color):
        assert not widget.isEnabled(), f"{widget} should be inert in a time-lapse"
    for widget in (panel.format, panel.tl_frames, panel.tl_sky,
                   panel.tl_video):
        assert widget.isEnabled(), f"{widget} still belongs to a time-lapse"
    assert not panel.tl_note.isHidden(), "the time-lapse note should be shown"
    panel.timelapse.setChecked(False)
    for widget in (panel.lp, panel.hdr, panel.auto_brightness,
                   panel.enhance_stars, panel.merge_pixels,
                   panel.frame_weight, panel.auto_streaks, panel.local_norm,
                   panel.color):
        assert widget.isEnabled(), f"{widget} should re-enable when off"
    panel.close()

    # The per-frame median cannot tell a satellite from a moving star, so the
    # control is inert for trails, and align-only writes no stack.
    trails = StackPanel(StackSettings(mode="trails", method="select"))
    assert not trails.auto_streaks.isEnabled()
    assert not trails.local_norm.isEnabled()
    trails.close()
    align = StackPanel(StackSettings(method="align_only"))
    assert not align.auto_streaks.isEnabled()
    assert not align.local_norm.isEnabled()
    align.close()
    print("timelapse gating ok")


def test_gap_length_bounds_match_engine(app):
    """The slider must not offer values the engine silently clamps away."""
    panel = StackPanel(StackSettings())
    assert panel.gap_length.maximum == 101.0, panel.gap_length.maximum
    assert panel.gap_length._default == 21.0, panel.gap_length._default
    panel.gap_length.set_value(201)
    assert panel.collect().gap_length <= 101
    panel.close()

    assert not any(
        "Gap length" in problem
        for problem in StackSettings(gap_length=101).validate())
    assert any(
        "3 and 101" in problem
        for problem in StackSettings(gap_length=150).validate())
    print("gap length bounds ok")


def test_base_resolves_by_path(app):
    messages = []
    gallery = _DummyGallery(["/tmp/frame-a.tif", "/tmp/frame-b.tif",
                             "/tmp/frame-c.tif"])
    window = SimpleNamespace(gallery=gallery, log=messages.append)
    window._same_file = MainWindow._same_file

    MainWindow._apply_base_path(window, "/tmp/frame-c.tif", 0, "Session")
    assert gallery.base == 2, "the saved path wins over the saved position"
    assert any("resolved by name" in line for line in messages)

    messages.clear()
    MainWindow._apply_base_path(window, "/tmp/missing.tif", 1, "Session")
    assert gallery.base == 1, "a missing path falls back to the index"
    assert any("no longer in the frame list" in line for line in messages)
    print("base frame path ok")


def test_auto_streak_toggle_round_trips(app):
    """The checkbox must reach settings and never leak into a refused mode."""
    panel = StackPanel(StackSettings())
    assert panel.collect().auto_streaks is False
    panel.auto_streaks.setChecked(True)
    assert panel.collect().auto_streaks is True

    panel.set_settings(StackSettings(auto_streaks=True))
    assert panel.auto_streaks.isChecked(), "a saved recipe did not restore it"

    panel.mode.set_key("trails")
    assert panel.collect().auto_streaks is False, "trails must drop the setting"

    panel.set_settings(StackSettings(auto_streaks=True))
    panel.method.set_key("align_only")
    assert panel.collect().auto_streaks is False, "align only drops the setting"
    panel.close()
    print("auto satellite toggle ok")


def test_local_norm_toggle_round_trips(app):
    """The sky-background checkbox must reach settings and respect gating."""
    panel = StackPanel(StackSettings())
    assert panel.collect().local_norm is False
    panel.local_norm.setChecked(True)
    assert panel.collect().local_norm is True

    panel.set_settings(StackSettings(local_norm=True))
    assert panel.local_norm.isChecked(), "a saved recipe did not restore it"

    panel.mode.set_key("trails")
    assert panel.collect().local_norm is False, "trails must drop the setting"

    panel.set_settings(StackSettings(local_norm=True))
    panel.method.set_key("align_only")
    assert panel.collect().local_norm is False, "align only drops the setting"

    panel.set_settings(StackSettings(local_norm=True))
    panel.timelapse.setChecked(True)
    assert panel.collect().local_norm is False, "a time-lapse drops the setting"
    panel.close()
    print("local background toggle ok")


def test_display_to_source_uses_source_pixels(app):
    """The loupe/picker must address full-resolution pixels, not the proxy."""
    adj = DevelopSettings()
    panel = SimpleNamespace(collect=lambda: adj)
    window = SimpleNamespace(
        _dev_linear=np.zeros((1500, 2000, 3), np.float32),
        develop_panel=panel,
    )
    window._display_frame_rect = MainWindow._display_frame_rect.__get__(window)
    x, y = MainWindow._display_to_source(window, 0.5, 0.5)
    assert abs(x - 1000) <= 2 and abs(y - 750) <= 2, (
        f"centre mapped to {x},{y} instead of 1000,750")

    # A crop of the right half must offset the same pointer into that half.
    adj.crop = [0.5, 0.5, 1.0, 1.0]
    x, y = MainWindow._display_to_source(window, 0.0, 0.0)
    assert abs(x - 1000) <= 2 and abs(y - 750) <= 2, (
        f"cropped top-left mapped to {x},{y} instead of 1000,750")
    print("display to source ok")


def main():
    app = QApplication.instance() or QApplication([])
    test_crop_overlay_cleared(app)
    test_right_drag_is_gesture_local(app)
    test_timelapse_disables_inert_controls(app)
    test_gap_length_bounds_match_engine(app)
    test_base_resolves_by_path(app)
    test_auto_streak_toggle_round_trips(app)
    test_local_norm_toggle_round_trips(app)
    test_display_to_source_uses_source_pixels(app)
    print("\nALL UI AUDIT TESTS PASSED")


if __name__ == "__main__":
    main()
