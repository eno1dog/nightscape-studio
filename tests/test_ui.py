"""Offscreen GUI tests for Nightscape Studio.

Run with:  QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_ui.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Keep the first-run walkthrough from opening in the middle of a test sweep.
os.environ.setdefault("NIGHTSCAPE_TOUR", "0")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tifffile
from PIL import Image

from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QScrollArea

import milkyway_stacker.ui.main_window as mw
from milkyway_stacker.config import ExportSettings
from milkyway_stacker.mask import SkyMask
from milkyway_stacker.recipe import Recipe, RecipeError
from milkyway_stacker.ui.canvas import ImageCanvas, clipping_overlay
from milkyway_stacker.ui.help import help_visible
from milkyway_stacker.ui.main_window import MainWindow, format_eta
from milkyway_stacker.ui.mask_editor import MaskEditorDialog
from milkyway_stacker.ui.shortcuts import ShortcutsDialog
from milkyway_stacker.ui.theme import apply_theme
from tests.test_pipeline import make_dataset


def pick(field, key: str):
    """Choose a combo option the way a user does (emits changed)."""
    field.combo.setCurrentIndex(field.combo.findData(key))


def choose(segment, key: str):
    segment._buttons[key].click()


def spin(app, seconds: float = 0.05):
    deadline = time.time() + seconds
    while time.time() < deadline:
        app.processEvents()


def wait_for_worker(app, window, timeout=300.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if window._worker is None:
            return True
        time.sleep(0.02)
    return False


def wait_for_task(app, window, timeout=300.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if window._task is None:
            return True
        time.sleep(0.02)
    return False


class FakeExportDialog:
    """Stand-in for the modal Export dialog used by the window."""

    last_settings: ExportSettings | None = None

    def __init__(self, settings, default_path, parent=None):
        self._settings = ExportSettings(**settings.to_dict())
        self._path = default_path
        FakeExportDialog.last_settings = self._settings

    def exec(self):
        return QDialog.DialogCode.Accepted

    def settings(self):
        return self._settings

    def path(self):
        return self._path


def export_with(window, app, settings: ExportSettings, path: str) -> bool:
    old_dialog = mw.ExportDialog

    def factory(_settings, _default_path, _parent=None, **_kwargs):
        dialog = FakeExportDialog(_settings, path)
        dialog._settings = settings
        return dialog

    mw.ExportDialog = factory
    try:
        window._export()
        return wait_for_task(app, window)
    finally:
        mw.ExportDialog = old_dialog


def main():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)

    with tempfile.TemporaryDirectory() as root:
        paths, darks, flats = make_dataset(root)
        window = MainWindow()
        window.show()
        spin(app, 0.1)

        # ------------------------------------------------------------- gallery
        window.gallery.add_paths(paths)
        window.dark_panel.add_paths(darks)
        window.flat_panel.add_paths(flats)
        spin(app)
        assert window.gallery.count() == 6
        # With no explicit base, the middle frame is both used and marked.
        assert window.gallery.base_path() is None
        assert window.gallery._items[paths[3]].text().startswith("★ ")
        assert window.dark_panel.count() == 4
        assert window.flat_panel.count() == 3
        assert window.bias_panel.count() == 0
        # duplicates are ignored
        window.gallery.add_paths(paths[:2])
        assert window.gallery.count() == 6
        window.gallery.set_base_index(3)
        assert window._base_index() == 3
        window.gallery.set_base_index(-1)
        assert window._base_index() < 0
        # Quality badges are keyed by path and survive a re-render.
        window.gallery.set_badges([
            {"index": 0, "stars": 214, "noise": 0.0063, "status": "used"},
            {"index": 1, "stars": 0, "noise": 0.0041, "status": "skipped"},
        ])
        assert "★ 214" in window.gallery._badges[paths[0]][0]
        assert window.gallery._badges[paths[1]][1] is True  # warned
        window.gallery.clear_badges()
        assert not window.gallery._badges
        # Remove only lights up once a frame is selected.
        window.gallery.list.clearSelection()
        assert not window.gallery.remove_button.isEnabled()
        window.gallery.list.setCurrentRow(0)
        assert window.gallery.remove_button.isEnabled()
        window.gallery.list.clearSelection()
        assert not window.gallery.remove_button.isEnabled()
        window.dark_panel.list.clearSelection()
        assert not window.dark_panel.remove_btn.isEnabled()
        window.dark_panel.list.setCurrentRow(0)
        assert window.dark_panel.remove_btn.isEnabled()
        window.dark_panel.list.clearSelection()
        assert not window.dark_panel.remove_btn.isEnabled()
        # Sorting reorders the list but keeps the chosen alignment base.
        window.gallery.set_paths(list(reversed(paths)), base_index=2)
        base_path = window.gallery.base_path()
        window.gallery.sort_by_name()
        assert window.gallery.base_path() == base_path
        assert window.gallery.paths() == sorted(
            paths, key=lambda p: os.path.basename(p).lower())
        window.gallery.set_base_index(-1)
        # A file drop routes through the same add path as the ＋ Add button.
        window.gallery.set_paths(paths[1:])
        window.gallery.list.files_dropped.emit([paths[0]])
        spin(app, 0.2)
        assert window.gallery.count() == len(paths)
        assert window.gallery.paths() == paths[1:] + [paths[0]]
        window.gallery.set_paths(paths)
        spin(app, 0.1)
        print("gallery ok")

        # ------------------------------------------------------- stack options
        panel = window.stack_panel
        assert window.stack_settings.mode == "milky"
        assert window.stack_settings.method == "freeze"
        pick(panel.method, "freeze")
        assert window.stack_panel.collect().method == "freeze"
        pick(panel.distortion, "complex")
        assert window.stack_panel.collect().distortion == "complex"
        pick(panel.lp, "uneven")
        panel.lp_strength.set_value(60)
        assert abs(window.stack_panel.collect().light_pollution_strength - 0.6) < 1e-6
        panel.enhance_stars.setChecked(True)
        panel.enhance_amount.set_value(35)
        assert round(window.stack_panel.collect().enhance_strength, 2) == 0.35

        # time-lapse options round-trip and reveal their sub-controls
        panel.timelapse.setChecked(True)
        spin(app)
        assert panel.tl_frames.isEnabled()
        assert panel.tl_sky.isEnabled()
        pick(panel.tl_sky, "fixed")
        panel.tl_video.setChecked(False)
        panel.tl_fps.setValue(30)
        spin(app)
        assert not panel.tl_fps.isEnabled()
        collected = window.stack_panel.collect()
        assert collected.timelapse is True
        assert collected.timelapse_sky == "fixed"
        assert collected.timelapse_video is False
        assert collected.timelapse_fps == 30
        panel.tl_video.setChecked(True)
        spin(app)
        assert panel.tl_fps.isEnabled()
        panel.timelapse.setChecked(False)
        spin(app)
        assert not panel.tl_sky.isEnabled()
        assert not panel.tl_video.isEnabled()
        assert not panel.tl_fps.isEnabled()

        # align-only disables enhancement controls
        pick(panel.method, "align_only")
        spin(app)
        assert not panel.auto_brightness.isEnabled()
        assert not panel.enhance_stars.isEnabled()
        assert not panel.timelapse.isEnabled()

        # trails hide the star-stack controls and show trail controls
        choose(panel.mode, "trails")
        spin(app)
        assert window.stack_panel.collect().mode == "trails"
        assert window.stack_panel.collect().method == "select"
        assert panel.method.isVisible() is False
        assert panel.lp.isVisible() is False
        assert panel.trail_blend.isVisible()
        assert window.brush_button.isVisible()
        assert window.brush_button.isEnabled()
        panel.gap_fill.setChecked(True)
        assert panel.gap_sensitivity.isEnabled()

        choose(panel.mode, "stars")
        spin(app)
        assert panel.method.isEnabled()
        assert panel.lp.isEnabled()
        assert panel.auto_brightness.isEnabled()
        print("stack panel ok")

        # --------------------------------------------------------- mask editor
        window._load_base_preview(force=True)
        image = window._base_preview_display()
        assert image is not None and image.dtype == np.uint8
        dialog = MaskEditorDialog(image, SkyMask())
        dialog.radio_boundary.setChecked(True)
        dialog.line_slider.setValue(72)
        dialog.grad_slider.setValue(9)
        gradient = dialog.mask()
        assert gradient.kind == "gradient"
        assert abs(gradient.line - 0.72) < 0.011
        assert abs(gradient.gradient - 0.09) < 0.011

        dialog.radio_brush.setChecked(True)
        dialog.size_slider.setValue(32)
        h, w = dialog.canvas.img_h, dialog.canvas.img_w
        dialog.canvas._paint_circle(w * 0.5, h * 0.5, False)
        brush = dialog.mask()
        assert brush.kind == "irregular"
        assert brush.small.shape == (h, w)
        assert brush.small.min() == 0 and brush.small.max() == 255
        assert 0.9 < float((brush.small > 127).mean()) < 1.0
        dialog.canvas._paint_circle(w * 0.5, h * 0.5, True)
        restored = dialog.mask()
        assert float((restored.small > 127).mean()) > 0.999
        dialog.close()
        window.mask = brush
        window._refresh_hints()
        assert window.stack_panel.mask_label.text() == brush.label()
        print("mask editor ok")

        # ------------------------------------------------------------- preview
        assert window.canvas.has_image() is False or window._result is None
        window._start(preview=True)
        assert window._worker is not None
        assert window.cancel_button.isVisible()
        assert not window.stack_button.isEnabled()
        assert wait_for_worker(app, window), "preview timed out"
        assert window.canvas.has_image()
        assert window.cancel_button.isVisible() is False
        assert window.progress.value() == 1000
        assert window._result is not None
        assert window._result.output_paths == []
        assert window._result.image is not None
        assert window._result.stats.get("preview") is True
        print("preview ok:", window.status_label.text())

        # --------------------------------------------------------- full stack
        # Keep the run fast and deterministic for the UI test.
        pick(panel.lp, "off")
        window.stack_panel.auto_brightness.setChecked(True)
        window._start(preview=False)
        assert wait_for_worker(app, window), "full stack timed out"
        assert window._result is not None
        assert window._result.output_paths == []
        assert window._result.image is not None
        assert window._result.stats.get("preview") is False
        assert window._result.image.shape == (600, 800, 3)
        assert window._workspace == "develop"
        assert window.develop_panel.isEnabled()
        assert window._dev_linear is not None
        # Develop starts from the un-enhanced stack; if the stack was
        # brightened, re-stretching the brightened copy doubles the noise.
        assert window._result.linear_image is not None
        assert (window._result.linear_image.shape
                == window._result.image.shape)
        assert np.allclose(float(window._dev_linear.mean()),
                           float(window._result.linear_image.mean()),
                           rtol=1e-3, atol=1e-5)
        assert window._history and window._history_index == 0
        assert window.canvas.has_image()
        # With only the original step, neither Edit-menu history entry applies.
        assert not window.undo_action.isEnabled()
        assert not window.redo_action.isEnabled()
        print("full stack ok:", window._result.image.shape)

        # -------------------------------------------------------- frame report
        from milkyway_stacker.ui.frame_report import (
            FrameReportDialog, summarize_rows)
        rows = window._result.stats.get("frames")
        assert rows and len(rows) == window.gallery.count(), rows
        assert window.report_button.isEnabled()
        assert {"noise", "weight", "status", "reason"} <= set(rows[0])
        dialog = FrameReportDialog(rows)
        values = dialog.row_values()
        assert len(values) == len(rows) and len(values[0]) == 9
        first = next(row for row in values if row[0] == "1")
        assert first[7] == "used", first
        assert "Sky σ" in [dialog.table.horizontalHeaderItem(i).text()
                           for i in range(9)]
        text = dialog.table_text()
        assert text.splitlines()[0].startswith("#\tFrame\t")
        assert len(text.splitlines()) == len(rows) + 1
        report_path = os.path.join(root, "frame_report.csv")
        dialog.save_csv(report_path)
        with open(report_path, encoding="utf-8") as handle:
            assert handle.readline().startswith("#,Frame,")
        # The filter narrows both the table and what copy/save exports.  Use a
        # synthetic set so this always executes, even when the demo stack
        # happens to use every frame.
        sample = [
            {"index": i, "name": f"frame_{i + 1:03d}.tif", "stars": 100,
             "brightness": 1.0, "noise": 0.01, "weight": 1.0, "rms": 0.2,
             "status": "skipped" if i == 1 else "used", "reason": ""}
            for i in range(3)
        ]
        filtered = FrameReportDialog(sample)
        filtered.skipped_only.setChecked(True)
        assert len(filtered.row_values()) == 1
        assert filtered.row_values()[0][7] == "skipped"
        filtered.skipped_only.setChecked(False)
        assert len(filtered.row_values()) == 3
        filtered.filter_edit.setText("frame_002")
        assert filtered.filter_edit.text()
        assert len(filtered.row_values()) == 1
        assert "frame_002" in " ".join(filtered.row_values()[0])
        assert "showing" in filtered.summary.text()
        filtered.filter_edit.clear()
        assert len(filtered.row_values()) == 3
        filtered.close()
        dialog.close()
        summary = summarize_rows([
            {"status": "used", "weight": 0.5},
            {"status": "used", "weight": 1.5},
            {"status": "skipped", "weight": 0.0},
        ])
        assert "3 frame(s)" in summary and "2 used" in summary
        assert "1 skipped" in summary and "weighted" in summary
        print("frame report ok:", summary)

        # ------------------------------------------------- combine dialog
        from milkyway_stacker.ui.combine_dialog import CombineDialog
        combine = CombineDialog(window)
        assert combine.settings()["palette"] == "hoo"
        assert set(combine.rows) == {"ha", "o3", "sii"}
        combine.palette.setCurrentIndex(combine.palette.findData("sho"))
        assert combine.settings()["palette"] == "sho"
        combine.rows["ha"].set_path("/tmp/ha.tif")
        assert combine.settings()["paths"]["ha"] == "/tmp/ha.tif"
        combine.close()
        print("combine dialog ok")

        # ------------------------------------------------------------ develop
        before = window.develop_panel.collect().adjustments("whole").exposure
        exposure = window.develop_panel._sliders["exposure"]
        exposure.slider.setValue(exposure._to_slider(2.0))
        spin(app, 0.35)
        after = window.develop_panel.collect().adjustments("whole").exposure
        assert abs(after - 2.0) < 0.051 and before != after
        assert abs(window.develop_settings.adjustments("whole").exposure - 2.0) < 0.051
        assert window.develop_panel.histogram._data
        assert window.undo_action.isEnabled()
        window._undo_develop()
        assert abs(window.develop_panel.collect().adjustments("whole").exposure - 2.0) >= 0.051
        assert not window.undo_action.isEnabled()
        assert window.redo_action.isEnabled()
        window._redo_develop()
        assert abs(window.develop_panel.collect().adjustments("whole").exposure - 2.0) < 0.051
        assert window.undo_action.isEnabled()
        assert not window.redo_action.isEnabled()

        # Temperature/tint must round-trip exactly; the read used to double it.
        panel = window.develop_panel
        adj = panel.develop.adjustments("whole")
        panel._set_wb(adj, 40.0, 0.0)
        panel._refresh_temp_tint(adj)
        assert abs(panel.temp_slider.value() - 40.0) < 0.6, (
            f"temperature round-trip read {panel.temp_slider.value():.1f}")
        panel._set_wb(adj, 40.0, 30.0)
        panel._refresh_temp_tint(adj)
        assert abs(panel.temp_slider.value() - 40.0) < 0.6
        assert abs(panel.tint_slider.value() - 30.0) < 0.6, (
            f"tint round-trip read {panel.tint_slider.value():.1f}")
        panel._set_wb(adj, 0.0, 0.0)
        panel._refresh_temp_tint(adj)
        spin(app, 0.1)

        # The history picker is a clickable, named list of steps.
        assert window.history_picker.count() == len(window._history)
        assert window.history_picker.itemText(0).startswith("1 · Original")
        assert "Exposure" in window.history_picker.itemText(
            window.history_picker.count() - 1)
        last = window.history_picker.count() - 1
        window._jump_history(0)
        spin(app, 0.2)
        assert window._history_index == 0
        screen = window.develop_panel.collect().adjustments("whole").exposure
        assert abs(screen) < 0.051
        window.history_picker.setCurrentIndex(last)
        window._jump_history(last)
        spin(app, 0.3)
        assert window._history_index == last
        assert abs(window.develop_panel.collect().adjustments("whole").exposure
                   - 2.0) < 0.051

        choose(window.compare, "split")
        spin(app)
        assert window.canvas.compare_mode() == "split"
        choose(window.compare, "off")
        spin(app)
        assert window.canvas.compare_mode() == "off"

        window.overlay_button.setChecked(True)
        window._update_overlay()
        assert window.canvas.show_overlay()
        window.overlay_button.setChecked(False)
        window._update_overlay()
        assert window.canvas.show_overlay() is False

        window._neutralize_sky()
        spin(app, 0.25)
        window._reset_develop()
        spin(app, 0.25)

        # Copy/paste the develop recipe as JSON, then a full-resolution loupe.
        exposure.slider.setValue(exposure._to_slider(1.7))
        spin(app, 0.3)
        window._copy_develop_settings()
        clipboard = app.clipboard().text()
        assert clipboard.lstrip().startswith("{") and "exposure" in clipboard
        window._reset_develop()
        spin(app, 0.25)
        assert abs(window.develop_panel.collect().adjustments("whole").exposure) < 0.01
        window._paste_develop_settings()
        spin(app, 0.3)
        assert abs(window.develop_panel.collect().adjustments("whole").exposure - 1.7) < 0.06

        window.detail_button.setChecked(True)
        spin(app, 0.4)
        assert window._detail_on and window.canvas.has_image()
        assert "1:1 detail" in window.canvas.detail_text()
        window.detail_button.setChecked(False)
        spin(app, 0.3)
        assert not window._detail_on
        print("develop ok")

        # ------------------------------------------------------- recipe io
        recipe = Recipe(
            star_paths=window.gallery.paths(),
            dark_paths=window.dark_panel.paths(),
            flat_paths=window.flat_panel.paths(),
            bias_paths=window.bias_panel.paths(),
            base_index=2,
            mask=window.mask,
            stack=window.stack_panel.collect(),
            develop=window.develop_panel.collect(),
            export=window.export_settings,
        )
        recipe_path = os.path.join(root, "session.nsp")
        saved = recipe.save(recipe_path)
        assert saved.endswith(".nsp") and os.path.isfile(saved)
        loaded = Recipe.load(saved)
        assert loaded.base_index == 2
        assert loaded.mask.kind == "irregular"
        assert loaded.stack.mode == recipe.stack.mode
        assert loaded.develop.part in ("whole", "sky", "foreground")
        legacy = os.path.join(root, "legacy.mws.json")
        payload = loaded.to_dict()
        payload.pop("stack")
        payload["settings"] = recipe.stack.to_dict()
        payload["version"] = 1
        import json
        with open(legacy, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        legacy_recipe = Recipe.load(legacy)
        assert legacy_recipe.stack.method == recipe.stack.method
        try:
            Recipe.from_dict({"star_paths": [], "version": 2, "stack": "bad"})
        except RecipeError:
            pass
        else:
            raise AssertionError("a bad recipe was accepted")
        # A missing bias frame must be reported like a missing light/dark/flat.
        lonely = Recipe(star_paths=[], bias_paths=["/nonexistent/bias.tif"])
        assert lonely.missing_files() == ["/nonexistent/bias.tif"]
        assert "bias" in lonely.describe()
        # An asymmetric rejection setting survives load/save until the slider
        # is actually moved.
        asym = window.stack_panel.collect()
        asym.reject_low, asym.reject_high = 4.0, 3.0
        window.stack_panel.set_settings(asym)
        kept = window.stack_panel.collect()
        assert (kept.reject_low, kept.reject_high) == (4.0, 3.0), kept
        window.stack_panel.sigma.set_value(2.5)
        moved = window.stack_panel.collect()
        assert (moved.reject_low, moved.reject_high) == (2.5, 2.5), moved
        print("recipe ok")

        # -------------------------------------------------------- export image
        image_path = os.path.join(root, "exported.png")
        settings = ExportSettings(kind="image", format="png", resize=100,
                                  apply_develop=True)
        assert export_with(window, app, settings, image_path)
        assert os.path.isfile(image_path)
        with Image.open(image_path) as im:
            assert im.size == (800, 600)
        print("export image ok")

        # ------------------------------------------------ export size estimate
        from milkyway_stacker.ui.export_dialog import ExportDialog
        dialog = ExportDialog(ExportSettings(kind="image", format="tiff"),
                              os.path.join(root, "save.tif"), window,
                              source_size=(800, 600), frame_count=2)
        estimate = dialog.estimate.text()
        assert "800 × 600" in estimate and "≈" in estimate, estimate
        # Quality means nothing to 16-bit TIFF, so it stays out of the way.
        assert not dialog.quality.isVisibleTo(dialog)
        # A format change retargets the suggested destination immediately.
        dialog.format.combo.setCurrentIndex(
            dialog.format.combo.findData("jpeg"))
        spin(app)
        assert dialog.estimate.text() != estimate, dialog.estimate.text()
        assert dialog.quality.isVisibleTo(dialog)
        assert dialog.path().endswith(".jpg"), dialog.path()
        dialog.kind._buttons["sequence"].click()
        spin(app)
        assert "2 frames" in dialog.estimate.text(), dialog.estimate.text()
        # A JPEG sequence still uses quality; a TIFF one does not.
        assert dialog.quality.isVisibleTo(dialog)
        dialog.format.combo.setCurrentIndex(
            dialog.format.combo.findData("tiff"))
        spin(app)
        assert not dialog.quality.isVisibleTo(dialog)
        dialog.format.combo.setCurrentIndex(
            dialog.format.combo.findData("jpeg"))
        spin(app)
        assert dialog.quality.isVisibleTo(dialog)
        dialog.kind._buttons["video"].click()
        spin(app)
        assert dialog.quality.isVisibleTo(dialog)
        assert "video" in dialog.estimate.text(), dialog.estimate.text()
        dialog.apply_develop.setChecked(True)
        spin(app)
        assert "baked in" in dialog.note.text(), dialog.note.text()
        dialog.apply_develop.setChecked(False)
        spin(app)
        assert "baked in" not in dialog.note.text(), dialog.note.text()
        dialog.kind._buttons["sequence"].click()
        spin(app)
        dialog.resize_field.set_value(50, emit=True)
        spin(app)
        assert "400 × 300" in dialog.estimate.text(), dialog.estimate.text()
        dialog.close()
        print("export estimate ok")

        # ----------------------------------------------------- export sequence
        window.gallery.set_paths(paths[:2])
        spin(app)
        sequence_dir = os.path.join(root, "sequence")
        settings = ExportSettings(kind="sequence", format="jpeg", quality=90,
                                  apply_develop=True)
        assert export_with(window, app, settings, sequence_dir)
        files = sorted(f for f in os.listdir(sequence_dir)
                       if f.lower().endswith(".jpg"))
        assert len(files) == 2, files
        print("export sequence ok")

        # ------------------------------------------------------ PNG via gallery
        window.gallery.set_paths(paths)
        spin(app)
        png_path = os.path.join(root, "ui_input.png")
        Image.fromarray(
            (tifffile.imread(paths[0]) / 257).astype(np.uint8)).save(png_path)
        window.gallery.set_paths([png_path])
        spin(app)
        assert window.gallery.count() == 1
        assert window.gallery.paths() == [png_path]
        window._start(preview=True)
        assert wait_for_worker(app, window), "PNG preview timed out"
        assert window.canvas.has_image()
        print("png via gallery ok")

        # -------------------------------------------------------- trails flow
        window._show_workspace("stack")
        window.gallery.set_paths(paths)
        spin(app)
        window.mask = SkyMask()
        panel = window.stack_panel
        choose(panel.mode, "trails")
        panel.trail_align.setChecked(False)
        panel.gap_fill.setChecked(True)
        panel.gap_auto.setChecked(True)
        panel.auto_segment.setChecked(True)
        spin(app)
        assert panel.trail_blend.isVisible()
        window._start(preview=True)
        assert wait_for_worker(app, window), "trails preview timed out"
        assert window._result is not None
        assert window._result.sky_alpha is not None
        stack_stats = window._result.stats.get("stack", {})
        assert stack_stats.get("blend") == panel.collect().trail_blend
        assert "gap_length" in stack_stats
        assert window._result.stats.get("preview") is True
        print("trails preview ok:", stack_stats.get("blend"),
              "gap", stack_stats.get("gap_length"))

        # --------------------------------------------------------- hint rules
        from milkyway_stacker.ui.hints import collect_hints

        develop = collect_hints(
            window.stack_settings, 10, 0, 0, window.mask, "", "develop",
            has_result=True, skipped=3, total=10)
        assert any("3 of 10" in h.text for h in develop), [h.text for h in develop]
        develop = collect_hints(
            window.stack_settings, 10, 0, 0, window.mask, "", "develop",
            has_result=True, sky_fraction=0.001)
        assert any("almost no sky" in h.text for h in develop), (
            [h.text for h in develop])
        develop = collect_hints(
            window.stack_settings, 10, 0, 0, window.mask, "", "develop",
            has_result=True, sky_fraction=0.7)
        assert not any("almost no sky" in h.text for h in develop)
        print("hint rules ok")

        # ------------------------------------------------- preset follows mode
        window.stack_settings.mode = "milky"
        window._dev_user_edited = False
        window._auto_preset_for_mode()
        assert window.develop_settings.preset == "Milky Way"
        window.stack_settings.mode = "stars"
        window._dev_user_edited = False
        window._auto_preset_for_mode()
        assert window.develop_settings.preset == "Deep Sky", (
            window.develop_settings.preset)
        window.stack_settings.mode = "trails"
        window._dev_user_edited = False
        window._auto_preset_for_mode()
        assert window.develop_settings.preset == "Star Trails", (
            window.develop_settings.preset)
        window.develop_panel.apply_preset("Deep Sky")
        window.stack_settings.mode = "stars"
        window._auto_preset_for_mode()
        assert window.develop_settings.preset == "Deep Sky"
        window.stack_settings.mode = "stars"
        print("preset follows mode ok")

        # ------------------------------------------------- crop frame mapping
        # The proxy can be 1500 px while the render is capped at 1400, so a
        # crop dragged on the preview must be normalised against the rendered
        # frame, not the proxy.  With rotation on, that difference shifts and
        # shrinks the stored rectangle.
        from milkyway_stacker.develop import _largest_inside_rect

        window._dev_linear = np.zeros((960, 1500, 3), np.float32)
        window.develop_panel.develop.rotation = 10.0
        window.develop_panel.set_crop(None)
        crop = window._crop_to_frame([0.25, 0.25, 0.75, 0.75])
        rw, rh = 1400, int(round(960 * 1400.0 / 1500.0))
        keep_w, keep_h = _largest_inside_rect(rw, rh, 10.0)
        keep_w = int(max(1, min(rw, round(keep_w))))
        keep_h = int(max(1, min(rh, round(keep_h))))
        rx0 = (rw - keep_w) // 2
        ry0 = (rh - keep_h) // 2
        nx0, nx1 = rx0 / rw, (rx0 + keep_w) / rw
        ny0, ny1 = ry0 / rh, (ry0 + keep_h) / rh
        assert abs(crop[0] - (nx0 + 0.25 * (nx1 - nx0))) < 1e-6, crop
        assert abs(crop[1] - (ny0 + 0.25 * (ny1 - ny0))) < 1e-6, crop
        assert abs((crop[2] - crop[0]) - 0.5 * (nx1 - nx0)) < 1e-6, crop
        assert abs((crop[3] - crop[1]) - 0.5 * (ny1 - ny0)) < 1e-6, crop
        window._dev_linear = None
        window._render_timer.stop()
        window.develop_panel.develop.rotation = 0.0
        window.develop_panel.set_crop(None)
        window._render_timer.stop()
        print("crop frame mapping ok")

        # ----------------------------------------------------- shell polish
        window.resize(1080, 700)
        spin(app, 0.15)
        # The advertised minimum window must actually fit its own content.
        assert window.minimumSizeHint().width() <= 1080, \
            window.minimumSizeHint().toTuple()
        assert window.canvas.width() >= 320, window.canvas.size().toTuple()
        # In the Stack workspace the narrow bar folds After/Split/Before into
        # the single Before toggle, but it must still be there rather than
        # silently vanishing.
        window._show_workspace("stack")
        spin(app, 0.2)
        assert window.compare_compact.isVisible()
        assert not window.compare.isVisible()
        assert (window.canvas_bar.minimumSizeHint().width()
                <= window.canvas_bar.width())
        window.compare_compact.setChecked(True)
        spin(app)
        assert window.canvas.compare_mode() == "toggle"
        window.compare_compact.setChecked(False)
        spin(app)
        assert window.canvas.compare_mode() == "off"
        window._show_workspace("develop")
        spin(app, 0.2)
        window.resize(1420, 900)
        spin(app)
        assert format_eta(45) == "~45s left"
        assert format_eta(125) == "~2:05 left"
        assert format_eta(3725) == "~1:02:05 left"
        assert format_eta(-1) == "" and format_eta(float("nan")) == ""
        print("responsive shell ok")

        # ---------------------------------------------------- dock and toolbar
        # The single commit dock must always carry a useful sentence when a
        # job is not running, and the toolbar must live inside the image shell.
        window._show_workspace("stack")
        spin(app, 0.15)
        assert window.status_label.text(), "idle dock is blank"
        assert window.status_label.text() == window._idle_status_text(), \
            window.status_label.text()

        ancestors = set()
        parent = window.detail_button.parent()
        while parent is not None:
            ancestors.add(parent.objectName())
            parent = parent.parent()
        assert "canvasShell" in ancestors, ancestors

        # The log drawer opens from the dock, copies and clears.
        from PySide6.QtWidgets import QPushButton
        window.log("log drawer round trip")
        window.details_button.setChecked(True)
        spin(app, 0.15)
        assert window.log_drawer.isVisible()
        assert "log drawer round trip" in window.log_view.toPlainText()
        buttons = {b.text(): b for b in
                   window.log_drawer.findChildren(QPushButton)}
        buttons["Copy"].click()
        assert "log drawer round trip" in QApplication.clipboard().text()
        buttons["Clear"].click()
        assert window.log_view.toPlainText() == ""
        window.details_button.setChecked(False)
        assert not window.log_drawer.isVisible()
        # The View menu item is the same switch.
        window.details_action.setChecked(True)
        spin(app, 0.1)
        assert window.details_button.isChecked()
        assert window.log_drawer.isVisible()
        window.details_action.setChecked(False)
        assert not window.log_drawer.isVisible()
        print("log drawer ok")

        # A narrow toolbar folds Before/Split/After into one toggle instead of
        # overflowing; both controls stay in step with the canvas.
        window.resize(1080, 700)
        spin(app, 0.15)
        window._update_tool_visibility()
        assert window.compare_compact.isVisible()
        assert not window.compare.isVisible()

        # Stack: the subtitle names the scene, the count and the dimensions.
        from milkyway_stacker.config import MODES

        subtitle = window.inspector_subtitle.text()
        scene = MODES[window.stack_settings.mode]
        assert scene in subtitle and "6 frames" in subtitle, subtitle
        assert "800×600" in subtitle, subtitle

        # Empty session: the dock explains what to do next.
        real_count = window.gallery.count
        window.gallery.count = lambda: 0
        assert window._idle_status_text() == "Add light frames to begin"
        window.gallery.count = real_count
        print("dock and toolbar ok")

        # A running job freezes the frame list: the menu must not offer to add
        # or clear frames, and Export waits for the result.
        window._busy = True
        window._update_buttons()
        assert all(not action.isEnabled() for action in window._frame_actions)
        assert not window.export_action.isEnabled()
        window._busy = False
        window._update_buttons()
        assert all(action.isEnabled() for action in window._frame_actions)
        assert window.export_action.isEnabled()

        # Field widgets carry the same words as their help card, so a hover
        # or a screen reader gets an explanation without hunting for the ⓘ.
        assert panel.method.combo.toolTip()
        assert panel.method.combo.accessibleName() == "Method"
        assert panel.noise.check.toolTip()
        assert panel.noise.check.accessibleName() == "Reduce dynamic noise"
        assert panel.sigma.slider.accessibleName() == "Sigma clip slider"
        assert panel.mode._buttons["stars"].accessibleName() == "Deep sky"
        print("control accessibility ok")

        # ------------------------------------------------------ wired controls
        # No visible application button may be decorative: every one needs a
        # click or toggle slot, and every menu action needs a trigger.  This is
        # the guard that catches a control left behind by a layout change.
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import QPushButton, QToolButton

        def wired(widget) -> bool:
            return (widget.receivers("2clicked(bool)") > 0
                    or widget.receivers("2toggled(bool)") > 0)

        dead = []
        for widget in (window.findChildren(QPushButton)
                       + window.findChildren(QToolButton)):
            if not widget.isVisible() or widget.objectName().startswith("qt_"):
                continue
            if not wired(widget):
                dead.append(f"{type(widget).__name__} {widget.text()!r}")
        for action in window.findChildren(QAction):
            if not action.isVisible() or action.isSeparator():
                continue
            if action.menu() is None and action.receivers(
                    "2triggered(bool)") == 0:
                dead.append(f"QAction {action.text()!r}")
        assert not dead, f"controls with no action wired: {dead}"

        # The Develop rail is a different page of the same stack, so check it
        # too rather than trusting that every control there is connected.
        window._show_workspace("develop")
        spin(app, 0.2)
        dead = []
        for widget in (window.findChildren(QPushButton)
                       + window.findChildren(QToolButton)):
            if not widget.isVisible() or widget.objectName().startswith("qt_"):
                continue
            if not wired(widget):
                dead.append(f"{type(widget).__name__} {widget.text()!r}")
        assert not dead, f"develop controls with no action wired: {dead}"
        window._show_workspace("stack")
        spin(app, 0.15)
        print("wired controls ok")

        # Field widgets are wired through signals, not clicks: every visible
        # combo, slider, check box and spin box must be connected before it can
        # change a setting.  Expand the sections so the hidden ones count too.
        from PySide6.QtWidgets import (
            QAbstractSpinBox, QCheckBox, QComboBox, QSlider)
        from milkyway_stacker.ui.widgets import Section

        def receivers(obj, names) -> int:
            return sum(max(0, obj.receivers(name)) for name in names)

        field_failures = []
        for key in ("stack", "develop"):
            window._show_workspace(key)
            spin(app, 0.2)
            page = (window.develop_panel if key == "develop"
                    else window.stack_panel)
            sections = page.findChildren(Section)
            states = [section._expanded for section in sections]
            for section in sections:
                section.set_expanded(True)
            spin(app, 0.2)
            for combo in page.findChildren(QComboBox):
                if combo.isVisible() and not combo.objectName().startswith("qt_"):
                    if not receivers(combo, ("2currentIndexChanged(int)",
                                             "2activated(int)",
                                             "2textActivated(QString)")):
                        field_failures.append(("combo", key, combo.currentText()))
            for slider in page.findChildren(QSlider):
                if slider.isVisible() and not receivers(
                        slider, ("2valueChanged(int)", "2sliderReleased()")):
                    field_failures.append(("slider", key, slider.accessibleName()))
            for check in page.findChildren(QCheckBox):
                if check.isVisible() and not receivers(
                        check, ("2toggled(bool)", "2clicked(bool)",
                                "2stateChanged(int)")):
                    field_failures.append(("check", key, check.text()))
            for box in page.findChildren(QAbstractSpinBox):
                if box.isVisible() and not receivers(
                        box, ("2valueChanged(int)", "2valueChanged(double)",
                              "2editingFinished()")):
                    field_failures.append(("spin", key, box.accessibleName()))
            for section, state in zip(sections, states):
                section.set_expanded(state)
        window._show_workspace("stack")
        spin(app, 0.15)
        assert not field_failures, f"field widgets with no handler: {field_failures}"
        print("field wiring ok")

        # ---------------------------------------------------------- shortcuts
        sheet = ShortcutsDialog(window)
        assert sheet.row_count() >= 20
        assert [g for g, _ in sheet.groups] == ["Files", "Canvas", "Develop",
                                                "Workspace"]
        sheet.close()
        print("shortcut sheet ok")

        # ------------------------------------------------------- canvas keys
        canvas = ImageCanvas()
        canvas.resize(420, 320)
        canvas.show()
        base = np.full((120, 160, 3), 0.4, dtype=np.float32)
        canvas.set_images(base, base * 0.6)
        toggles = []
        canvas.compare_toggle_requested.connect(lambda: toggles.append(True))
        QTest.keyClick(canvas, Qt.Key.Key_Space)
        assert toggles, "Space did not request a before/after toggle"
        cancelled = []
        canvas.mode_cancelled.connect(lambda: cancelled.append(True))
        canvas.set_crop_mode(True)
        QTest.keyClick(canvas, Qt.Key.Key_Escape)
        assert cancelled and canvas.crop_mode() is False
        before = canvas.scale()
        QTest.keyClick(canvas, Qt.Key.Key_Plus)
        assert canvas.scale() > before
        QTest.keyClick(canvas, Qt.Key.Key_0)
        assert abs(canvas.scale() - before) < 1e-6
        canvas.set_clipping(True)
        assert canvas.clipping() and canvas._clip_image is not None
        canvas.set_clipping(False)
        canvas.close()

        clip = np.full((8, 8, 3), 40, dtype=np.uint8)
        clip[0, 0] = 0
        clip[1, 1] = 255
        mask = clipping_overlay(clip)
        assert tuple(mask[0, 0]) == (70, 130, 255, 150), mask[0, 0]
        assert tuple(mask[1, 1]) == (255, 70, 70, 150), mask[1, 1]
        assert mask[4, 4, 3] == 0
        print("canvas keys and clipping ok")

        # ---------------------------------------------------- last session
        store = QSettings(os.path.join(root, "settings.ini"),
                          QSettings.Format.IniFormat)
        original_store = window._settings_store
        window._settings_store = lambda: store
        saved_base = window.gallery.base_index()
        # The sky mask travels with the session (the mask editor says so).
        window.mask = SkyMask(kind="gradient", line=0.41, gradient=0.12)
        window._save_session()
        window.gallery.clear()
        window.mask = SkyMask()
        assert window.gallery.count() == 0
        window._reopen_last_session()
        spin(app, 0.2)
        assert window.gallery.count() == 6
        assert window.gallery.base_index() == saved_base
        assert window.mask.kind == "gradient"
        assert abs(window.mask.line - 0.41) < 1e-6
        assert abs(window.mask.gradient - 0.12) < 1e-6
        assert window.bias_panel.count() == 0
        window._settings_store = original_store
        window._update_buttons()
        print("last session ok")

        # ------------------------------------------------- help topic wiring
        from milkyway_stacker.ui.help import HELP, HelpButton, HelpCard

        missing = sorted(
            {b.topic for b in window.findChildren(HelpButton)
             if b.topic not in HELP})
        assert not missing, f"controls with no help topic: {missing}"
        buttons = window.findChildren(HelpButton)
        assert len(buttons) >= 40, f"only {len(buttons)} help buttons"
        print(f"help wiring ok: {len(buttons)} buttons, {len(HELP)} topics")

        # ------------------------------------------------------------ help ui
        assert help_visible() is True
        window.help_button.setChecked(False)
        assert help_visible() is False
        # The menu switch must agree with the topbar button, whichever is used.
        assert window.help_action.isChecked() is False
        window.help_action.setChecked(True)
        assert help_visible() is True
        assert window.help_button.isChecked() is True
        window.help_button.setChecked(True)
        assert callable(window._quick_start), "the quick-start action is missing"
        # One card per topic: a second click raises the first instead of
        # stacking another frameless window.
        from milkyway_stacker.ui import help as help_mod

        card = help_mod.show_help("develop.exposure", window.help_button)
        same = help_mod.show_help("develop.exposure", window.help_button)
        assert card is same
        assert len([c for c in help_mod._cards
                    if getattr(c, "_topic_key", None) == "develop.exposure"]) == 1
        card.close()
        spin(app, 0.2)
        # Every card must show its whole explanation: the longest details used
        # to be clipped when the card was sized before wrapping.
        clipped = []
        for key in HELP:
            sheet = HelpCard(HELP[key])
            sheet.show()
            spin(app, 0.02)
            for label in sheet.findChildren(QLabel):
                if label.wordWrap() and label.isVisible() \
                        and label.height() + 1 < label.heightForWidth(label.width()):
                    clipped.append((key, label.objectName()))
            sheet.close()
        assert not clipped, f"help text clipped: {clipped[:3]}"
        # Long text stays reachable: the card scrolls to the end instead of
        # running off the bottom of the screen.
        from milkyway_stacker.ui.help import HelpTopic

        long_card = HelpCard(
            HelpTopic("Long explanation", "A short summary.",
                      "A long explanation that has to wrap. " * 120))
        long_card.show()
        spin(app, 0.05)
        scroller = long_card.findChild(QScrollArea)
        assert scroller is not None
        bar = scroller.verticalScrollBar()
        assert bar.maximum() > 0, "long help card cannot scroll"
        bar.setValue(bar.maximum())
        assert bar.value() == bar.maximum()
        long_card.close()
        print("help cards ok")
        print("help toggle ok")

        # ------------------------------------------------------- guided tour
        tour_action = None
        for top in window.menuBar().actions():
            menu = top.menu()
            if menu is None:
                continue
            for item in menu.actions():
                if item.text() == "Guided Tour…":
                    tour_action = item
        assert tour_action is not None
        tour_action.trigger()
        spin(app, 0.1)
        assert window._tour is not None
        window._tour.reject()
        spin(app, 0.1)

        tour_store = QSettings(os.path.join(root, "tour.ini"),
                               QSettings.Format.IniFormat)
        tour_store.clear()
        original_store = window._settings_store
        window._settings_store = lambda: tour_store
        window._maybe_first_run_tour()
        spin(app, 0.1)
        assert window._tour is not None
        assert window._tour.first_run
        tour = window._tour
        assert tour.step_count() >= 5
        for _ in range(tour.step_count() - 1):
            tour.next.click()
            spin(app, 0.01)
        assert tour.counter.text().startswith("STEP")
        assert tour.next.text() == "Done"
        tour.next.click()
        spin(app, 0.1)
        assert window._tour is None
        assert bool(tour_store.value("ui/tour_seen", False, type=bool))
        # Once seen it stays quiet, but Help ▸ Guided Tour still opens it.
        window._maybe_first_run_tour()
        assert window._tour is None
        window._show_tour()
        spin(app, 0.1)
        assert window._tour is not None and not window._tour.first_run
        window._tour.reject()
        spin(app, 0.1)
        assert window._tour is None
        window._settings_store = original_store
        print("tour ok")

        # ------------------------------------------------------------ clear all
        window.gallery.set_paths(paths[:2])
        window.dark_panel.set_paths(darks[:1])
        spin(app, 0.2)
        window._confirm_clear = lambda: False
        window._clear_all()
        assert window.gallery.count() == 2, "Clear All cleared after Cancel"
        window._confirm_clear = lambda: True
        window._clear_all()
        spin(app, 0.2)
        assert window.gallery.count() == 0
        assert window.dark_panel.count() == 0
        assert window.flat_panel.count() == 0
        assert not window.canvas.has_image()
        assert window.status_label.text()
        assert window._recipe_path is None
        print("clear all ok")

        # ------------------------------------------------------------ cleanup
        window.close()
        spin(app, 0.1)

    print("\nALL UI TESTS PASSED")


if __name__ == "__main__":
    main()
