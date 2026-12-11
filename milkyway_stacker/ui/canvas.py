"""The central image canvas: zoom, pan, compare, mask overlay and painting."""

from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from .theme import (
    ACCENT,
    ACCENT_SOFT,
    CANVAS,
    MUTED,
    TEXT,
    TEXT_DIM,
)


def _rgb_image(array: np.ndarray | None) -> QImage | None:
    if array is None:
        return None
    arr = np.ascontiguousarray(array)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr[..., :3])
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_RGB888).copy()


def _rgba_image(array: np.ndarray | None) -> QImage | None:
    if array is None:
        return None
    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = np.stack([
            np.full_like(arr, 255, dtype=np.uint8),
            arr,
            arr,
            np.full_like(arr, 255, dtype=np.uint8),
        ], axis=2)
    if arr.ndim != 3 or arr.shape[2] < 4:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr[..., :4])
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_RGBA8888).copy()


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def clipping_overlay(rgb: np.ndarray,
                     low: int = 2, high: int = 253) -> np.ndarray:
    """RGBA mask that paints crushed shadows blue and blown highlights red.

    ``rgb`` is the display-referred 8-bit image the canvas already shows, so
    the warning describes what the viewer would call clipping.  The mask is
    display-only and never reaches an export.
    """
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return np.zeros((0, 0, 4), dtype=np.uint8)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgb8 = arr[..., :3]
    out = np.zeros(rgb8.shape[:2] + (4,), dtype=np.uint8)
    # Highlights flag any saturated channel (a blown red channel still ruins
    # the colour).  Shadows only flag pixels that are black in every channel,
    # otherwise a normal night-sky background would be painted solid blue.
    shadow = rgb8.max(axis=2) <= low
    highlight = (rgb8 >= high).any(axis=2)
    out[shadow] = (70, 130, 255, 150)
    out[highlight] = (255, 70, 70, 150)
    return out


class ImageCanvas(QWidget):
    zoom_changed = Signal(float)
    compare_changed = Signal(str)
    compare_toggle_requested = Signal()
    streak_painted = Signal(object)      # uint8 mask or None
    crop_changed = Signal(object)        # normalized [x0,y0,x1,y1] or None
    point_picked = Signal(float, float)  # normalized image coordinates
    cursor_info = Signal(int, int)
    message = Signal(str)
    mode_cancelled = Signal()            # Escape cleared a canvas tool

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("canvas")
        # The window's minimum is 1080 px wide; a 520 px canvas made that
        # impossible once the rails were counted, so the centre column used to
        # clip at the very size the window advertised.
        self.setMinimumSize(380, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Image preview")
        self.setAccessibleDescription(
            "Stacked or developed image. Space compares before and after, "
            "F fits, Z shows 100%, + and - zoom, arrow keys pan.")

        self._after: QImage | None = None
        self._before: QImage | None = None
        self._clipping = False
        self._clip_image: QImage | None = None
        self._overlay: QImage | None = None
        self._overlay_opacity = 0.55
        self._show_overlay = True
        self._message = "Add frames to begin"
        self._detail = "Drop RAW or TIFF photos here — or open a sample project."
        self._detail_short = ""

        self._fit = True
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)

        self._compare = "off"
        self._show_before = False
        self._split = 0.5
        self._dragging_split = False

        self._paint_mode = "none"       # none | streak | erase
        self._erase_gesture = False     # right-drag erases without changing mode
        self._brush = 26.0
        self._strokes: list[list[tuple[float, float]]] = []
        self._current: list[tuple[float, float]] | None = None
        self._hover: QPointF | None = None
        self._last_cursor_emit = 0.0

        self._crop_mode = False
        self._crop: list[float] | None = None
        self._crop_start: QPointF | None = None
        self._crop_current: QPointF | None = None

        self._pick_mode = False
        self._panning = False
        self._pan_start = QPointF(0.0, 0.0)
        self._pan_origin = QPointF(0.0, 0.0)
        self._update_cursor()

    # ------------------------------------------------------------------ data
    def has_image(self) -> bool:
        return self._after is not None

    def image_size(self) -> QSize:
        return self._after.size() if self._after is not None else QSize()

    def detail_text(self) -> str:
        return self._detail_short or self._detail

    def set_images(self, after: np.ndarray | None, before: np.ndarray | None = None,
                   detail: str = "", preserve_view: bool = True):
        old_size = self._after.size() if self._after is not None else QSize()
        self._after = _rgb_image(after)
        self._before = _rgb_image(before)
        self._rebuild_clipping()
        if detail:
            self._detail_short = detail
        if self._after is None:
            self._fit = True
            self._pan = QPointF(0.0, 0.0)
            self.update()
            return
        if not preserve_view or old_size != self._after.size():
            self._fit = True
            self._pan = QPointF(0.0, 0.0)
        # The rendered image already has the crop baked in; keeping the old
        # rectangle would paint a phantom crop over the cropped result.
        self._crop = None
        self._crop_start = None
        self._crop_current = None
        self.update()
        self._emit_zoom()

    def clear(self, message: str = "", detail: str = ""):
        self._after = None
        self._before = None
        self._overlay = None
        self._clip_image = None
        self._strokes.clear()
        self._current = None
        self._crop = None
        self._pick_mode = False
        self._paint_mode = "none"
        self._erase_gesture = False
        self._crop_mode = False
        if message:
            self._message = message
        if detail:
            self._detail = detail
        self._fit = True
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def set_message(self, message: str, detail: str = ""):
        self._message = message
        if detail:
            self._detail = detail
        if self._after is None:
            self.update()

    def set_detail(self, detail: str):
        self._detail_short = detail
        self.update()

    def set_overlay(self, rgba: np.ndarray | None, opacity: float = 0.55):
        self._overlay = _rgba_image(rgba)
        self._overlay_opacity = float(max(0.0, min(1.0, opacity)))
        self.update()

    def set_show_overlay(self, flag: bool):
        self._show_overlay = bool(flag)
        self.update()

    def show_overlay(self) -> bool:
        return self._show_overlay

    # ------------------------------------------------------------- clipping
    def set_clipping(self, flag: bool):
        self._clipping = bool(flag)
        self._rebuild_clipping()
        self.update()

    def clipping(self) -> bool:
        return self._clipping

    def _rebuild_clipping(self):
        if not self._clipping or self._after is None:
            self._clip_image = None
            return
        image = self._after.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = image.width(), image.height()
        raw = np.frombuffer(image.constBits(), dtype=np.uint8)
        stride = image.bytesPerLine()
        rgb = raw.reshape(h, stride)[:, :w * 4].reshape(h, w, 4)[..., :3]
        self._clip_image = _rgba_image(clipping_overlay(rgb))

    # ------------------------------------------------------------------ zoom
    def _fit_scale(self) -> float:
        if self._after is None:
            return 1.0
        margin = 28
        available_w = max(40, self.width() - margin)
        available_h = max(40, self.height() - margin)
        iw = max(1, self._after.width())
        ih = max(1, self._after.height())
        return min(available_w / iw, available_h / ih)

    def scale(self) -> float:
        return self._fit_scale() if self._fit else self._zoom

    def is_fit(self) -> bool:
        return bool(self._fit)

    def zoom_fit(self):
        self._fit = True
        self._pan = QPointF(0.0, 0.0)
        self.update()
        self._emit_zoom()

    def zoom_actual(self):
        if self._after is None:
            return
        self._fit = False
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()
        self._emit_zoom()

    def zoom_in(self):
        self._zoom_to(self.scale() * 1.25)

    def zoom_out(self):
        self._zoom_to(self.scale() / 1.25)

    def _nudge(self, dx: float, dy: float):
        if self._after is None:
            return
        if self._fit:
            self._zoom = self.scale()
            self._fit = False
        self._pan += QPointF(dx, dy)
        self.update()

    def _zoom_to(self, target: float, anchor: QPointF | None = None):
        if self._after is None:
            return
        target = _clamp(target, 0.02, 24.0)
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        old_scale = self.scale()
        old_rect = self._image_rect()
        if old_scale <= 0:
            return
        image_point = QPointF(
            (anchor.x() - old_rect.left()) / old_scale,
            (anchor.y() - old_rect.top()) / old_scale,
        )
        self._fit = False
        self._zoom = target
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        iw = self._after.width()
        ih = self._after.height()
        pan_x = anchor.x() - center.x() + (iw * target / 2.0) - image_point.x() * target
        pan_y = anchor.y() - center.y() + (ih * target / 2.0) - image_point.y() * target
        self._pan = QPointF(pan_x, pan_y)
        self.update()
        self._emit_zoom()

    def _emit_zoom(self):
        self.zoom_changed.emit(self.scale())

    def _image_rect(self) -> QRectF:
        if self._after is None:
            return QRectF()
        scale = self.scale()
        iw = self._after.width() * scale
        ih = self._after.height() * scale
        cx = self.width() / 2.0 + self._pan.x()
        cy = self.height() / 2.0 + self._pan.y()
        return QRectF(cx - iw / 2.0, cy - ih / 2.0, iw, ih)

    def _to_image(self, pos: QPointF) -> QPointF | None:
        if self._after is None:
            return None
        rect = self._image_rect()
        if not rect.contains(pos):
            return None
        scale = self.scale()
        return QPointF((pos.x() - rect.left()) / scale,
                       (pos.y() - rect.top()) / scale)

    def _to_widget(self, x: float, y: float) -> QPointF:
        rect = self._image_rect()
        scale = self.scale()
        return QPointF(rect.left() + x * scale, rect.top() + y * scale)

    def hover_image_position(self) -> QPointF | None:
        """Where the pointer last was, in image pixels, if it was on the image."""
        return self._hover

    def view_centre_image(self) -> QPointF | None:
        """The image pixel shown at the centre of the viewport."""
        return self._to_image(QPointF(self.width() / 2.0, self.height() / 2.0))

    # -------------------------------------------------------------- compare
    def set_compare(self, mode: str):
        self._compare = mode if mode in ("off", "split", "toggle") else "off"
        if self._compare != "toggle":
            self._show_before = False
        self.compare_changed.emit(self._compare)
        self.update()

    def compare_mode(self) -> str:
        return self._compare

    def set_show_before(self, flag: bool):
        self._show_before = bool(flag)
        self.update()

    # --------------------------------------------------------------- painting
    def set_paint_mode(self, mode: str, brush: float | None = None):
        self._paint_mode = mode if mode in ("none", "streak", "erase") else "none"
        self._erase_gesture = False
        if brush is not None:
            self._brush = max(3.0, float(brush))
        if self._paint_mode != "none":
            self._crop_mode = False
            self._pick_mode = False
        self._update_cursor()
        self.update()

    def paint_mode(self) -> str:
        return self._paint_mode

    def set_brush_size(self, size: float):
        self._brush = max(3.0, float(size))
        self.update()

    def clear_strokes(self):
        self._strokes.clear()
        self._current = None
        self.streak_painted.emit(None)
        self.update()

    def has_strokes(self) -> bool:
        return bool(self._strokes)

    def _begin_stroke(self, image_pos: QPointF):
        if self._paint_mode == "streak":
            self._current = [(image_pos.x(), image_pos.y())]
            self.update()

    def _extend_stroke(self, image_pos: QPointF):
        if self._current is None:
            return
        point = (image_pos.x(), image_pos.y())
        if self._current:
            last = self._current[-1]
            if math.hypot(point[0] - last[0], point[1] - last[1]) < 0.8:
                return
        self._current.append(point)
        self.update()

    def _finish_stroke(self):
        if self._erase_gesture:
            self._erase_gesture = False
            self._current = None
            self.streak_painted.emit(self._stroke_mask())
            return
        if self._current:
            if len(self._current) == 1:
                x, y = self._current[0]
                self._current = [(x, y), (x + 0.1, y + 0.1)]
            self._strokes.append(self._current)
        self._current = None
        self.streak_painted.emit(self._stroke_mask())
        self.update()

    def _erase_at(self, image_pos: QPointF):
        radius = self._brush * 0.5
        changed = False
        kept: list[list[tuple[float, float]]] = []
        for stroke in self._strokes:
            segments: list[list[tuple[float, float]]] = []
            current: list[tuple[float, float]] = []
            for x, y in stroke:
                if math.hypot(x - image_pos.x(), y - image_pos.y()) <= radius:
                    changed = True
                    if len(current) > 1:
                        segments.append(current)
                    current = []
                else:
                    current.append((x, y))
            if len(current) > 1:
                segments.append(current)
            kept.extend(segments)
        if changed:
            self._strokes = kept
            self.update()

    def _stroke_mask(self) -> np.ndarray | None:
        if self._after is None or not self._strokes:
            return None
        width, height = self._after.width(), self._after.height()
        mask = QImage(width, height, QImage.Format.Format_Grayscale8)
        mask.fill(0)
        painter = QPainter(mask)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(255, 255, 255), self._brush,
                   Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                   Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QColor(255, 255, 255))
        for stroke in self._strokes:
            if len(stroke) < 2:
                continue
            path = QPainterPath(QPointF(*stroke[0]))
            for x, y in stroke[1:]:
                path.lineTo(QPointF(x, y))
            painter.drawPath(path)
        painter.end()
        stride = mask.bytesPerLine()
        data = np.frombuffer(mask.constBits(), dtype=np.uint8)
        usable = data[:stride * height].reshape(height, stride)[:, :width]
        out = (usable > 0).astype(np.uint8) * 255
        return out if out.any() else None

    # ------------------------------------------------------------------ crop
    def set_crop_mode(self, flag: bool):
        self._crop_mode = bool(flag)
        if self._crop_mode:
            self._paint_mode = "none"
            self._pick_mode = False
        self._update_cursor()
        self.update()

    def crop_mode(self) -> bool:
        return self._crop_mode

    def clear_crop(self):
        self._crop = None
        self._crop_start = None
        self._crop_current = None
        self.crop_changed.emit(None)
        self.update()

    def _crop_display_rect(self) -> QRectF | None:
        crop = self._display_crop()
        if crop is None:
            return None
        rect = self._image_rect()
        x0, y0, x1, y1 = crop
        return QRectF(rect.left() + x0 * rect.width(),
                      rect.top() + y0 * rect.height(),
                      max(1.0, (x1 - x0) * rect.width()),
                      max(1.0, (y1 - y0) * rect.height()))

    def _display_crop(self) -> list[float] | None:
        if self._crop_start is not None and self._crop_current is not None:
            a = self._crop_start
            b = self._crop_current
            x0, x1 = sorted((a.x(), b.x()))
            y0, y1 = sorted((a.y(), b.y()))
            return [x0, y0, x1, y1]
        return self._crop

    # ------------------------------------------------------------------ pick
    def set_pick_mode(self, flag: bool):
        self._pick_mode = bool(flag)
        if self._pick_mode:
            self._paint_mode = "none"
            self._crop_mode = False
        self._update_cursor()
        self.update()

    def pick_mode(self) -> bool:
        return self._pick_mode

    # ---------------------------------------------------------------- events
    def _update_cursor(self):
        if self._after is None:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        elif self._paint_mode in ("streak", "erase") or self._crop_mode \
                or self._pick_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self._panning:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._emit_zoom()

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        if self._after is None:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        factor = 1.0016 ** float(delta)
        self._zoom_to(self.scale() * factor, event.position())
        event.accept()

    def event(self, event):  # noqa: N802 - Qt API
        # A trackpad pinch arrives as a native gesture on macOS rather than
        # as wheel events, so it needs its own path to zoom around the fingers.
        if (event.type() == QEvent.Type.NativeGesture
                and self._after is not None):
            try:
                if event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                    self._zoom_to(self.scale() * (1.0 + float(event.value())),
                                  event.position())
                    return True
            except AttributeError:
                pass
        return super().event(event)

    def mousePressEvent(self, event):  # noqa: N802 - Qt API
        if self._after is None:
            return
        pos = event.position()
        button = event.button()
        if self._compare == "split" and button == Qt.MouseButton.LeftButton:
            rect = self._image_rect()
            split_x = rect.left() + rect.width() * self._split
            if (rect.top() <= pos.y() <= rect.bottom()
                    and abs(pos.x() - split_x) <= 9.0):
                self._dragging_split = True
                return
        image_pos = self._to_image(pos)
        if image_pos is None:
            return
        if button == Qt.MouseButton.LeftButton and self._pick_mode:
            fx = image_pos.x() / max(1, self._after.width())
            fy = image_pos.y() / max(1, self._after.height())
            self._pick_mode = False
            self._update_cursor()
            self.point_picked.emit(fx, fy)
            return
        if button == Qt.MouseButton.LeftButton and self._crop_mode:
            self._crop_start = QPointF(
                image_pos.x() / max(1, self._after.width()),
                image_pos.y() / max(1, self._after.height()))
            self._crop_current = self._crop_start
            self.update()
            return
        if button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton) \
                and self._paint_mode != "none":
            self._erase_gesture = (
                button == Qt.MouseButton.RightButton
                or self._paint_mode == "erase")
            if self._erase_gesture:
                self._erase_at(image_pos)
                self._current = []
            else:
                self._begin_stroke(image_pos)
            return
        if button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton):
            self._panning = True
            self._pan_start = pos
            self._pan_origin = QPointF(self._pan)
            self._update_cursor()

    def mouseMoveEvent(self, event):  # noqa: N802 - Qt API
        pos = event.position()
        if self._after is not None:
            image_pos = self._to_image(pos)
            if image_pos is not None:
                self._hover = image_pos
                now = time.monotonic()
                # The coordinate read-out does not need 120 updates a second,
                # and every text change invalidates the canvas bar's layout.
                if now - self._last_cursor_emit >= 0.05:
                    self._last_cursor_emit = now
                    self.cursor_info.emit(int(image_pos.x()),
                                          int(image_pos.y()))
            else:
                self._hover = None
        if self._dragging_split:
            rect = self._image_rect()
            if rect.width() > 0:
                self._split = _clamp((pos.x() - rect.left()) / rect.width(),
                                     0.02, 0.98)
                self.update()
            return
        if self._panning:
            delta = pos - self._pan_start
            self._pan = self._pan_origin + delta
            self.update()
            return
        if self._crop_start is not None and self._after is not None:
            image_pos = self._to_image(pos)
            if image_pos is not None:
                x = image_pos.x() / max(1, self._after.width())
                y = image_pos.y() / max(1, self._after.height())
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    start = self._crop_start
                    side = min(abs(x - start.x()), abs(y - start.y()))
                    x = start.x() + math.copysign(side, x - start.x())
                    y = start.y() + math.copysign(side, y - start.y())
                self._crop_current = QPointF(_clamp(x, 0, 1), _clamp(y, 0, 1))
                self.update()
            return
        if self._paint_mode != "none":
            image_pos = self._to_image(pos)
            if image_pos is not None:
                if self._erase_gesture:
                    self._erase_at(image_pos)
                elif self._current is not None:
                    self._extend_stroke(image_pos)
        if self._paint_mode != "none" or self._crop_mode or self._pick_mode:
            # Only a tool cursor needs repainting as the pointer moves.  An
            # ordinary hover used to re-scale the whole photograph on every
            # event, which is what made the window stutter while a stack ran.
            self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt API
        if self._dragging_split:
            self._dragging_split = False
            return
        if self._panning:
            self._panning = False
            self._update_cursor()
            return
        if self._crop_start is not None:
            crop = self._display_crop()
            self._crop_start = None
            self._crop_current = None
            if crop is not None and (crop[2] - crop[0]) > 0.01 \
                    and (crop[3] - crop[1]) > 0.01:
                self._crop = crop
                self.crop_changed.emit(list(crop))
            else:
                self._crop = None
                self.crop_changed.emit(None)
            self.update()
            return
        if self._paint_mode != "none" and self._current is not None:
            self._finish_stroke()
            return

    def mouseDoubleClickEvent(self, event):  # noqa: N802 - Qt API
        if self._after is None:
            return
        if self._pick_mode:
            return
        # Double-click is the universal "get me back to normal": recentre and
        # fit the frame, even if it is already fit (which also clears a pan).
        self.zoom_fit()

    def leaveEvent(self, event):  # noqa: N802 - Qt API
        self._hover = None
        self.update()

    def keyPressEvent(self, event):  # noqa: N802 - Qt API
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self._paint_mode = "none"
            self._erase_gesture = False
            self._crop_mode = False
            self._pick_mode = False
            self._crop_start = None
            self._crop_current = None
            self._update_cursor()
            self.update()
            self.mode_cancelled.emit()
            return
        if key == Qt.Key.Key_F:
            self.zoom_fit()
            return
        if key == Qt.Key.Key_0:
            self.zoom_fit()
            return
        if key in (Qt.Key.Key_1, Qt.Key.Key_Z):
            self.zoom_actual()
            return
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_in()
            return
        if key == Qt.Key.Key_Minus:
            self.zoom_out()
            return
        if key == Qt.Key.Key_Space:
            if self._before is not None:
                self.compare_toggle_requested.emit()
            return
        step = 20.0 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 80.0
        if key == Qt.Key.Key_Left:
            self._nudge(step, 0.0)
            return
        if key == Qt.Key.Key_Right:
            self._nudge(-step, 0.0)
            return
        if key == Qt.Key.Key_Up:
            self._nudge(0.0, step)
            return
        if key == Qt.Key.Key_Down:
            self._nudge(0.0, -step)
            return
        super().keyPressEvent(event)

    # ---------------------------------------------------------------- paint
    def _draw_fitted(self, painter: QPainter, rect: QRectF,
                     image: QImage | None):
        """Draw only the visible part of ``image``, mapped onto ``rect``.

        Qt would otherwise re-scale the entire photograph on every paint, even
        when the window shows a small corner of it at 100%.
        """
        if image is None:
            return
        view = QRectF(self.rect()).intersected(rect)
        if view.isEmpty() or rect.width() <= 0 or rect.height() <= 0:
            return
        iw = max(1, image.width())
        ih = max(1, image.height())
        sx = (view.left() - rect.left()) / rect.width()
        sy = (view.top() - rect.top()) / rect.height()
        sw = view.width() / rect.width()
        sh = view.height() / rect.height()
        source = QRectF(
            min(max(0.0, sx), 1.0) * iw,
            min(max(0.0, sy), 1.0) * ih,
            min(sw, 1.0) * iw,
            min(sh, 1.0) * ih,
        )
        painter.drawImage(view, image, source)

    def paintEvent(self, event):  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        gradient = QLinearGradient(0, 0, 0, self.height())
        gradient.setColorAt(0.0, QColor("#0a0f16"))
        gradient.setColorAt(1.0, QColor(CANVAS))
        painter.fillRect(self.rect(), gradient)

        if self._after is None:
            self._paint_placeholder(painter)
            painter.end()
            return

        rect = self._image_rect()
        painter.save()
        painter.setClipRect(rect)
        if self._show_before and self._before is not None and self._compare == "toggle":
            self._draw_fitted(painter, rect, self._before)
        elif self._compare == "split" and self._before is not None:
            self._draw_fitted(painter, rect, self._after)
            split_x = rect.left() + rect.width() * self._split
            painter.save()
            painter.setClipRect(QRectF(rect.left(), rect.top(),
                                       split_x - rect.left(), rect.height()))
            self._draw_fitted(painter, rect, self._before)
            painter.restore()
        else:
            self._draw_fitted(painter, rect, self._after)

        if self._clip_image is not None:
            self._draw_fitted(painter, rect, self._clip_image)

        if self._overlay is not None and self._show_overlay:
            painter.setOpacity(self._overlay_opacity)
            self._draw_fitted(painter, rect, self._overlay)
            painter.setOpacity(1.0)
        painter.restore()

        self._paint_strokes(painter, rect)
        self._paint_crop(painter, rect)
        if self._compare == "split" and self._before is not None:
            self._paint_compare_divider(painter, rect)

        if self._paint_mode != "none" and self._hover is not None:
            self._paint_brush_cursor(painter)
        if self._pick_mode:
            self._paint_pick_hint(painter)

        self._paint_hud(painter, rect)
        painter.end()

    def _paint_placeholder(self, painter: QPainter):
        width = float(self.width())
        height = float(self.height())
        card_w = min(540.0, max(320.0, width - 56.0))
        # Shrink with the canvas instead of hanging off the bottom; the step
        # chips only appear when there is room for them.
        card_h = min(258.0, max(196.0, height - 32.0))
        card = QRectF((width - card_w) / 2.0, (height - card_h) / 2.0,
                      card_w, card_h)

        # A soft lift under the card separates the on-ramp from the canvas
        # without adding another hard outline to the frame.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 90))
        painter.drawRoundedRect(card.adjusted(-2, 2, 2, 6), 18, 18)
        painter.setBrush(QColor(10, 12, 15, 236))
        painter.setPen(QPen(QColor(255, 255, 255, 16), 1))
        painter.drawRoundedRect(card, 16, 16)

        center = QPointF(width / 2.0, card.top() + 54)
        tint = QColor(ACCENT)
        glow = QColor(tint)
        glow.setAlpha(18)
        ring = QColor(tint)
        ring.setAlpha(80)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(center, 35, 35)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(ring, 1.1))
        painter.drawEllipse(center, 35, 35)

        # crescent moon, matching the app mark
        moon = QPainterPath()
        moon.addEllipse(QRectF(center.x() - 12, center.y() - 12, 24, 24))
        cut = QPainterPath()
        cut.addEllipse(QRectF(center.x() - 3, center.y() - 17, 25, 25))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ACCENT_SOFT))
        painter.drawPath(moon.subtracted(cut))
        painter.drawEllipse(QPointF(center.x() + 14, center.y() - 10), 1.6, 1.6)

        font = QFont(self.font())
        font.setPointSize(16)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(TEXT))
        painter.drawText(QRectF(card.left(), card.top() + 92, card_w, 28),
                         Qt.AlignmentFlag.AlignCenter, self._message)

        font.setPointSize(11)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(MUTED))
        painter.drawText(
            QRectF(card.left() + 34, card.top() + 120, card_w - 68, 46),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
            | Qt.TextFlag.TextWordWrap, self._detail)

        if self._message.lower().startswith("add frames") and card_h >= 214:
            self._paint_steps(painter, card)

    def _paint_steps(self, painter: QPainter, card: QRectF):
        """Three quiet numbered chips: add, choose a scene, stack."""
        steps = ("Add frames", "Choose a scene", "Stack")
        font = QFont(self.font())
        font.setPointSize(9)
        font.setWeight(QFont.Weight.DemiBold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.4)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        gap = 8.0
        widths = [metrics.horizontalAdvance(text) + 30.0 for text in steps]
        total = sum(widths) + gap * (len(steps) - 1)
        x = card.center().x() - total / 2.0
        y = card.bottom() - 46.0
        for index, (text, chip_w) in enumerate(zip(steps, widths), start=1):
            chip = QRectF(x, y, chip_w, 25)
            painter.setPen(QPen(QColor(255, 255, 255, 15), 1))
            painter.setBrush(QColor(19, 21, 25, 230))
            painter.drawRoundedRect(chip, 12, 12)
            painter.setPen(QColor(ACCENT))
            painter.drawText(
                chip.adjusted(11, 0, 0, 0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                str(index))
            painter.setPen(QColor("#9a9da7"))
            painter.drawText(
                chip.adjusted(21, 0, -10, 0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                text)
            x += chip_w + gap

    def _paint_strokes(self, painter: QPainter, rect: QRectF):
        strokes = self._strokes + ([self._current] if self._current else [])
        if not strokes:
            return
        scale = self.scale()
        painter.save()
        painter.setClipRect(rect)
        pen = QPen(QColor(255, 96, 96, 175), max(2.0, self._brush * scale),
                   Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                   Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for stroke in strokes:
            if not stroke:
                continue
            if len(stroke) == 1:
                point = self._to_widget(*stroke[0])
                painter.drawPoint(point)
                continue
            path = QPainterPath(self._to_widget(*stroke[0]))
            for x, y in stroke[1:]:
                path.lineTo(self._to_widget(x, y))
            painter.drawPath(path)
        painter.restore()

    def _paint_crop(self, painter: QPainter, rect: QRectF):
        crop_rect = self._crop_display_rect()
        if crop_rect is None:
            return
        if self._crop_mode or self._crop is not None:
            shade = QColor(0, 0, 0, 120)
            painter.fillRect(QRectF(rect.left(), rect.top(),
                                    rect.width(), crop_rect.top() - rect.top()), shade)
            painter.fillRect(QRectF(rect.left(), crop_rect.bottom(),
                                    rect.width(), rect.bottom() - crop_rect.bottom()), shade)
            painter.fillRect(QRectF(rect.left(), crop_rect.top(),
                                    crop_rect.left() - rect.left(),
                                    crop_rect.height()), shade)
            painter.fillRect(QRectF(crop_rect.right(), crop_rect.top(),
                                    rect.right() - crop_rect.right(),
                                    crop_rect.height()), shade)
        painter.setPen(QPen(QColor(ACCENT), 1.3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(crop_rect)
        if self._crop_mode and crop_rect.width() > 24 and crop_rect.height() > 24:
            # Rule-of-thirds guides: the horizon and the Milky Way core are
            # easier to place against them than against a blank rectangle.
            painter.setPen(QPen(QColor(255, 255, 255, 80), 1))
            for fraction in (1.0 / 3.0, 2.0 / 3.0):
                x = crop_rect.left() + crop_rect.width() * fraction
                y = crop_rect.top() + crop_rect.height() * fraction
                painter.drawLine(QPointF(x, crop_rect.top()),
                                 QPointF(x, crop_rect.bottom()))
                painter.drawLine(QPointF(crop_rect.left(), y),
                                 QPointF(crop_rect.right(), y))
        if self._crop_mode:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(ACCENT))
            handle = 4.0
            for point in (crop_rect.topLeft(), crop_rect.topRight(),
                          crop_rect.bottomLeft(), crop_rect.bottomRight()):
                painter.drawRect(QRectF(point.x() - handle, point.y() - handle,
                                        handle * 2, handle * 2))

    def _paint_compare_divider(self, painter: QPainter, rect: QRectF):
        split_x = rect.left() + rect.width() * self._split
        painter.setPen(QPen(QColor(255, 255, 255, 150), 1))
        painter.drawLine(QPointF(split_x, rect.top()), QPointF(split_x, rect.bottom()))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 26, 34, 235))
        painter.drawEllipse(QPointF(split_x, rect.center().y()), 11, 20)
        painter.setBrush(QColor(ACCENT))
        for dx in (-3.0, 3.0):
            painter.drawEllipse(QPointF(split_x + dx, rect.center().y()), 1.7, 1.7)
        font = QFont(self.font())
        font.setPointSize(9)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(255, 255, 255, 190))
        painter.drawText(QRectF(rect.left() + 12, rect.top() + 10, 90, 20),
                         Qt.AlignmentFlag.AlignLeft, "BEFORE")
        painter.drawText(QRectF(rect.right() - 102, rect.top() + 10, 90, 20),
                         Qt.AlignmentFlag.AlignRight, "AFTER")

    def _paint_brush_cursor(self, painter: QPainter):
        if self._hover is None:
            return
        point = self._to_widget(self._hover.x(), self._hover.y())
        radius = max(3.0, self._brush * self.scale() / 2.0)
        colour = (QColor(255, 110, 110) if self._erase_gesture
                  else QColor(240, 180, 92))
        painter.setPen(QPen(QColor(0, 0, 0, 160), 2.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(point, radius + 1, radius + 1)
        painter.setPen(QPen(colour, 1.2))
        painter.drawEllipse(point, radius, radius)

    def _paint_pick_hint(self, painter: QPainter):
        font = QFont(self.font())
        font.setPointSize(10)
        painter.setFont(font)
        text = "Click a neutral sky patch"
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 20
        rect = QRectF(self.width() / 2.0 - width / 2.0, 14, width, 24)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 20, 27, 230))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor(ACCENT_SOFT))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_hud(self, painter: QPainter, rect: QRectF):
        scale = self.scale()
        text = f"{'Fit' if self._fit else 'Zoom'}  ·  {scale * 100:.0f}%"
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 16
        box = QRectF(rect.left() + 8, rect.bottom() - 28, width, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(8, 11, 16, 205))
        painter.drawRoundedRect(box, 6, 6)
        painter.setPen(QColor(TEXT_DIM))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        if self._detail_short:
            painter.setPen(QColor(MUTED))
            painter.drawText(QRectF(rect.left() + 8, rect.top() + 8, rect.width() - 16, 20),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                             self._detail_short)
