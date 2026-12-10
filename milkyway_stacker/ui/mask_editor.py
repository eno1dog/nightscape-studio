"""Interactive sky-region mask editor: boundary line, gradient, or brush."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..imageops import resize
from ..mask import SkyMask
from .theme import ACCENT, BG, BORDER, DANGER, TEXT


def _qimage(rgb8: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(rgb8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, arr.strides[0],
                  QImage.Format.Format_RGB888).copy()


class MaskCanvas(QWidget):
    line_changed = Signal(float)

    def __init__(self, image_rgb8: np.ndarray, mask: SkyMask, parent=None):
        super().__init__(parent)
        self.image = np.ascontiguousarray(image_rgb8)
        self.img_h, self.img_w = self.image.shape[:2]
        self._qimage = _qimage(self.image)

        self.kind = mask.kind if mask.kind in ("all", "boundary", "gradient",
                                               "irregular") else "all"
        self.line = float(np.clip(mask.line, 0.0, 1.0))
        self.gradient = float(np.clip(mask.gradient, 0.0, 0.9))
        if self.kind == "irregular" and mask.small is not None:
            small = resize(mask.small, self.img_w, self.img_h)
            self.small = (small > 127).astype(np.uint8) * 255
        else:
            self.small = np.full((self.img_h, self.img_w), 255, np.uint8)

        self._tool = "boundary"
        self._brush_radius = 40
        self._erase = False
        self._dirty_stroke = False
        self._last_pt: tuple[float, float] | None = None

        self._overlay_arr = np.zeros((self.img_h, self.img_w, 4), np.uint8)
        self._overlay_arr[..., 0] = 255
        self._overlay_arr[..., 1] = 84
        self._overlay_arr[..., 2] = 70
        self._overlay = QImage(self._overlay_arr.data, self.img_w, self.img_h,
                               4 * self.img_w, QImage.Format.Format_RGBA8888)
        self._rebuild_overlay()

        self.setMinimumSize(480, 320)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._hover: QPointF | None = None

    # ------------------------------------------------------------------ view
    def _image_rect(self) -> QRectF:
        margin = 10
        avail = QRectF(self.rect()).adjusted(margin, margin, -margin, -margin)
        if avail.width() <= 1 or avail.height() <= 1:
            return QRectF(0, 0, 1, 1)
        scale = min(avail.width() / self.img_w, avail.height() / self.img_h)
        w = self.img_w * scale
        h = self.img_h * scale
        return QRectF(avail.center().x() - w / 2,
                      avail.center().y() - h / 2, w, h)

    def _to_image(self, pos: QPointF):
        rect = self._image_rect()
        if rect.width() <= 1:
            return None
        x = (pos.x() - rect.x()) / rect.width() * self.img_w
        y = (pos.y() - rect.y()) / rect.height() * self.img_h
        if not (0 <= x < self.img_w and 0 <= y < self.img_h):
            return None
        return x, y

    # -------------------------------------------------------------- settings
    def set_tool(self, tool: str):
        self._tool = tool
        self.setCursor(Qt.CursorShape.SizeVerCursor if tool == "boundary"
                       else Qt.CursorShape.CrossCursor)
        self.update()

    def set_line(self, value: float, emit: bool = False):
        self.line = float(np.clip(value, 0.0, 0.99))
        self._rebuild_overlay()
        self.update()
        if emit:
            self.line_changed.emit(self.line)

    def set_gradient(self, value: float):
        self.gradient = float(np.clip(value, 0.0, 0.9))
        self._rebuild_overlay()
        self.update()

    def set_brush_size(self, radius: int):
        self._brush_radius = max(2, int(radius))
        self.update()

    def set_erase(self, erase: bool):
        self._erase = bool(erase)

    def set_kind(self, kind: str):
        self.kind = kind
        if kind == "irregular":
            self._tool = "brush"
        elif kind in ("boundary", "gradient"):
            self._tool = "boundary"
        self._rebuild_overlay()
        self.update()

    # ------------------------------------------------------------- masking
    def current_mask(self) -> SkyMask:
        if self.kind == "all":
            return SkyMask(kind="all")
        if self.kind == "irregular":
            return SkyMask(kind="irregular", small=self.small.copy())
        return SkyMask(
            kind="gradient" if self.gradient > 0.001 else "boundary",
            line=self.line,
            gradient=self.gradient,
        )

    def clear_brush(self):
        self.small[:] = 255
        self._rebuild_overlay()
        self.update()

    # -------------------------------------------------------------- overlay
    def _rebuild_overlay(self):
        if self.kind == "all":
            self._overlay_arr[..., 3] = 0
        elif self.kind == "irregular":
            alpha = (1.0 - self.small.astype(np.float32) / 255.0) * 130.0
            self._overlay_arr[..., 3] = alpha.astype(np.uint8)
        else:
            ys = np.arange(self.img_h, dtype=np.float32)[:, None]
            line_y = self.line * self.img_h
            grad_h = max(0.0, self.gradient) * self.img_h
            if grad_h <= 0.5:
                fg = (ys >= line_y).astype(np.float32)
            else:
                fg = np.clip((ys - line_y) / grad_h, 0.0, 1.0)
            fg = np.broadcast_to(fg, (self.img_h, self.img_w))
            self._overlay_arr[..., 3] = (fg * 130.0).astype(np.uint8)
        self.update()

    def _paint_circle(self, x: float, y: float, erase: bool, r: int | None = None):
        r = self._brush_radius if r is None else r
        x0 = max(0, int(x - r))
        x1 = min(self.img_w, int(x + r) + 1)
        y0 = max(0, int(y - r))
        y1 = min(self.img_h, int(y + r) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        if not np.any(inside):
            return
        if erase:
            self.small[y0:y1, x0:x1][inside] = 255
            self._overlay_arr[y0:y1, x0:x1, 3][inside] = 0
        else:
            self.small[y0:y1, x0:x1][inside] = 0
            self._overlay_arr[y0:y1, x0:x1, 3][inside] = 130
        self.update()

    def _stroke_to(self, x: float, y: float, erase: bool):
        if self._last_pt is None:
            self._paint_circle(x, y, erase)
        else:
            lx, ly = self._last_pt
            dist = float(np.hypot(x - lx, y - ly))
            step = max(1.0, self._brush_radius * 0.4)
            n = max(1, int(dist / step))
            for i in range(1, n + 1):
                t = i / n
                self._paint_circle(lx + (x - lx) * t, ly + (y - ly) * t, erase)
        self._last_pt = (x, y)

    # ---------------------------------------------------------------- events
    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = self._to_image(QPointF(event.position()))
        if pos is None:
            return
        if self._tool == "boundary":
            self.set_line(pos[1] / self.img_h, emit=True)
        else:
            self._last_pt = None
            erase = self._erase or bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self._stroke_to(pos[0], pos[1], erase)

    def mouseMoveEvent(self, event):
        self._hover = QPointF(event.position())
        if self._tool == "brush":
            pos = self._to_image(self._hover)
            if event.buttons() & Qt.MouseButton.LeftButton and pos is not None:
                erase = self._erase or bool(
                    event.modifiers() & Qt.KeyboardModifier.AltModifier)
                self._stroke_to(pos[0], pos[1], erase)
        elif self._tool == "boundary" and event.buttons() & Qt.MouseButton.LeftButton:
            pos = self._to_image(self._hover)
            if pos is not None:
                self.set_line(pos[1] / self.img_h, emit=True)
        self.update()

    def mouseReleaseEvent(self, event):
        self._last_pt = None
        self.update()

    def leaveEvent(self, event):
        self._hover = None
        self.update()

    # ---------------------------------------------------------------- paint
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor(BG))
        rect = self._image_rect()

        painter.fillRect(rect, QColor("#0a0c10"))
        painter.drawImage(rect, self._qimage)
        if self.kind != "all":
            painter.drawImage(rect, self._overlay)

        if self.kind in ("boundary", "gradient"):
            painter.setPen(QPen(QColor(ACCENT), 1.4, Qt.PenStyle.DashLine))
            y = rect.top() + rect.height() * self.line
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            if self.gradient > 0.001:
                y2 = y + rect.height() * self.gradient
                painter.setPen(QPen(QColor(ACCENT), 1.0, Qt.PenStyle.DotLine))
                painter.drawLine(QPointF(rect.left(), y2), QPointF(rect.right(), y2))

        painter.setPen(QPen(QColor(BORDER), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        if self.kind == "irregular" and self._hover is not None:
            r = self._brush_radius * rect.width() / self.img_w
            painter.setPen(QPen(QColor(TEXT if not self._erase else DANGER), 1.2))
            painter.setBrush(QColor(255, 255, 255, 26))
            painter.drawEllipse(self._hover, r, r)
            painter.setBrush(Qt.BrushStyle.NoBrush)


class _ToolGroup(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(11, 9, 11, 11)
        self.layout.setSpacing(8)
        label = QLabel(title.upper())
        label.setObjectName("sectionTitle")
        self.layout.addWidget(label)


class MaskEditorDialog(QDialog):
    def __init__(self, image_rgb8: np.ndarray, mask: SkyMask, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sky region")
        self.setMinimumSize(980, 660)
        self.resize(1080, 720)

        self.canvas = MaskCanvas(image_rgb8, mask)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        header = QVBoxLayout()
        header.setSpacing(2)
        title = QLabel("Sky region")
        title.setObjectName("title")
        subtitle = QLabel(
            "Tell the stacker where the sky is. Everything outside the sky region is "
            "kept sharp and excluded from star alignment."
        )
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        header.addWidget(title)
        header.addWidget(subtitle)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self.canvas, 1)

        side_widget = QWidget()
        side_widget.setFixedWidth(272)
        side = QVBoxLayout(side_widget)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(10)

        tool_group = _ToolGroup("Mask type")
        self.radio_all = QRadioButton("All sky — no foreground")
        self.radio_boundary = QRadioButton("Boundary / gradient")
        self.radio_brush = QRadioButton("Irregular brush")
        for radio in (self.radio_all, self.radio_boundary, self.radio_brush):
            radio.setCursor(Qt.CursorShape.PointingHandCursor)
            tool_group.layout.addWidget(radio)
        self.group = QButtonGroup(self)
        for i, radio in enumerate((self.radio_all, self.radio_boundary,
                                   self.radio_brush)):
            self.group.addButton(radio, i)
        side.addWidget(tool_group)

        # ---- boundary controls
        self.boundary_box = _ToolGroup("Boundary")
        self.line_value = QLabel()
        self.line_value.setObjectName("hint")
        row = QHBoxLayout()
        row.addWidget(QLabel("Horizon line"))
        row.addStretch(1)
        row.addWidget(self.line_value)
        self.boundary_box.layout.addLayout(row)
        self.line_slider = QSlider(Qt.Orientation.Horizontal)
        self.line_slider.setRange(0, 98)
        self.line_slider.setValue(int(round(self.canvas.line * 100)))
        self.boundary_box.layout.addWidget(self.line_slider)

        self.gradient_value = QLabel()
        self.gradient_value.setObjectName("hint")
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Soft gradient"))
        row2.addStretch(1)
        row2.addWidget(self.gradient_value)
        self.boundary_box.layout.addLayout(row2)
        self.grad_slider = QSlider(Qt.Orientation.Horizontal)
        self.grad_slider.setRange(0, 45)
        self.grad_slider.setValue(int(round(self.canvas.gradient * 100)))
        self.boundary_box.layout.addWidget(self.grad_slider)
        hint = QLabel("Drag the line directly on the image.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        self.boundary_box.layout.addWidget(hint)
        side.addWidget(self.boundary_box)

        # ---- brush controls
        self.brush_box = _ToolGroup("Brush")
        self.size_value = QLabel()
        self.size_value.setObjectName("hint")
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Brush size"))
        row3.addStretch(1)
        row3.addWidget(self.size_value)
        self.brush_box.layout.addLayout(row3)
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setRange(4, 220)
        self.size_slider.setValue(40)
        self.brush_box.layout.addWidget(self.size_slider)

        self.erase_button = QPushButton("Erase sky")
        self.erase_button.setCheckable(True)
        self.erase_button.setToolTip("Hold ⌥ Option while painting to erase")
        self.brush_box.layout.addWidget(self.erase_button)
        clear_button = QPushButton("Reset to all sky")
        clear_button.clicked.connect(self.canvas.clear_brush)
        self.brush_box.layout.addWidget(clear_button)
        hint = QLabel(
            "Drag over the ground to exclude it. Hold ⌥ Option to restore sky."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        self.brush_box.layout.addWidget(hint)
        side.addWidget(self.brush_box)
        side.addStretch(1)

        body.addWidget(side_widget)
        root.addLayout(body, 1)

        footer = QHBoxLayout()
        note = QLabel("The sky region is saved with your session.")
        note.setObjectName("hint")
        footer.addWidget(note)
        footer.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        apply_btn = QPushButton("Apply sky region")
        apply_btn.setProperty("accent", True)
        apply_btn.clicked.connect(self.accept)
        footer.addWidget(cancel)
        footer.addWidget(apply_btn)
        root.addLayout(footer)

        # ---- state + wiring
        if self.canvas.kind == "irregular":
            self.radio_brush.setChecked(True)
        elif self.canvas.kind in ("boundary", "gradient"):
            self.radio_boundary.setChecked(True)
        else:
            self.radio_all.setChecked(True)

        self.group.idToggled.connect(self._type_changed)
        self.line_slider.valueChanged.connect(self._line_slider_changed)
        self.grad_slider.valueChanged.connect(self._grad_slider_changed)
        self.size_slider.valueChanged.connect(self._size_changed)
        self.erase_button.toggled.connect(self.canvas.set_erase)
        self.canvas.line_changed.connect(self._canvas_line_changed)

        self._line_slider_changed(self.line_slider.value())
        self._grad_slider_changed(self.grad_slider.value())
        self._size_changed(self.size_slider.value())
        self._type_changed()

    # ------------------------------------------------------------- handlers
    def _type_changed(self, *_):
        if self.radio_all.isChecked():
            self.canvas.set_kind("all")
            self.canvas.set_tool("boundary")
        elif self.radio_boundary.isChecked():
            self.canvas.set_kind("gradient" if self.canvas.gradient > 0.001
                                 else "boundary")
            self.canvas.set_tool("boundary")
        else:
            self.canvas.set_kind("irregular")
            self.canvas.set_tool("brush")
        self.boundary_box.setEnabled(self.radio_boundary.isChecked())
        self.brush_box.setEnabled(self.radio_brush.isChecked())

    def _line_slider_changed(self, value: int):
        self.line_value.setText(f"{value}% of height")
        self.canvas.set_line(value / 100.0)

    def _grad_slider_changed(self, value: int):
        self.gradient_value.setText(f"{value}%")
        self.canvas.set_gradient(value / 100.0)
        if self.radio_boundary.isChecked():
            self.canvas.set_kind("gradient" if value > 0 else "boundary")

    def _size_changed(self, value: int):
        self.size_value.setText(f"{value} px")
        self.canvas.set_brush_size(value)

    def _canvas_line_changed(self, value: float):
        self.line_slider.blockSignals(True)
        self.line_slider.setValue(int(round(value * 100)))
        self.line_slider.blockSignals(False)
        self.line_value.setText(f"{int(round(value * 100))}% of height")

    # ------------------------------------------------------------------ api
    def mask(self) -> SkyMask:
        return self.canvas.current_mask()


def edit_mask(image_rgb8: np.ndarray, mask: SkyMask, parent=None) -> SkyMask | None:
    dialog = MaskEditorDialog(image_rgb8, mask, parent)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.mask()
    return None
