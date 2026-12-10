"""Reusable inspector widgets: sections, compact sliders, curve editor."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .help import HelpButton, help_tooltip
from .theme import ACCENT, ACCENT_DARK, ACCENT_SOFT, BG, BORDER, BORDER_SOFT, MUTED, PANEL, PANEL_ALT, TEXT, TEXT_DIM


class ElidedLabel(QLabel):
    """Single-line label that shortens itself instead of clipping mid-word."""

    def __init__(self, text: str = "", parent=None):
        super().__init__("", parent)
        self._full = ""
        self.setFullText(text)

    def setFullText(self, text: str) -> None:  # noqa: N802 - local API
        self._full = text
        self.setToolTip(text)
        self._apply_elide()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt override
        self.setFullText(text)

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self) -> None:
        if not self._full:
            super().setText("")
            return
        width = max(0, self.width() - 2)
        elided = self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideRight, width)
        super().setText(elided)


class _NoWheelSlider(QSlider):
    """Hairline slider that only reacts to the wheel when it has focus.

    The track, fill and handle are painted by hand so that bipolar controls
    (exposure, contrast, …) grow their accent from the neutral centre instead
    of from the left edge, which reads much more like a photo editor.
    """

    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self._bipolar = False
        self._neutral = 0.5
        self._hover = False
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_bipolar(self, bipolar: bool, neutral: float = 0.5) -> None:
        self._bipolar = bool(bipolar)
        self._neutral = max(0.0, min(1.0, float(neutral)))
        self.update()

    def is_bipolar(self) -> bool:
        return self._bipolar

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    def enterEvent(self, event):  # noqa: N802 - Qt API
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):  # noqa: N802 - Qt API
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        width = float(self.width())
        height = float(self.height())
        handle_radius = 5.0
        left = handle_radius + 2.0
        right = width - handle_radius - 2.0
        if right <= left:
            return

        span = max(1, self.maximum() - self.minimum())
        frac = (self.value() - self.minimum()) / float(span)
        handle_x = left + (right - left) * frac
        centre_y = height / 2.0
        enabled = self.isEnabled()

        track = QColor("#2b2c33") if enabled else QColor("#222327")
        active = QColor(ACCENT) if enabled else QColor("#3b3c43")

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track)
        painter.drawRoundedRect(
            QRectF(left, centre_y - 1.5, right - left, 3.0), 1.5, 1.5)

        bipolar = self._bipolar
        origin = left
        if bipolar:
            origin = left + (right - left) * self._neutral
        if abs(handle_x - origin) > 0.5:
            painter.setBrush(active)
            painter.drawRoundedRect(
                QRectF(min(origin, handle_x), centre_y - 1.5,
                       abs(handle_x - origin), 3.0), 1.5, 1.5)

        if bipolar:
            painter.setPen(
                QPen(QColor("#4a4c55" if enabled else "#303138"), 1.0))
            painter.drawLine(
                QPointF(origin, centre_y - 5.0),
                QPointF(origin, centre_y + 5.0))

        if self.isSliderDown():
            handle = QColor(ACCENT_SOFT)
            border = QColor(ACCENT_DARK)
        elif self._hover:
            handle = QColor("#ffffff")
            border = QColor(ACCENT_DARK)
        else:
            handle = QColor("#f4f4f6" if enabled else "#585b64")
            border = QColor("#0d0e10" if enabled else "#15161a")

        painter.setPen(QPen(border, 2.0))
        painter.setBrush(handle)
        painter.drawEllipse(
            QPointF(handle_x, centre_y), handle_radius, handle_radius)


def _chevron_icon(expanded: bool) -> QIcon:
    """Small high-DPI chevron for collapsible section headers."""
    size = 18
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor("#7c7f89"), 2.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    if expanded:
        points = [QPointF(4.5, 6.5), QPointF(9.0, 11.0), QPointF(13.5, 6.5)]
    else:
        points = [QPointF(6.5, 4.5), QPointF(11.0, 9.0), QPointF(6.5, 13.5)]
    painter.drawPolyline(points)
    painter.end()
    pix.setDevicePixelRatio(2.0)
    return QIcon(pix)


class Divider(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("separator")
        self.setFixedHeight(1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)


class Section(QFrame):
    """Flat collapsible section with an uppercase header and hairline rule."""

    def __init__(self, title: str, topic: str = "", expanded: bool = True,
                 parent=None, rule: bool = True):
        super().__init__(parent)
        self.setObjectName("section")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(2, 9, 2, 11)
        outer.setSpacing(8)

        if rule:
            line = QFrame()
            line.setObjectName("sectionRule")
            line.setFixedHeight(1)
            outer.addWidget(line)

        head = QHBoxLayout()
        head.setSpacing(4)
        head.setContentsMargins(0, 2, 0, 0)
        self.header = QToolButton()
        self.header.setObjectName("sectionHeader")
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setIconSize(QSize(9, 9))
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding,
                                  QSizePolicy.Policy.Fixed)
        self._title = title.upper()
        self.header.clicked.connect(self._toggle)
        self.header.setAccessibleName(f"{title} section")
        self.header.setToolTip(f"Show or hide {title.lower()}")
        head.addWidget(self.header, 1)
        if topic:
            head.addWidget(HelpButton(topic))
        self._help = topic
        outer.addLayout(head)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 1, 0, 0)
        self.body_layout.setSpacing(9)
        outer.addWidget(self.body)

        self._expanded = expanded
        self._update_header()
        self.body.setVisible(expanded)

    def _update_header(self):
        self.header.setText(self._title)
        self.header.setIcon(_chevron_icon(self._expanded))

    def _toggle(self):
        self.set_expanded(self.header.isChecked())

    def set_expanded(self, flag: bool):
        self._expanded = bool(flag)
        self.header.setChecked(self._expanded)
        self.body.setVisible(self._expanded)
        self._update_header()

    def add(self, widget: QWidget):
        self.body_layout.addWidget(widget)

    def add_layout(self, layout):
        self.body_layout.addLayout(layout)


class ComboField(QWidget):
    changed = Signal(str)

    def __init__(self, label: str, topic: str, options: dict[str, str],
                 tips: dict[str, str] | None = None, parent=None):
        super().__init__(parent)
        self._loading = False
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        text = QLabel(label)
        text.setStyleSheet(f"color: {TEXT_DIM}; font-size: 12px;")
        row.addWidget(text, 0)
        if topic:
            row.addWidget(HelpButton(topic), 0)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(132)
        self.combo.setMinimumContentsLength(9)
        self.combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setSizePolicy(QSizePolicy.Policy.Expanding,
                                 QSizePolicy.Policy.Fixed)
        self.combo.setAccessibleName(label)
        if topic:
            self.combo.setToolTip(help_tooltip(topic, label))
        self.set_options(options, tips)
        self.combo.currentIndexChanged.connect(self._emit)
        row.addWidget(self.combo, 1)

    def set_options(self, options: dict[str, str],
                    tips: dict[str, str] | None = None):
        current = self.combo.currentData() if self.combo.count() else None
        self._loading = True
        self.combo.clear()
        for key, label in options.items():
            self.combo.addItem(label, key)
            if tips and key in tips:
                self.combo.setItemData(
                    self.combo.count() - 1, tips[key], Qt.ItemDataRole.ToolTipRole)
        if current is not None:
            self.set_key(str(current))
        self._loading = False

    def _emit(self, *_):
        if not self._loading:
            self.changed.emit(self.key())

    def key(self) -> str:
        data = self.combo.currentData()
        return str(data) if data is not None else ""

    def set_key(self, key: str):
        idx = self.combo.findData(key)
        if idx >= 0:
            self._loading = True
            self.combo.setCurrentIndex(idx)
            self._loading = False

    def set_label(self, text: str):
        # The first layout item is always the label.
        item = self.layout().itemAt(0)
        if item is not None and item.widget() is not None:
            item.widget().setText(text)


class SliderField(QWidget):
    """Label + help + numeric read-out on one line, slider underneath."""

    changed = Signal(float)

    def __init__(self, label: str, topic: str, minimum: float, maximum: float,
                 value: float = 0.0, *, step: float = 1.0, decimals: int = 0,
                 suffix: str = "", default: float | None = None, parent=None):
        super().__init__(parent)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.step = float(step) if step else 0.0
        self.decimals = int(decimals)
        self._default = float(value if default is None else default)
        self._loading = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        top = QHBoxLayout()
        top.setSpacing(5)
        self.label = QLabel(label)
        self.label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 12px;")
        top.addWidget(self.label, 0)
        if topic:
            top.addWidget(HelpButton(topic), 0)
        top.addStretch(1)

        self.reset_button = QToolButton()
        self.reset_button.setText("↺")
        self.reset_button.setToolTip("Reset to default")
        self.reset_button.setAccessibleName(f"Reset {label}")
        self.reset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_button.setFixedSize(20, 20)
        self.reset_button.clicked.connect(self.reset)
        top.addWidget(self.reset_button, 0)

        self.value_box = QDoubleSpinBox()
        self.value_box.setObjectName("valueBox")
        self.value_box.setDecimals(self.decimals)
        self.value_box.setRange(self.minimum, self.maximum)
        self.value_box.setSingleStep(self.step or 1.0)
        self.value_box.setSuffix(suffix)
        self.value_box.setButtonSymbols(
            QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.value_box.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.value_box.setKeyboardTracking(False)
        self.value_box.setFixedWidth(66)
        self.value_box.setAccessibleName(label)
        self.value_box.setToolTip(f"{label}: type an exact value")
        editor = self.value_box.lineEdit()
        if editor is not None:
            # Qt's internal editor is a child QLineEdit; name it too so the
            # accessibility audit does not see an anonymous text field.
            editor.setAccessibleName(label)
            editor.setToolTip(f"{label}: type an exact value")
        self.value_box.editingFinished.connect(self._from_box)
        top.addWidget(self.value_box, 0)
        outer.addLayout(top)

        self.slider = _NoWheelSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setSingleStep(10)
        self.slider.setPageStep(50)
        self.slider.setAccessibleName(f"{label} slider")
        if topic:
            self.slider.setToolTip(help_tooltip(topic, label))
        bipolar = self.minimum < 0.0 < self.maximum
        neutral = ((0.0 - self.minimum) / (self.maximum - self.minimum)
                   if self.maximum > self.minimum else 0.5)
        self.slider.set_bipolar(bipolar, neutral)
        self.slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.slider.valueChanged.connect(self._from_slider)
        outer.addWidget(self.slider)

        self.label.mouseDoubleClickEvent = self._label_double_click  # type: ignore
        self.set_value(value)

    # ------------------------------------------------------------- mapping
    def _to_slider(self, value: float) -> int:
        if self.maximum <= self.minimum:
            return 0
        frac = (value - self.minimum) / (self.maximum - self.minimum)
        return int(round(max(0.0, min(1.0, frac)) * 1000))

    def _from_slider_value(self, pos: int) -> float:
        value = self.minimum + (self.maximum - self.minimum) * (pos / 1000.0)
        if self.step > 0:
            value = round(value / self.step) * self.step
            if self.decimals == 0:
                value = float(round(value))
        return max(self.minimum, min(self.maximum, value))

    def value(self) -> float:
        return float(self.value_box.value())

    def set_value(self, value: float, emit: bool = False):
        value = max(self.minimum, min(self.maximum, float(value)))
        self._loading = True
        self.value_box.setValue(value)
        self.slider.setValue(self._to_slider(value))
        self._loading = False
        enabled = abs(value - self._default) > 1e-9
        self.reset_button.setEnabled(enabled)
        self.reset_button.setStyleSheet(
            f"color: {ACCENT if enabled else '#4b5667'}; padding: 0px;")
        if emit:
            self.changed.emit(self.value())

    def reset(self):
        self.set_value(self._default)
        if not self._loading:
            self.changed.emit(self.value())

    @property
    def default(self) -> float:
        return self._default

    def _from_slider(self, pos: int):
        if self._loading:
            return
        value = self._from_slider_value(pos)
        self.set_value(value)
        self.changed.emit(value)

    def _from_box(self):
        if self._loading:
            return
        value = self.value()
        if self.step > 0:
            value = round(value / self.step) * self.step
        self.set_value(value)
        self.changed.emit(self.value())

    def _label_double_click(self, event):  # noqa: N802 - assigned to a Qt hook
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset()


class ToggleField(QWidget):
    changed = Signal(bool)

    def __init__(self, label: str, topic: str, checked: bool = False,
                 parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        self.check = QCheckBox(label)
        self.check.setChecked(checked)
        self.check.setAccessibleName(label)
        if topic:
            self.check.setToolTip(help_tooltip(topic, label))
        self.check.toggled.connect(self._emit)
        row.addWidget(self.check, 1)
        if topic:
            row.addWidget(HelpButton(topic), 0)

    def _emit(self, value: bool):
        self.changed.emit(bool(value))

    def isChecked(self) -> bool:  # noqa: N802 - Qt naming
        return self.check.isChecked()

    def setChecked(self, value: bool):  # noqa: N802 - Qt naming
        self.check.setChecked(bool(value))


class SegmentedControl(QWidget):
    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], topic: str = "",
                 parent=None):
        super().__init__(parent)
        self.setObjectName("segmented")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 2, 3, 2)
        row.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QPushButton] = {}
        for key, label in options:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setProperty("segment", True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setMinimumWidth(button.sizeHint().width())
            button.setAccessibleName(label)
            if topic:
                button.setToolTip(help_tooltip(topic, label))
            button.clicked.connect(lambda _=False, k=key: self._selected(k))
            self._group.addButton(button)
            self._buttons[key] = button
            row.addWidget(button)
        if topic:
            row.addWidget(HelpButton(topic))
        row.addStretch(1)
        if self._buttons:
            next(iter(self._buttons.values())).setChecked(True)

    def _selected(self, key: str):
        self.changed.emit(key)

    def key(self) -> str:
        for key, button in self._buttons.items():
            if button.isChecked():
                return key
        return ""

    def set_key(self, key: str):
        button = self._buttons.get(key)
        if button is not None:
            button.setChecked(True)

    def set_option_enabled(self, key: str, enabled: bool):
        button = self._buttons.get(key)
        if button is not None:
            button.setEnabled(bool(enabled))

    def option_enabled(self, key: str) -> bool:
        button = self._buttons.get(key)
        return bool(button is not None and button.isEnabled())


class ToneCurve(QWidget):
    """Small interactive luminance curve editor."""

    changed = Signal(list)

    PAD = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("Tone curve")
        self.setAccessibleDescription(
            "Drag the control points to shape the luminance curve.")
        self._points: list[list[float]] = [[0.0, 0.0], [1.0, 1.0]]
        self._drag = -1
        self._hover = -1

    # ---------------------------------------------------------------- data
    def points(self) -> list[list[float]]:
        return [list(p) for p in self._points]

    def set_points(self, points):
        cleaned: list[list[float]] = []
        for point in points or []:
            try:
                x = max(0.0, min(1.0, float(point[0])))
                y = max(0.0, min(1.0, float(point[1])))
            except (TypeError, ValueError, IndexError):
                continue
            cleaned.append([x, y])
        cleaned.sort(key=lambda p: p[0])
        if not cleaned:
            cleaned = [[0.0, 0.0], [1.0, 1.0]]
        if cleaned[0][0] > 0.0:
            cleaned.insert(0, [0.0, cleaned[0][1]])
        if cleaned[-1][0] < 1.0:
            cleaned.append([1.0, cleaned[-1][1]])
        deduped: list[list[float]] = []
        for point in cleaned:
            if deduped and abs(point[0] - deduped[-1][0]) < 1e-4:
                deduped[-1] = point
            else:
                deduped.append(point)
        self._points = deduped
        self.update()

    def reset(self):
        self.set_points([[0.0, 0.0], [1.0, 1.0]])
        self.changed.emit(self.points())

    # ------------------------------------------------------------- painting
    def paintEvent(self, event):  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.PAD, self.PAD,
                      max(1, self.width() - 2 * self.PAD),
                      max(1, self.height() - 2 * self.PAD))
        painter.fillRect(self.rect(), QColor(BG))
        painter.fillRect(rect, QColor("#0d131b"))

        grid_pen = QPen(QColor(BORDER_SOFT))
        grid_pen.setWidth(1)
        painter.setPen(grid_pen)
        for i in range(1, 4):
            x = rect.left() + rect.width() * i / 4
            y = rect.top() + rect.height() * i / 4
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

        painter.setPen(QPen(QColor("#2b3644"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(rect.bottomLeft(), rect.topRight())

        path = QPainterPath()
        for i in range(129):
            x = i / 128.0
            y = self._evaluate(x)
            point = self._to_widget(x, y, rect)
            if i == 0:
                path.moveTo(point)
            else:
                path.lineTo(point)
        painter.setPen(QPen(QColor(ACCENT), 2.0))
        painter.drawPath(path)

        for i, (x, y) in enumerate(self._points):
            point = self._to_widget(x, y, rect)
            radius = 5.0 if i == self._hover else 4.0
            painter.setPen(QPen(QColor(BG), 1.5))
            painter.setBrush(QColor(ACCENT if i != self._drag else "#ffe0a8"))
            painter.drawEllipse(point, radius, radius)
        painter.end()

    def _evaluate(self, x: float) -> float:
        pts = self._points
        if not pts:
            return x
        if x <= pts[0][0]:
            return pts[0][1]
        for i in range(1, len(pts)):
            x0, y0 = pts[i - 1]
            x1, y1 = pts[i]
            if x <= x1:
                if x1 - x0 < 1e-9:
                    return y1
                t = (x - x0) / (x1 - x0)
                return y0 + (y1 - y0) * t
        return pts[-1][1]

    def _rect(self) -> QRectF:
        return QRectF(self.PAD, self.PAD,
                      max(1, self.width() - 2 * self.PAD),
                      max(1, self.height() - 2 * self.PAD))

    def _to_widget(self, x: float, y: float, rect: QRectF | None = None) -> QPointF:
        rect = rect or self._rect()
        return QPointF(rect.left() + x * rect.width(),
                       rect.bottom() - y * rect.height())

    def _from_widget(self, pos) -> tuple[float, float]:
        rect = self._rect()
        x = (pos.x() - rect.left()) / max(1.0, rect.width())
        y = (rect.bottom() - pos.y()) / max(1.0, rect.height())
        return max(0.0, min(1.0, x)), max(0.0, min(1.0, y))

    # ---------------------------------------------------------------- mouse
    def _nearest(self, pos) -> int:
        best = -1
        best_dist = 12.0
        for i, (x, y) in enumerate(self._points):
            point = self._to_widget(x, y)
            dist = math.hypot(point.x() - pos.x(), point.y() - pos.y())
            if dist < best_dist:
                best = i
                best_dist = dist
        return best

    def mousePressEvent(self, event):  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.RightButton:
            index = self._nearest(event.position())
            if 0 < index < len(self._points) - 1:
                del self._points[index]
                self.update()
                self.changed.emit(self.points())
            return
        index = self._nearest(event.position())
        self._drag = index
        if index >= 0:
            self.update()

    def mouseDoubleClickEvent(self, event):  # noqa: N802 - Qt API
        x, y = self._from_widget(event.position())
        if 0.0 < x < 1.0:
            self._points.append([x, y])
            self._points.sort(key=lambda p: p[0])
            self._drag = self._nearest(event.position())
            self._emit_points()

    def mouseMoveEvent(self, event):  # noqa: N802 - Qt API
        if self._drag < 0:
            hover = self._nearest(event.position())
            if hover != self._hover:
                self._hover = hover
                self.update()
            return
        x, y = self._from_widget(event.position())
        points = self._points
        if self._drag == 0:
            x = 0.0
        elif self._drag == len(points) - 1:
            x = 1.0
        else:
            lower = points[self._drag - 1][0] + 1e-3
            upper = points[self._drag + 1][0] - 1e-3
            x = max(lower, min(upper, x))
        points[self._drag] = [x, y]
        self.update()
        self.changed.emit(self.points())

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt API
        if self._drag >= 0:
            self._drag = -1
            self.update()
            self.changed.emit(self.points())

    def leaveEvent(self, event):  # noqa: N802 - Qt API
        self._hover = -1
        self.update()

    def _emit_points(self):
        self.update()
        self.changed.emit(self.points())


class HistogramView(QWidget):
    """RGB + luminance histogram drawn from normalized count arrays."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(78)
        self.setMaximumHeight(96)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Histogram")
        self.setAccessibleDescription(
            "Red, green, blue and luminance distribution of the developed image.")
        self._data: dict[str, np.ndarray] = {}

    def set_histogram(self, data: dict | None):
        self._data = data or {}
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.fillRect(rect, QColor(BG))
        painter.setPen(QPen(QColor(BORDER_SOFT), 1))
        painter.drawRoundedRect(rect, 7, 7)

        if not self._data:
            inner = rect.adjusted(5, 6, -5, -6)
            painter.setPen(QPen(QColor(BORDER_SOFT), 1))
            for frac in (0.25, 0.5, 0.75):
                x = inner.left() + inner.width() * frac
                painter.drawLine(QPointF(x, inner.top()),
                                 QPointF(x, inner.bottom()))
            painter.setPen(QPen(QColor("#26272c"), 1))
            painter.drawLine(QPointF(inner.left(), inner.bottom()),
                             QPointF(inner.right(), inner.bottom()))
            painter.setPen(QColor(MUTED))
            font = QFont(self.font())
            font.setPointSize(9)
            painter.setFont(font)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Histogram")
            painter.end()
            return

        inner = rect.adjusted(5, 6, -5, -6)
        colours = {"r": QColor(255, 105, 105, 120),
                   "g": QColor(100, 225, 140, 110),
                   "b": QColor(105, 155, 255, 135)}
        for key in ("r", "g", "b"):
            counts = self._data.get(key)
            if counts is None or len(counts) == 0:
                continue
            path = QPainterPath()
            n = len(counts)
            path.moveTo(inner.left(), inner.bottom())
            for i, value in enumerate(counts):
                x = inner.left() + inner.width() * i / max(1, n - 1)
                y = inner.bottom() - inner.height() * float(value)
                path.lineTo(x, y)
            path.lineTo(inner.right(), inner.bottom())
            path.closeSubpath()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colours[key])
            painter.drawPath(path)

        luma = self._data.get("luma")
        if luma is not None and len(luma):
            path = QPainterPath()
            n = len(luma)
            for i, value in enumerate(luma):
                x = inner.left() + inner.width() * i / max(1, n - 1)
                y = inner.bottom() - inner.height() * float(value)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(QColor(235, 240, 248, 150), 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        painter.end()


class Pill(QLabel):
    def __init__(self, text: str = "", accent: bool = False, parent=None):
        super().__init__(text, parent)
        self.setObjectName("accentBadge" if accent else "badge")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)


def small_button(text: str, tooltip: str = "", flat: bool = True) -> QPushButton:
    button = QPushButton(text)
    button.setProperty("flat", flat)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip.splitlines()[0])
    else:
        button.setAccessibleName(text.replace("&", "").strip())
    return button


def gradient_rule() -> QWidget:
    widget = QWidget()
    widget.setFixedHeight(1)
    widget.setStyleSheet(
        f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
        f" stop:0 rgba(0,0,0,0), stop:0.5 {ACCENT_DARK}, stop:1 rgba(0,0,0,0));")
    return widget


# Keep a couple of palette names importable for ad-hoc widgets.
__all__ = [
    "Section", "ComboField", "SliderField", "ToggleField", "SegmentedControl",
    "ToneCurve", "HistogramView", "Pill", "Divider", "small_button",
    "gradient_rule", "PANEL", "PANEL_ALT", "BORDER", "TEXT",
]
