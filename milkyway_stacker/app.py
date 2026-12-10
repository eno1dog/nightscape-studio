"""Application entry point for Nightscape Studio."""

from __future__ import annotations

import os
import sys

import numpy as np

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QApplication

from .config import APP_NAME, APP_VERSION, ORG_NAME
from .ui.main_window import MainWindow
from .ui.theme import apply_theme


def make_icon(size: int = 512) -> QIcon:
    """Draw a simple nightscape icon so the app has an identity."""
    import math

    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # rounded dark tile
    path = QPainterPath()
    path.addRoundedRect(8, 8, size - 16, size - 16,
                        size * 0.22, size * 0.22)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#0d1118"))
    painter.drawPath(path)
    painter.setClipPath(path)

    # soft Milky Way ribbon, generated as a 2-D gaussian band
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx - size / 2.0) / size
    dy = (yy - size / 2.0) / size
    ang = math.radians(-38.0)
    u = dx * math.cos(ang) + dy * math.sin(ang)
    v = -dx * math.sin(ang) + dy * math.cos(ang)
    core = np.exp(-(v / 0.105) ** 2) * np.exp(-(u / 0.60) ** 4)
    halo = np.exp(-(v / 0.30) ** 2) * np.exp(-(u / 0.80) ** 4)
    lane = 1.0 - 0.55 * np.exp(-((v + 0.016) / 0.018) ** 2) \
        * np.exp(-(u / 0.42) ** 2)
    core = np.clip(core * lane, 0.0, 1.0)

    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[..., 0] = 198
    rgba[..., 1] = 210
    rgba[..., 2] = 238
    rgba[..., 3] = np.clip(halo * 26 + core * 205, 0, 255).astype(np.uint8)
    ribbon = QImage(rgba.data, size, size, 4 * size,
                    QImage.Format.Format_RGBA8888).copy()
    painter.drawImage(0, 0, ribbon)

    # warm amber horizon glow near the bottom
    glow = np.exp(-((yy - 0.885 * size) / (0.035 * size)) ** 2)
    horizon = np.zeros((size, size, 4), np.uint8)
    horizon[..., 0] = 240
    horizon[..., 1] = 180
    horizon[..., 2] = 92
    horizon[..., 3] = np.clip(glow * 58, 0, 255).astype(np.uint8)
    h_img = QImage(horizon.data, size, size, 4 * size,
                   QImage.Format.Format_RGBA8888).copy()
    painter.drawImage(0, 0, h_img)

    # stars — a few bright ones with diffraction spikes
    stars = [
        (0.20, 0.21, 0.027, 255, True), (0.33, 0.12, 0.011, 210, False),
        (0.72, 0.17, 0.017, 235, False), (0.84, 0.31, 0.024, 255, True),
        (0.24, 0.45, 0.010, 195, False), (0.63, 0.47, 0.013, 215, False),
        (0.44, 0.66, 0.018, 235, False), (0.79, 0.71, 0.012, 205, False),
        (0.16, 0.79, 0.015, 220, False), (0.56, 0.86, 0.009, 185, False),
        (0.89, 0.55, 0.009, 180, False), (0.37, 0.29, 0.009, 190, False),
        (0.68, 0.83, 0.008, 175, False), (0.50, 0.33, 0.007, 170, False),
    ]
    painter.setPen(Qt.PenStyle.NoPen)
    for x, y, r, alpha, spike in stars:
        center = QPointF(x * size, y * size)
        radius = r * size
        if spike:
            painter.setPen(QPen(QColor(225, 240, 255, alpha // 2), max(1.0, size * 0.006)))
            painter.drawLine(QPointF(center.x() - radius * 2.4, center.y()),
                             QPointF(center.x() + radius * 2.4, center.y()))
            painter.drawLine(QPointF(center.x(), center.y() - radius * 2.4),
                             QPointF(center.x(), center.y() + radius * 2.4))
            painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(238, 245, 255, alpha))
        painter.drawEllipse(center, radius, radius)

    # thin inner border
    painter.setClipping(False)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(255, 255, 255, 18), max(1.0, size * 0.004)))
    painter.drawPath(path)

    painter.end()
    return QIcon(pix)


def is_recipe(path: str) -> bool:
    low = path.lower()
    return low.endswith(".nsp") or low.endswith(".mws.json")


class StackerApplication(QApplication):
    """QApplication that accepts images and recipes from Finder."""

    def __init__(self, argv):
        super().__init__(argv)
        self.window: MainWindow | None = None
        self._pending: list[str] = []

    def event(self, event):
        if event.type() == QEvent.Type.FileOpen:
            path = event.file()
            if path:
                if self.window is not None and is_recipe(path):
                    self.window.open_recipe(path)
                elif self.window is not None:
                    self.window.gallery.add_paths([path])
                else:
                    self._pending.append(path)
            return True
        return super().event(event)

    def flush_pending(self):
        if self._pending:
            paths = [p for p in self._pending if os.path.isfile(p)]
            self._pending.clear()
            if paths and self.window is not None:
                recipes = [p for p in paths if is_recipe(p)]
                images = [p for p in paths if not is_recipe(p)]
                if recipes:
                    self.window.open_recipe(recipes[0])
                if images:
                    self.window.gallery.add_paths(images)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    app = StackerApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(ORG_NAME)
    apply_theme(app)
    app.setWindowIcon(make_icon())

    window = MainWindow()
    app.window = window
    window.show()

    # files passed on the command line (e.g. `open -a ... photo.nef`)
    files = [arg for arg in argv[1:] if os.path.isfile(arg)]
    recipes = [arg for arg in files if is_recipe(arg)]
    images = [arg for arg in files if not is_recipe(arg)]
    if recipes:
        window.open_recipe(recipes[0])
    if images:
        window.gallery.add_paths(images)
    app.flush_pending()
    return app.exec()
