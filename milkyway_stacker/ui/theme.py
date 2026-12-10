"""Nightscape Studio colours, typography and the Qt style sheet.

The look is deliberately quiet: near-black graphite surfaces, hairline borders
and a single warm sand accent, so the photograph stays the brightest thing on
screen.  Panels are flat rails rather than nested cards, which keeps the
inspector readable when every control is expanded.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QPointF, QRectF, QStandardPaths, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QApplication

# ---------------------------------------------------------------- palette
# A cool graphite shell around the photograph.  Surfaces step up in three
# small increments (BG → RAIL → PANEL) so the hierarchy comes from light, not
# from another outline around every box.
BG = "#08090b"
BG_DEEP = "#050506"
PANEL = "#0f1013"
PANEL_ALT = "#16171b"
PANEL_HOVER = "#1f2026"
BORDER = "#292a31"
BORDER_SOFT = "#1b1c21"
TEXT = "#f1f2f5"
TEXT_DIM = "#b9bcc5"
MUTED = "#80848f"
ACCENT = "#e6ac63"
ACCENT_DARK = "#a97c3d"
ACCENT_SOFT = "#f7e2bd"
BLUE = "#78a9ff"
OK = "#66c9a0"
WARN = "#e6ac63"
DANGER = "#f07878"
CANVAS = "#040405"
RAIL = "#0d0e10"

# Backwards-compatible aliases used by the older widgets.
PANEL_COLOR = PANEL

FONT_CANDIDATES = (".AppleSystemUIFont", "SF Pro Text", "Helvetica Neue", "Avenir Next")
MONO_CANDIDATES = ("SF Mono", "Menlo")

_CHECK_CACHE: str | None = None
_CHEVRON_CACHE: str | None = None


def system_font(size: int = 13, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return the best native UI font available on this machine."""
    families = set(QFontDatabase.families())
    for name in FONT_CANDIDATES:
        if name in families:
            font = QFont(name, size)
            font.setWeight(weight)
            return font
    font = QFont()
    font.setPointSize(size)
    font.setWeight(weight)
    return font


def _checkbox_icon() -> str:
    """Draw the checkmark used by checked checkboxes, cached on disk."""
    global _CHECK_CACHE
    if _CHECK_CACHE and os.path.isfile(_CHECK_CACHE):
        return _CHECK_CACHE
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.CacheLocation)
    folder = os.path.join(base, "ui")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "check.png")

    image = QImage(32, 32, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor("#1c1408"), 4.2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.drawPolyline(
        [QPointF(8.0, 16.5), QPointF(13.5, 22.0), QPointF(24.0, 9.5)]
    )
    painter.end()
    image.save(path)
    _CHECK_CACHE = path
    return path


def _chevron_down_icon() -> str:
    """Small down chevron for combo boxes, cached on disk."""
    global _CHEVRON_CACHE
    if _CHEVRON_CACHE and os.path.isfile(_CHEVRON_CACHE):
        return _CHEVRON_CACHE
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.CacheLocation)
    folder = os.path.join(base, "ui")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "chevron_down.png")
    image = QImage(24, 14, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(MUTED), 2.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.drawPolyline(
        [QPointF(4.0, 4.5), QPointF(12.0, 10.0), QPointF(20.0, 4.5)]
    )
    painter.end()
    image.save(path)
    _CHEVRON_CACHE = path
    return path


def brand_pixmap(logical_size: int = 28) -> QPixmap:
    """Dark crescent-and-star mark used inside the amber brand tile."""
    scale = 2.0
    pix = QPixmap(int(logical_size * scale), int(logical_size * scale))
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#1c1408"))

    moon = QPainterPath()
    moon.addEllipse(QRectF(12.0, 12.0, 24.0, 24.0))
    cut = QPainterPath()
    cut.addEllipse(QRectF(22.0, 6.0, 26.0, 26.0))
    painter.drawPath(moon.subtracted(cut))
    painter.drawEllipse(QPointF(39.0, 15.0), 2.4, 2.4)
    painter.end()
    pix.setDevicePixelRatio(scale)
    return pix


STYLE_SHEET = f"""
QMainWindow, QDialog {{
    background: {BG};
}}
QWidget {{
    color: {TEXT};
    font-size: 13px;
    selection-background-color: {ACCENT_DARK};
    selection-color: #140f07;
}}
QToolTip {{
    background: #191a1e;
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 7px 10px;
    border-radius: 7px;
    font-size: 12px;
}}

/* ------------------------------------------------------------- containers */
QFrame#topbar {{
    background: {BG_DEEP};
    border-bottom: 1px solid {BORDER_SOFT};
}}
QFrame#rail {{
    background: {RAIL};
    border: 1px solid {BORDER_SOFT};
    border-radius: 13px;
}}
QFrame#card, QFrame#panel {{
    background: {PANEL};
    border: 1px solid {BORDER_SOFT};
    border-radius: 12px;
}}
QFrame#sideSection {{
    background: transparent;
    border: none;
    border-top: 1px solid {BORDER_SOFT};
    border-radius: 0px;
}}
QFrame#canvasBar {{
    background: transparent;
    border: none;
    border-bottom: 1px solid {BORDER_SOFT};
    border-radius: 0px;
}}
QFrame#hintBox {{
    background: {PANEL};
    border: 1px solid {BORDER_SOFT};
    border-radius: 10px;
}}
QFrame#canvasShell {{
    background: {CANVAS};
    border: 1px solid #17181c;
    border-radius: 13px;
}}
QFrame#section {{
    background: transparent;
    border: none;
}}
QFrame#sectionRule {{
    background: {BORDER_SOFT};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}
QFrame#separator {{
    background: {BORDER_SOFT};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}
QFrame#vSeparator {{
    background: {BORDER_SOFT};
    max-width: 1px;
    min-width: 1px;
    border: none;
    margin: 6px 6px;
}}
QFrame#actionBar {{
    background: {BG_DEEP};
    border-top: 1px solid {BORDER_SOFT};
}}
QFrame#logDrawer {{
    background: {BG_DEEP};
    border-top: 1px solid {BORDER_SOFT};
}}
QWidget#canvas {{
    background: {CANVAS};
}}
QWidget#historyBar {{
    background: transparent;
    border-top: 1px solid {BORDER_SOFT};
}}
QWidget#segmented {{
    background: #0c0c0f;
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
}}
QWidget#workspaceToggle {{
    background: #0c0c0f;
    border: 1px solid #202126;
    border-radius: 9px;
}}

/* ----------------------------------------------------------------- labels */
QLabel {{
    background: transparent;
}}
QLabel#brandMark {{
    color: #1c1408;
    background: {ACCENT};
    border: none;
    border-radius: 8px;
    font-size: 14px;
}}
QLabel#wordmark {{
    color: {TEXT};
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.1px;
}}
QLabel#title {{
    font-size: 21px;
    font-weight: 700;
}}
QLabel#subtitle {{
    color: {MUTED};
    font-size: 11px;
    letter-spacing: 0.1px;
}}
QLabel#inspectorTitle {{
    color: {TEXT};
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.1px;
}}
QLabel#statusLine {{
    color: {TEXT_DIM};
    font-size: 12px;
    letter-spacing: 0.1px;
}}
QLabel#sectionTitle {{
    color: #91939c;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.4px;
}}
QLabel#hint, QLabel#muted {{
    color: {MUTED};
    font-size: 11px;
}}
QLabel#value {{
    color: {TEXT};
    font-family: "Menlo", monospace;
    font-size: 11px;
}}
QLabel#badge {{
    background: #15161a;
    border: 1px solid {BORDER_SOFT};
    border-radius: 7px;
    color: {MUTED};
    font-size: 10px;
    font-weight: 700;
    padding: 2px 7px;
}}
QLabel#accentBadge {{
    background: rgba(224, 170, 98, 26);
    border: 1px solid rgba(224, 170, 98, 70);
    border-radius: 7px;
    color: {ACCENT_SOFT};
    font-size: 10px;
    font-weight: 700;
    padding: 2px 7px;
}}
QLabel#statusGood {{ color: {OK}; font-size: 12px; }}
QLabel#statusWarn {{ color: {WARN}; font-size: 12px; }}
QLabel#statusBad  {{ color: {DANGER}; font-size: 12px; }}

/* ---------------------------------------------------------------- buttons */
QPushButton {{
    background: {PANEL_ALT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 6px 13px;
    color: {TEXT};
    font-weight: 500;
}}
QPushButton:hover {{
    background: {PANEL_HOVER};
    border-color: #3a3c44;
}}
QPushButton:pressed {{
    background: #141519;
}}
QPushButton:disabled {{
    color: #565963;
    background: #101114;
    border-color: #1c1d22;
}}
QPushButton[accent="true"] {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
    color: #1c1408;
    font-weight: 700;
    padding: 6px 15px;
}}
QPushButton[accent="true"]:hover {{
    background: #ecb972;
    border-color: #ecb972;
}}
QPushButton[accent="true"]:pressed {{
    background: #d29e57;
    border-color: #d29e57;
}}
QPushButton[accent="true"]:disabled {{
    background: #33291b;
    border-color: #33291b;
    color: #7a6c56;
}}
QPushButton[secondary="true"] {{
    background: transparent;
    border: 1px solid #2b2c32;
    color: {TEXT_DIM};
    font-weight: 500;
}}
QPushButton[secondary="true"]:hover {{
    background: {PANEL_ALT};
    border-color: #3a3c44;
    color: {TEXT};
}}
QPushButton[danger="true"] {{
    background: transparent;
    border: 1px solid rgba(240, 120, 120, 80);
    color: {DANGER};
}}
QPushButton[danger="true"]:hover {{
    background: rgba(240, 120, 120, 18);
}}
QPushButton[flat="true"] {{
    background: transparent;
    border: 1px solid transparent;
    color: {TEXT_DIM};
    padding: 4px 7px;
    border-radius: 7px;
    font-weight: 500;
}}
QPushButton[flat="true"]:hover {{
    color: {TEXT};
    background: #1a1b1f;
    border-color: transparent;
}}
QPushButton[flat="true"]:checked {{
    color: {TEXT};
    background: #26272d;
    border-color: #33353c;
}}
QPushButton[flat="true"]:checked:hover {{
    background: #2c2d34;
    border-color: #3c3e46;
}}
QPushButton[flat="true"]:disabled {{
    color: #4d505a;
    background: transparent;
    border-color: transparent;
}}
QPushButton:focus, QToolButton:focus {{
    border-color: {ACCENT};
}}
QPushButton[flat="true"]:focus {{
    border-color: {ACCENT_DARK};
}}
QPushButton[tool="true"] {{
    background: transparent;
    border: 1px solid transparent;
    color: {TEXT_DIM};
    padding: 5px 10px;
    border-radius: 7px;
    font-weight: 500;
}}
QPushButton[tool="true"]:hover {{
    background: #1a1b1f;
    border-color: #26272d;
    color: {TEXT};
}}
QPushButton[tool="true"]:checked {{
    background: rgba(224, 170, 98, 20);
    border-color: rgba(224, 170, 98, 62);
    color: {ACCENT_SOFT};
}}
QPushButton[segment="true"] {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    color: {MUTED};
    padding: 5px 8px;
    font-weight: 500;
    font-size: 12px;
}}
QPushButton[segment="true"]:hover {{
    color: {TEXT};
    background: rgba(255, 255, 255, 7);
}}
QPushButton[segment="true"]:checked {{
    background: #2a2b31;
    border-color: #3a3c44;
    color: {TEXT};
    font-weight: 600;
}}
QPushButton[segment="true"]:disabled {{
    color: #4d505a;
    background: transparent;
    border-color: transparent;
}}
QWidget#workspaceToggle QPushButton[segment="true"] {{
    padding: 6px 22px;
    font-size: 13px;
    border-radius: 7px;
}}
QWidget#workspaceToggle QPushButton[segment="true"]:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    color: #1c1408;
    font-weight: 700;
}}
QPushButton[preset="true"] {{
    background: transparent;
    border: 1px solid #24252a;
    border-radius: 7px;
    padding: 6px 6px;
    color: {TEXT_DIM};
    font-weight: 500;
    font-size: 11px;
}}
QPushButton[preset="true"]:hover {{
    border-color: #3a3c44;
    color: {TEXT};
}}
QPushButton[preset="true"]:checked {{
    background: #2a2b31;
    border-color: #4a4c55;
    color: {TEXT};
    font-weight: 600;
}}
QPushButton[preset="true"]:disabled {{
    color: #4d505a;
    background: transparent;
    border-color: #1c1d22;
}}
QToolButton {{
    background: transparent;
    border: none;
    color: {MUTED};
    border-radius: 5px;
    padding: 3px;
}}
QToolButton:hover {{
    color: {TEXT};
    background: #1c1d22;
}}
QToolButton#helpButton {{
    color: #797c86;
    font-size: 9px;
    font-weight: 700;
    border: 1px solid #27282e;
    border-radius: 7px;
    background: transparent;
    padding: 0px;
}}
QToolButton#helpButton:hover {{
    color: {ACCENT};
    border-color: rgba(224, 170, 98, 110);
    background: rgba(224, 170, 98, 14);
}}
QToolButton#sectionHeader {{
    color: #8d909a;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
    padding: 5px 0px;
    text-align: left;
}}
QToolButton#sectionHeader:checked {{
    color: #a9acb6;
}}
QToolButton#sectionHeader:hover {{
    color: {TEXT};
    background: transparent;
}}

/* ------------------------------------------------------------------ inputs */
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background: #131316;
    border: 1px solid #26272c;
    border-radius: 7px;
    padding: 5px 8px;
    color: {TEXT};
}}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: #3a3c44;
}}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {ACCENT_DARK};
}}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: #545761;
    background: #0f1013;
    border-color: #1b1c21;
}}
QComboBox QAbstractItemView {{
    background: #1a1b1f;
    border: 1px solid {BORDER};
    border-radius: 7px;
    selection-background-color: #2c2d34;
    selection-color: {TEXT};
    outline: 0;
    padding: 4px;
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox::down-arrow {{
    image: url("{_chevron_down_icon()}");
    width: 12px;
    height: 7px;
    margin-right: 9px;
}}
QDoubleSpinBox#valueBox, QSpinBox#valueBox {{
    background: transparent;
    border: 1px solid transparent;
    color: {TEXT_DIM};
    font-family: "Menlo", monospace;
    font-size: 11px;
    padding: 1px 2px;
}}
QDoubleSpinBox#valueBox:hover, QSpinBox#valueBox:hover {{
    border-color: #26272c;
    background: #131316;
}}
QDoubleSpinBox#valueBox:focus, QSpinBox#valueBox:focus {{
    border-color: {ACCENT_DARK};
    background: #131316;
}}
QDoubleSpinBox#valueBox::up-button, QSpinBox#valueBox::up-button,
QDoubleSpinBox#valueBox::down-button, QSpinBox#valueBox::down-button {{
    width: 0px;
    border: none;
}}
QCheckBox, QRadioButton {{
    spacing: 8px;
    color: {TEXT_DIM};
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #4a4c55;
    background: #16171b;
}}
QRadioButton::indicator {{
    border-radius: 8px;
}}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
    border-color: #6b6e79;
}}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    image: url("{_checkbox_icon()}");
}}
QCheckBox:disabled, QRadioButton:disabled {{
    color: #545761;
}}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{
    border-color: #2a2b31;
    background: #121316;
}}

/* ---------------------------------------------------------------- sliders */
QSlider {{
    min-height: 16px;
    max-height: 16px;
}}
QSlider::groove:horizontal {{
    height: 2px;
    background: #2c2d33;
    border-radius: 1px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 1px;
}}
QSlider::add-page:horizontal {{
    background: #2c2d33;
    border-radius: 1px;
}}
QSlider::handle:horizontal {{
    background: #f6f6f8;
    width: 12px;
    height: 12px;
    margin: -6px 0;
    border: 2px solid #0d0e10;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: #ffffff;
    border-color: {ACCENT_DARK};
}}
QSlider::handle:horizontal:pressed {{
    background: {ACCENT_SOFT};
}}
QSlider::sub-page:horizontal:disabled {{
    background: #3a3c44;
}}
QSlider::handle:horizontal:disabled {{
    background: #5a5d67;
    border-color: #121316;
}}

/* ------------------------------------------------------------------ lists */
QListWidget, QListView, QTreeWidget, QTableWidget {{
    background: #0d0d10;
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
    padding: 3px;
    outline: 0;
}}
QListWidget::item {{
    padding: 4px 6px;
    border-radius: 6px;
    color: {TEXT_DIM};
}}
QListWidget::item:selected {{
    background: rgba(224, 170, 98, 24);
    color: {TEXT};
}}
QListWidget::item:hover {{
    background: #16171b;
}}
QListWidget#gallery {{
    background: transparent;
    border: none;
    padding: 0px;
    font-size: 10px;
}}
QListWidget#gallery::item {{
    padding: 4px 3px 3px 3px;
    border-radius: 9px;
    color: #9b9da6;
}}
QListWidget#gallery::item:hover {{
    background: #15161a;
}}
QListWidget#gallery::item:selected {{
    background: rgba(224, 170, 98, 22);
    color: {TEXT};
}}
QListWidget#fileList {{
    background: #0d0d10;
    border: 1px solid {BORDER_SOFT};
    border-radius: 7px;
    font-size: 11px;
}}
QHeaderView::section {{
    background: {PANEL_ALT};
    color: {MUTED};
    border: none;
    padding: 4px 6px;
    font-size: 10px;
    font-weight: 700;
}}
QTableWidget {{
    gridline-color: {BORDER_SOFT};
}}

/* --------------------------------------------------------------- progress */
QProgressBar {{
    background: #1c1d22;
    border: none;
    border-radius: 2px;
    max-height: 4px;
    min-height: 4px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 2px;
}}

/* -------------------------------------------------------------- text areas */
QPlainTextEdit, QTextEdit {{
    background: #0a0a0d;
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
    color: #9497a1;
    font-family: "Menlo", monospace;
    font-size: 11px;
    padding: 6px;
}}

/* --------------------------------------------------------------- scrolling */
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 1px;
}}
QScrollBar::handle:vertical {{
    background: #2e2f36;
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: #41434c;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 1px 2px;
}}
QScrollBar::handle:horizontal {{
    background: #2e2f36;
    border-radius: 3px;
    min-width: 24px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}

/* ------------------------------------------------------------------ menus */
QMenuBar {{
    background: #09090b;
    color: {TEXT_DIM};
    border-bottom: 1px solid {BORDER_SOFT};
    padding: 1px 4px;
}}
QMenuBar::item {{
    padding: 4px 9px;
    background: transparent;
    border-radius: 5px;
}}
QMenuBar::item:selected {{
    background: {PANEL_ALT};
}}
QMenu {{
    background: #1a1b1f;
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 5px;
}}
QMenu::item {{
    padding: 6px 26px 6px 22px;
    border-radius: 5px;
    color: {TEXT_DIM};
}}
QMenu::item:selected {{
    background: #2c2d34;
    color: {TEXT};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER_SOFT};
    margin: 4px 8px;
}}
QMenu::indicator {{
    width: 14px;
    height: 14px;
}}

/* --------------------------------------------------------------- splitters */
QSplitter::handle {{
    background: transparent;
    width: 10px;
}}
QSplitter::handle:hover {{
    background: rgba(224, 170, 98, 10);
}}

/* ------------------------------------------------------------- status bar */
QStatusBar {{
    background: #09090b;
    color: {MUTED};
    border-top: 1px solid {BORDER_SOFT};
    font-size: 11px;
    min-height: 22px;
}}
QStatusBar::item {{
    border: none;
}}
QTabWidget::pane {{
    border: none;
    background: transparent;
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 6px 12px;
    border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{
    color: {ACCENT_SOFT};
    border-bottom-color: {ACCENT};
}}
"""


def apply_theme(app: QApplication) -> None:
    """Apply the Nightscape font and style sheet to a QApplication."""
    app.setStyle("Fusion")
    app.setFont(system_font(13))
    app.setStyleSheet(STYLE_SHEET)
