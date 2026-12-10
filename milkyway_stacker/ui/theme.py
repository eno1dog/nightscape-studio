"""Nightscape Studio colours, typography and the Qt style sheet.

The look is deliberately quiet: near-black midnight surfaces, hairline
borders and a single warm amber accent, so the photograph stays the brightest
thing on screen.  Panels are flat rails rather than nested cards, which keeps
the inspector readable when every control is expanded.
"""

from __future__ import annotations

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

# ---------------------------------------------------------------- palette
BG = "#07090d"
BG_DEEP = "#04060a"
PANEL = "#0d1117"
PANEL_ALT = "#151b24"
PANEL_HOVER = "#1d2530"
BORDER = "#26313e"
BORDER_SOFT = "#1a222c"
TEXT = "#eef2f7"
TEXT_DIM = "#c2cad6"
MUTED = "#7f8c9d"
ACCENT = "#e8b05f"
ACCENT_DARK = "#c08434"
ACCENT_SOFT = "#f7d9a5"
BLUE = "#6fa8ff"
OK = "#6fd3a0"
WARN = "#e8b05f"
DANGER = "#ff7a7a"
CANVAS = "#05070a"
RAIL = "#0b0f15"

# Backwards-compatible aliases used by the older widgets.
PANEL_COLOR = PANEL

FONT_CANDIDATES = ("SF Pro Text", "SF Pro Display", "Helvetica Neue", "Avenir Next")
MONO_CANDIDATES = ("SF Mono", "Menlo", "Monaco")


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


STYLE_SHEET = f"""
QMainWindow, QDialog {{
    background: {BG};
}}
QWidget {{
    color: {TEXT};
    font-size: 13px;
    selection-background-color: {ACCENT_DARK};
    selection-color: #14100a;
}}
QToolTip {{
    background: #1a212b;
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 7px 10px;
    border-radius: 8px;
    font-size: 12px;
}}

/* ------------------------------------------------------------- containers */
QFrame#topbar {{
    background: #090c11;
    border-bottom: 1px solid {BORDER_SOFT};
}}
QFrame#rail {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #0e131a, stop:1 #0a0e14);
    border: 1px solid {BORDER_SOFT};
    border-radius: 16px;
}}
QFrame#card, QFrame#panel {{
    background: {PANEL};
    border: 1px solid {BORDER_SOFT};
    border-radius: 13px;
}}
QFrame#sideSection {{
    background: transparent;
    border: none;
    border-top: 1px solid {BORDER_SOFT};
    border-radius: 0px;
}}
QFrame#canvasBar {{
    background: #0c1117;
    border: 1px solid {BORDER_SOFT};
    border-radius: 11px;
}}
QFrame#hintBox {{
    background: #0d131a;
    border: 1px solid {BORDER_SOFT};
    border-radius: 10px;
}}
QFrame#canvasShell {{
    background: {CANVAS};
    border: 1px solid {BORDER_SOFT};
    border-radius: 14px;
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
    margin: 5px 5px;
}}
QFrame#actionBar {{
    background: #080b10;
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
    background: #080c11;
    border: 1px solid {BORDER_SOFT};
    border-radius: 9px;
}}
QWidget#workspaceToggle {{
    background: #0a0e14;
    border: 1px solid {BORDER_SOFT};
    border-radius: 10px;
}}

/* ----------------------------------------------------------------- labels */
QLabel {{
    background: transparent;
}}
QLabel#brandMark {{
    color: #1a1206;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #f3c477, stop:1 {ACCENT});
    border: 1px solid #f3c477;
    border-radius: 8px;
    font-size: 14px;
}}
QLabel#wordmark {{
    color: {TEXT};
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.3px;
}}
QLabel#title {{
    font-size: 21px;
    font-weight: 700;
}}
QLabel#subtitle {{
    color: {MUTED};
    font-size: 12px;
}}
QLabel#inspectorTitle {{
    color: {TEXT};
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.2px;
}}
QLabel#sectionTitle {{
    color: #94a1b3;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.8px;
}}
QLabel#hint, QLabel#muted {{
    color: {MUTED};
    font-size: 11px;
}}
QLabel#value {{
    color: {TEXT};
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11px;
}}
QLabel#zoomReadout {{
    color: {MUTED};
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11px;
    padding: 0px 5px;
}}
QLabel#badge {{
    background: #111720;
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
    color: {MUTED};
    font-size: 10px;
    font-weight: 700;
    padding: 2px 7px;
}}
QLabel#accentBadge {{
    background: rgba(232, 176, 95, 32);
    border: 1px solid rgba(232, 176, 95, 88);
    border-radius: 8px;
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
    padding: 7px 14px;
    color: {TEXT};
    font-weight: 600;
}}
QPushButton:hover {{
    background: {PANEL_HOVER};
    border-color: #35455a;
}}
QPushButton:pressed {{
    background: #111720;
}}
QPushButton:disabled {{
    color: #505b6b;
    background: #0c1118;
    border-color: #171e27;
}}
QPushButton[accent="true"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #f3c477, stop:1 {ACCENT});
    border: 1px solid #f3c477;
    color: #1a1206;
    font-weight: 700;
    padding: 7px 17px;
}}
QPushButton[accent="true"]:hover {{
    background: #f8cd88;
    border-color: #f8cd88;
}}
QPushButton[accent="true"]:disabled {{
    background: #342a1b;
    border-color: #342a1b;
    color: #7d6f5a;
}}
QPushButton[danger="true"] {{
    background: transparent;
    border: 1px solid rgba(255, 122, 122, 90);
    color: {DANGER};
}}
QPushButton[danger="true"]:hover {{
    background: rgba(255, 122, 122, 20);
}}
QPushButton[flat="true"] {{
    background: transparent;
    border: 1px solid transparent;
    color: {TEXT_DIM};
    padding: 5px 9px;
    border-radius: 7px;
    font-weight: 500;
}}
QPushButton[flat="true"]:hover {{
    color: {TEXT};
    background: {PANEL_ALT};
    border-color: transparent;
}}
QPushButton[flat="true"]:checked {{
    color: {ACCENT_SOFT};
    background: rgba(232, 176, 95, 24);
    border-color: rgba(232, 176, 95, 78);
}}
QPushButton[flat="true"]:checked:hover {{
    background: rgba(232, 176, 95, 34);
    border-color: rgba(232, 176, 95, 100);
}}
QPushButton[flat="true"]:disabled {{
    color: #4a5564;
    background: transparent;
    border-color: transparent;
}}
QPushButton[tool="true"] {{
    background: transparent;
    border: 1px solid {BORDER_SOFT};
    color: {TEXT_DIM};
    padding: 5px 10px;
    border-radius: 7px;
    font-weight: 600;
}}
QPushButton[tool="true"]:hover {{
    background: {PANEL_ALT};
    border-color: {BORDER};
    color: {TEXT};
}}
QPushButton[tool="true"]:checked {{
    background: rgba(232, 176, 95, 26);
    border-color: rgba(232, 176, 95, 92);
    color: {ACCENT_SOFT};
}}
QPushButton[segment="true"] {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    color: {MUTED};
    padding: 5px 12px;
    font-weight: 600;
}}
QPushButton[segment="true"]:hover {{
    color: {TEXT};
    background: rgba(255, 255, 255, 8);
}}
QPushButton[segment="true"]:checked {{
    background: rgba(232, 176, 95, 26);
    border-color: rgba(232, 176, 95, 76);
    color: {ACCENT_SOFT};
}}
QPushButton[segment="true"]:disabled {{
    color: #505b6b;
    background: transparent;
    border-color: transparent;
}}
QWidget#workspaceToggle QPushButton[segment="true"] {{
    padding: 6px 22px;
    font-size: 13px;
    border-radius: 8px;
}}
QWidget#workspaceToggle QPushButton[segment="true"]:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    color: #1a1206;
    font-weight: 700;
}}
QPushButton[preset="true"] {{
    background: #10161e;
    border: 1px solid {BORDER_SOFT};
    border-radius: 7px;
    padding: 6px 6px;
    color: {TEXT_DIM};
    font-weight: 600;
    font-size: 11px;
}}
QPushButton[preset="true"]:hover {{
    border-color: rgba(232, 176, 95, 70);
    color: {TEXT};
}}
QPushButton[preset="true"]:checked {{
    background: rgba(232, 176, 95, 28);
    border-color: rgba(232, 176, 95, 130);
    color: {ACCENT_SOFT};
}}
QPushButton[preset="true"]:disabled {{
    color: #4a5564;
    background: #0c1118;
    border-color: #171e27;
}}
QToolButton {{
    background: transparent;
    border: none;
    color: {MUTED};
    border-radius: 6px;
    padding: 4px;
}}
QToolButton:hover {{
    color: {TEXT};
    background: {PANEL_ALT};
}}
QToolButton#helpButton {{
    color: #7d8a9c;
    font-size: 10px;
    font-weight: 700;
    border: 1px solid #202a35;
    border-radius: 8px;
    background: #0b1016;
    padding: 0px;
}}
QToolButton#helpButton:hover {{
    color: {ACCENT};
    border-color: rgba(232, 176, 95, 120);
    background: rgba(232, 176, 95, 18);
}}
QToolButton#sectionHeader {{
    color: #94a1b3;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.6px;
    padding: 5px 0px;
    text-align: left;
}}
QToolButton#sectionHeader:hover {{
    color: {TEXT};
    background: transparent;
}}

/* ------------------------------------------------------------------ inputs */
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background: #090d13;
    border: 1px solid {BORDER_SOFT};
    border-radius: 7px;
    padding: 5px 8px;
    color: {TEXT};
}}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: #35455a;
}}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {ACCENT_DARK};
}}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: #4f5a6a;
    background: #0a0e14;
}}
QComboBox QAbstractItemView {{
    background: #151b24;
    border: 1px solid {BORDER};
    border-radius: 8px;
    selection-background-color: rgba(232, 176, 95, 40);
    selection-color: {TEXT};
    outline: 0;
    padding: 4px;
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {MUTED};
    width: 0px;
    height: 0px;
    margin-right: 7px;
}}
QDoubleSpinBox#valueBox, QSpinBox#valueBox {{
    background: transparent;
    border: 1px solid transparent;
    color: {TEXT_DIM};
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11px;
    padding: 1px 2px;
}}
QDoubleSpinBox#valueBox:hover, QSpinBox#valueBox:hover {{
    border-color: {BORDER_SOFT};
    background: #090d13;
}}
QDoubleSpinBox#valueBox:focus, QSpinBox#valueBox:focus {{
    border-color: {ACCENT_DARK};
    background: #090d13;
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
    width: 14px;
    height: 14px;
    border-radius: 4px;
    border: 1px solid #39485b;
    background: #090d13;
}}
QRadioButton::indicator {{
    border-radius: 7px;
}}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
    border-color: {ACCENT_DARK};
}}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
}}
QCheckBox:disabled, QRadioButton:disabled {{
    color: #4f5a6a;
}}

/* ---------------------------------------------------------------- sliders */
QSlider {{
    min-height: 18px;
}}
QSlider::groove:horizontal {{
    height: 3px;
    background: #242d38;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {ACCENT_DARK}, stop:1 {ACCENT});
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: #f4f7fb;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border: 2px solid #0a0e14;
    border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{
    background: {ACCENT_SOFT};
}}
QSlider::handle:horizontal:pressed {{
    background: {ACCENT};
}}
QSlider:disabled::sub-page:horizontal {{
    background: #2c3542;
}}
QSlider:disabled::handle:horizontal {{
    background: #4f5a6a;
}}

/* ------------------------------------------------------------------ lists */
QListWidget, QListView, QTreeWidget, QTableWidget {{
    background: #090d13;
    border: 1px solid {BORDER_SOFT};
    border-radius: 9px;
    padding: 3px;
    outline: 0;
}}
QListWidget::item {{
    padding: 4px 6px;
    border-radius: 7px;
    color: {TEXT_DIM};
}}
QListWidget::item:selected {{
    background: rgba(232, 176, 95, 30);
    color: {TEXT};
}}
QListWidget::item:hover {{
    background: #141a22;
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
    color: #9fabb9;
}}
QListWidget#gallery::item:hover {{
    background: #131920;
}}
QListWidget#gallery::item:selected {{
    background: rgba(232, 176, 95, 26);
    color: {TEXT};
}}
QListWidget#fileList {{
    background: #090d13;
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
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
    background: #131a23;
    border: 1px solid {BORDER_SOFT};
    border-radius: 3px;
    max-height: 5px;
    min-height: 5px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {ACCENT_DARK}, stop:1 {ACCENT});
    border-radius: 2px;
}}

/* -------------------------------------------------------------- text areas */
QPlainTextEdit, QTextEdit {{
    background: #080b10;
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
    color: #92a2b7;
    font-family: "SF Mono", "Menlo", monospace;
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
    width: 7px;
    margin: 2px 1px;
}}
QScrollBar::handle:vertical {{
    background: #2a3441;
    border-radius: 3px;
    min-height: 26px;
}}
QScrollBar::handle:vertical:hover {{
    background: #3b4a5e;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 1px 2px;
}}
QScrollBar::handle:horizontal {{
    background: #2a3441;
    border-radius: 3px;
    min-width: 26px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}

/* ------------------------------------------------------------------ menus */
QMenuBar {{
    background: #080b10;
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
    background: #151b24;
    border: 1px solid {BORDER};
    border-radius: 9px;
    padding: 5px;
}}
QMenu::item {{
    padding: 6px 26px 6px 22px;
    border-radius: 5px;
    color: {TEXT_DIM};
}}
QMenu::item:selected {{
    background: rgba(232, 176, 95, 30);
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
    background: rgba(232, 176, 95, 12);
}}

/* ------------------------------------------------------------- status bar */
QStatusBar {{
    background: #080b10;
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
