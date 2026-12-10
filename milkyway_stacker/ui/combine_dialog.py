"""Dialog for combining narrowband filter masters into one colour image."""

from __future__ import annotations

import os

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from ..narrowband import CHANNEL_NAMES, PALETTES
from .help import HelpButton
from .theme import BORDER, PANEL_ALT, TEXT_DIM
from .widgets import small_button


class ChannelRow(QFrame):
    """One filter slot: a path field, a browse button and an ⓘ."""

    def __init__(self, channel: str, topic: str, parent=None):
        super().__init__(parent)
        self.channel = channel
        self.setObjectName("channelRow")
        self.setStyleSheet(
            f"QFrame#channelRow {{ background: {PANEL_ALT};"
            f" border: 1px solid {BORDER}; border-radius: 6px; }}")
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(7)

        label = QLabel(CHANNEL_NAMES.get(channel, channel))
        label.setFixedWidth(38)
        label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 12px;")
        row.addWidget(label)
        row.addWidget(HelpButton(topic))

        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Linear 16-bit TIFF or FITS master…")
        self.edit.setClearButtonEnabled(True)
        row.addWidget(self.edit, 1)

        browse = small_button("Browse…", f"Choose the {label.text()} master")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self, f"Choose the {CHANNEL_NAMES.get(self.channel, self.channel)} master",
            os.path.dirname(self.path()) or "",
            "Linear images (*.tif *.tiff *.fits *.fit *.fts);;All files (*)")
        if path:
            self.edit.setText(path)

    def path(self) -> str:
        return self.edit.text().strip()

    def set_path(self, path: str):
        self.edit.setText(str(path or ""))


class CombineDialog(QDialog):
    """Collect three channel paths and the palette, with light validation."""

    def __init__(self, parent=None, paths: dict[str, str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Combine narrowband masters")
        self.setModal(True)
        self.setMinimumWidth(580)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(12)

        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title = QLabel("Combine narrowband masters")
        title.setObjectName("title")
        title_row.addWidget(title)
        title_row.addWidget(HelpButton("combine.intro"))
        title_row.addStretch(1)
        outer.addLayout(title_row)

        sub = QLabel(
            "Hα, OIII and SII masters are aligned, levelled to a common sky "
            "and mapped onto RGB. The result opens in Develop as a linear "
            "image, ready for background removal and stretch.")
        sub.setObjectName("hint")
        sub.setWordWrap(True)
        outer.addWidget(sub)

        self.rows: dict[str, ChannelRow] = {}
        for channel in ("ha", "o3", "sii"):
            row = ChannelRow(channel, f"combine.{channel}")
            row.set_path((paths or {}).get(channel, ""))
            self.rows[channel] = row
            outer.addWidget(row)

        palette_row = QHBoxLayout()
        palette_row.setSpacing(7)
        label = QLabel("Palette")
        label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 12px;")
        self.palette_help = HelpButton("combine.palette")
        from PySide6.QtWidgets import QComboBox
        self.palette = QComboBox()
        for key, spec in PALETTES.items():
            self.palette.addItem(spec.name, key)
        self.palette.currentIndexChanged.connect(self._update_requirements)
        palette_row.addWidget(label)
        palette_row.addWidget(self.palette_help)
        palette_row.addWidget(self.palette, 1)
        outer.addLayout(palette_row)

        from .widgets import ToggleField
        self.align = ToggleField(
            "Align channels with star matching", "combine.align", True)
        self.normalize = ToggleField(
            "Normalise channel brightness", "combine.normalize", True)
        outer.addWidget(self.align)
        outer.addWidget(self.normalize)

        self.note = QLabel("")
        self.note.setObjectName("hint")
        self.note.setWordWrap(True)
        outer.addWidget(self.note)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = small_button("Cancel", "Close without combining")
        cancel.clicked.connect(self.reject)
        self.combine_button = QPushButton("Combine")
        self.combine_button.setProperty("accent", True)
        self.combine_button.setDefault(True)
        self.combine_button.clicked.connect(self._accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.combine_button)
        outer.addLayout(buttons)

        self._update_requirements()

    def _palette_key(self) -> str:
        return str(self.palette.currentData())

    def _update_requirements(self):
        spec = PALETTES[self._palette_key()]
        needed = {c: True for c in spec.required}
        for channel, row in self.rows.items():
            row.setEnabled(channel in needed)
            row.setVisible(channel in needed or channel == "sii")
        self.note.setText(
            f"{spec.name}: {spec.summary} "
            + ("All three channels are used."
               if "sii" in spec.required else
               "SII is not used by this palette, so that row is disabled."))

    def settings(self) -> dict:
        return {
            "paths": {c: row.path() for c, row in self.rows.items()
                      if row.path()},
            "palette": self._palette_key(),
            "align": self.align.isChecked(),
            "normalize": self.normalize.isChecked(),
        }

    def _accept(self):
        opts = self.settings()
        spec = PALETTES[opts["palette"]]
        missing = [c for c in spec.required if c not in opts["paths"]]
        if missing:
            names = ", ".join(CHANNEL_NAMES.get(c, c) for c in missing)
            QMessageBox.warning(
                self, "Combine narrowband masters",
                f"{spec.name} needs the {names} channel(s).")
            return
        for channel, path in opts["paths"].items():
            if not os.path.isfile(path):
                QMessageBox.warning(
                    self, "Combine narrowband masters",
                    f"The {CHANNEL_NAMES.get(channel, channel)} file was not "
                    f"found:\n{path}")
                return
        self.accept()
