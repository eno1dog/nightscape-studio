"""Per-frame report: what every light frame contributed, and why not.

A stack that quietly drops a third of its frames is the most common support
question, so the pipeline has always collected one row per frame; this dialog
is where those rows become readable.  It also shows the inverse-variance weight
each frame received, which explains why two used frames can matter differently.
"""

from __future__ import annotations

import csv
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .help import HelpButton
from .theme import DANGER, OK, TEXT_DIM
from .widgets import small_button

COLUMNS = ("#", "Frame", "Stars", "Flux", "Sky σ", "Weight", "RMS", "Status",
           "Reason")

_STATUS_COLOUR = {
    "used": OK,
    "skipped": DANGER,
    "not used": TEXT_DIM,
}


class _SortItem(QTableWidgetItem):
    """A read-only cell that sorts by its numeric value, not its text."""

    def __init__(self, text: str, sort=None):
        super().__init__(text)
        self.setFlags(self.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self._sort = text if sort is None else sort

    def __lt__(self, other):  # noqa: D105 - Qt comparison hook
        mine = getattr(self, "_sort", self.text())
        theirs = getattr(other, "_sort", other.text())
        try:
            return mine < theirs
        except TypeError:
            return str(mine) < str(theirs)


def summarize_rows(rows: list[dict]) -> str:
    """One line describing the frame set, for the dialog header."""
    total = len(rows)
    used = sum(1 for r in rows if r.get("status") == "used")
    skipped = sum(1 for r in rows if r.get("status") == "skipped")
    bits = [f"{total} frame(s)", f"{used} used"]
    if skipped:
        bits.append(f"{skipped} skipped")
    weights = [float(r.get("weight") or 0.0) for r in rows
               if r.get("status") == "used" and r.get("weight")]
    if weights and max(weights) - min(weights) > 0.01:
        bits.append(f"weighted {min(weights):.2f}-{max(weights):.2f}×")
    return " · ".join(bits)


class FrameReportDialog(QDialog):
    """Sortable table of the per-frame statistics in ``stats["frames"]``."""

    def __init__(self, rows: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Frame report")
        self.setModal(True)
        self.setMinimumSize(780, 420)
        self.rows = list(rows or [])

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel("Frame report")
        title.setObjectName("title")
        head.addWidget(title)
        head.addWidget(HelpButton("stack.report"))
        head.addStretch(1)
        self.summary = QLabel(summarize_rows(self.rows))
        self.summary.setObjectName("hint")
        head.addWidget(self.summary)
        outer.addLayout(head)

        # A bad night can produce four figures of rows; a text filter and a
        # skipped-only switch are the two ways people actually look for the
        # frames that went missing.
        self._summary_text = self.summary.text()
        tools = QHBoxLayout()
        tools.setSpacing(8)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter frames by name, status or reason")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.setAccessibleName("Filter report rows")
        self.filter_edit.setToolTip(
            "Show only rows whose name, status or reason contains this text")
        self.filter_edit.textChanged.connect(self._apply_filter)
        tools.addWidget(self.filter_edit, 1)
        self.skipped_only = QCheckBox("Skipped only")
        self.skipped_only.setToolTip("Hide every frame that was kept")
        self.skipped_only.setAccessibleName("Show skipped frames only")
        self.skipped_only.toggled.connect(self._apply_filter)
        tools.addWidget(self.skipped_only)
        outer.addLayout(tools)

        self.table = QTableWidget(len(self.rows), len(COLUMNS), self)
        self.table.setObjectName("frameReport")
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self._fill()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(len(COLUMNS) - 1,
                                    QHeaderView.ResizeMode.Stretch)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().sortIndicatorChanged.connect(
            self._apply_filter)
        outer.addWidget(self.table, 1)

        foot = QLabel(
            "Sky σ is measured on each linear frame from row differences, so a "
            "gradient cannot inflate it. Weight is 1/σ² relative to the median "
            "frame, capped at 16:1. Click a column header to sort; the filter "
            "also narrows what Copy table and Save CSV write.")
        foot.setObjectName("hint")
        foot.setWordWrap(True)
        outer.addWidget(foot)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.copy_button = small_button(
            "Copy table", "Copy the report to the clipboard as tab-separated text")
        self.copy_button.clicked.connect(self.copy_table)
        buttons.addWidget(self.copy_button)
        self.save_button = small_button(
            "Save CSV…", "Write the report as a CSV spreadsheet")
        self.save_button.clicked.connect(self._save_dialog)
        buttons.addWidget(self.save_button)
        self.close_button = small_button("Close", "Close the frame report")
        self.close_button.clicked.connect(self.accept)
        buttons.addWidget(self.close_button)
        outer.addLayout(buttons)

    def table_text(self) -> str:
        """The report as tab-separated text (headers included)."""
        lines = ["\t".join(COLUMNS)]
        lines.extend("\t".join(row) for row in self.row_values())
        return "\n".join(lines)

    def copy_table(self):
        QApplication.clipboard().setText(self.table_text())
        self.summary.setText(self.summary.text() + " · copied")

    def save_csv(self, path: str):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerows(self.row_values())

    def _save_dialog(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save frame report", "frame_report.csv",
            "CSV spreadsheet (*.csv)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".csv"
        self.save_csv(path)
        self.summary.setText(self.summary.text() + " · saved")

    def _fill(self) -> None:
        for row_index, row in enumerate(self.rows):
            status = str(row.get("status") or "")
            weight = float(row.get("weight") or 0.0)
            noise = float(row.get("noise") or 0.0)
            rms = float(row.get("rms") or 0.0)
            cells = [
                _SortItem(str(int(row.get("index", 0)) + 1),
                          int(row.get("index", 0))),
                _SortItem(str(row.get("name") or "")),
                _SortItem(str(int(row.get("stars") or 0)),
                          int(row.get("stars") or 0)),
                _SortItem(f"{float(row.get('brightness') or 0.0):.2f}",
                          float(row.get("brightness") or 0.0)),
                _SortItem(f"{noise:.5f}" if noise else "—", noise),
                _SortItem(f"{weight:.2f}×" if weight else "—", weight),
                _SortItem(f"{rms:.2f}", rms),
                _SortItem(status),
                _SortItem(str(row.get("reason") or "")),
            ]
            colour = _STATUS_COLOUR.get(status)
            if colour is not None:
                cells[7].setForeground(QColor(colour))
            for column, cell in enumerate(cells):
                self.table.setItem(row_index, column, cell)

    def _apply_filter(self, *_args) -> None:
        """Hide rows that fail the text filter or the skipped-only switch."""
        query = self.filter_edit.text().strip().lower()
        skipped_only = self.skipped_only.isChecked()
        shown = 0
        for row in range(self.table.rowCount()):
            status_item = self.table.item(row, 7)
            status = status_item.text().lower() if status_item else ""
            searchable = " ".join(
                self.table.item(row, column).text().lower()
                if self.table.item(row, column) else ""
                for column in (0, 1, 7, 8)
            )
            hidden = bool(query and query not in searchable)
            if skipped_only and status != "skipped":
                hidden = True
            self.table.setRowHidden(row, hidden)
            if not hidden:
                shown += 1
        if query or skipped_only:
            self.summary.setText(
                f"{self._summary_text} · showing {shown} of {len(self.rows)}")
        else:
            self.summary.setText(self._summary_text)

    def row_values(self) -> list[list[str]]:
        """The visible cells, for tests and for copying out."""
        return [
            [self.table.item(r, c).text() if self.table.item(r, c) else ""
             for c in range(self.table.columnCount())]
            for r in range(self.table.rowCount())
            if not self.table.isRowHidden(r)
        ]
