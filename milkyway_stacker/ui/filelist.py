"""Reusable drag-and-drop file list panel."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QVBoxLayout,
)

from ..config import IMAGE_EXTENSIONS, FILTER_IMAGES
from .theme import ACCENT, MUTED
from .widgets import small_button


def _is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS


class _FileList(QListWidget):
    files_dropped = Signal(list)
    order_changed = Signal()

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setAlternatingRowColors(False)
        self.setUniformItemSizes(True)
        self._empty_text = f"No {title.strip().lower() or 'files'} — optional"
        self.setAccessibleName(f"{title} list" if title else "File list")
        self.setAccessibleDescription(
            "Drop files here or use the Add button.")
        self.setToolTip("Drag & drop photos here, or use ＋ Add")
        self.model().rowsMoved.connect(lambda *_: self.order_changed.emit())

    def paintEvent(self, event):  # noqa: N802 - Qt API
        super().paintEvent(event)
        if self.count():
            return
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QColor(MUTED))
        font = QFont(self.font())
        font.setPixelSize(11)
        painter.setFont(font)
        painter.drawText(
            self.viewport().rect().adjusted(8, 4, -8, -4),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self._empty_text)
        painter.end()

    # --------------------------------------------------------------- drops
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            paths = [
                url.toLocalFile()
                for url in event.mimeData().urls()
                if url.isLocalFile()
            ]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class FileListPanel(QFrame):
    changed = Signal()

    def __init__(self, title: str, subtitle: str = "", parent=None,
                 show_title: bool = True):
        super().__init__(parent)
        self.setObjectName("sideSection")
        self._title = title
        self._paths: list[str] = []
        self._show_title = bool(show_title)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 9, 11, 9)
        layout.setSpacing(7)

        self.count_label = QLabel("0")
        self.count_label.setObjectName("badge")
        self.count_label.setAccessibleName(f"{title} count")
        self.count_label.setToolTip(f"{title} in this list")
        if self._show_title:
            head = QHBoxLayout()
            head.setContentsMargins(1, 0, 1, 0)
            head.setSpacing(6)
            title_label = QLabel(title.upper())
            title_label.setObjectName("sectionTitle")
            head.addWidget(title_label)
            if subtitle:
                sub = QLabel(subtitle)
                sub.setObjectName("hint")
                head.addWidget(sub)
            head.addStretch(1)
            head.addWidget(self.count_label)
            layout.addLayout(head)

        self.list = _FileList(title)
        self.list.setObjectName("fileList")
        self.list.setMinimumHeight(64)
        layout.addWidget(self.list, 1)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(4)
        add_btn = small_button(
            "＋ Add", f"Add {title.lower()} (or drop files onto the list)")
        add_btn.setStyleSheet(f"color: {ACCENT};")
        add_btn.setAccessibleName(f"Add {title.lower()}")
        add_btn.clicked.connect(self._pick_files)
        self.remove_btn = small_button(
            "Remove", "Remove the selected files from this list")
        self.remove_btn.setAccessibleName("Remove selected files")
        self.remove_btn.clicked.connect(self.remove_selected)
        self.clear_btn = small_button("Clear", "Remove every file from this list")
        self.clear_btn.setAccessibleName("Clear this list")
        self.clear_btn.clicked.connect(self.clear)
        buttons.addWidget(add_btn)
        buttons.addWidget(self.remove_btn)
        buttons.addWidget(self.clear_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.list.files_dropped.connect(self._add_external)
        self.list.order_changed.connect(self._reorder_from_list)
        self.list.itemSelectionChanged.connect(self._update_remove_state)
        self.list.model().rowsInserted.connect(lambda *_: self._refresh())
        self.list.model().rowsRemoved.connect(lambda *_: self._refresh())

    # ----------------------------------------------------------------- data
    def paths(self) -> list[str]:
        return list(self._paths)

    def count(self) -> int:
        return len(self._paths)

    def add_paths(self, paths: list[str], quiet: bool = False) -> int:
        expanded: list[str] = []
        for path in paths:
            if os.path.isdir(path):
                try:
                    for entry in sorted(os.scandir(path), key=lambda e: e.name.lower()):
                        if entry.is_file() and _is_image(entry.name):
                            expanded.append(entry.path)
                except OSError:
                    continue
            elif _is_image(path):
                expanded.append(path)

        known = {os.path.normcase(os.path.realpath(p)) for p in self._paths}
        added = 0
        for path in expanded:
            if not os.path.isfile(path):
                continue
            key = os.path.normcase(os.path.realpath(path))
            if key in known:
                continue
            known.add(key)
            self._paths.append(path)
            item = QListWidgetItem(os.path.basename(path))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.list.addItem(item)
            added += 1
        if added:
            self._refresh()
            if not quiet:
                self.changed.emit()
        return added

    def _add_external(self, paths: list[str]):
        if self.add_paths(paths) == 0:
            QMessageBox.information(
                self, "No images added",
                "Those files are not supported images (RAW, TIFF, JPEG or PNG).",
            )

    def remove_selected(self):
        rows = sorted({self.list.row(i) for i in self.list.selectedItems()},
                      reverse=True)
        if not rows:
            return
        for row in rows:
            self.list.takeItem(row)
            del self._paths[row]
        self._refresh()
        self.changed.emit()

    def clear(self):
        if not self._paths:
            return
        if len(self._paths) >= 5:
            reply = QMessageBox.question(
                self, "Clear list",
                f"Remove all {len(self._paths)} files from this list?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._paths.clear()
        self.list.clear()
        self._refresh()
        self.changed.emit()

    def set_paths(self, paths: list[str]):
        self._paths.clear()
        self.list.clear()
        self.add_paths(paths, quiet=True)
        self._refresh()
        self.changed.emit()

    # ------------------------------------------------------------- internal
    def _pick_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, f"Add {self._title.lower()}", "", FILTER_IMAGES,
        )
        if paths:
            self.add_paths(paths)

    def _reorder_from_list(self):
        paths = []
        for row in range(self.list.count()):
            item = self.list.item(row)
            path = item.data(Qt.ItemDataRole.UserRole)
            if path:
                paths.append(path)
        if len(paths) == len(self._paths):
            self._paths = paths
        self.changed.emit()

    def _refresh(self):
        self.count_label.setText(str(len(self._paths)))
        self._update_remove_state()
        self.clear_btn.setEnabled(bool(self._paths))
        self.list.viewport().update()

    def _update_remove_state(self):
        """Removing is only meaningful with a selection."""
        self.remove_btn.setEnabled(bool(self.list.selectedItems()))
