"""Thumbnail gallery for the light frames.

Uses a small private thread pool so RAW thumbnails never stall the window.
The gallery owns the frame order (which matters for star trails), the current
selection and the alignment base frame.
"""

from __future__ import annotations

import os

from PySide6.QtCore import (
    QObject,
    QRectF,
    QSize,
    Qt,
    QThreadPool,
    QRunnable,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QImageReader,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QVBoxLayout,
)

from ..config import FILTER_IMAGES, IMAGE_EXTENSIONS
from .help import HelpButton
from .theme import (
    ACCENT,
    ACCENT_SOFT,
    BG,
    BORDER,
    DANGER,
    MUTED,
    TEXT_DIM,
)
from .widgets import Pill, small_button

THUMB_W = 200
THUMB_H = 134
ITEM_W = 208
ITEM_H = 168


def _count_text(count: int) -> str:
    """Human count for the header pill ("0 frames", "1 frame")."""
    return f"{count} frame" if count == 1 else f"{count} frames"


def _elide_stem(text: str, font: QFont, width: int) -> str:
    """Middle-elide a file stem so the index marker always has room."""
    metrics = QFontMetrics(font)
    return metrics.elidedText(
        text, Qt.TextElideMode.ElideMiddle, max(24, int(width)))


def _is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS


def _expand(paths: list[str]) -> list[str]:
    out: list[str] = []
    for path in paths:
        if os.path.isdir(path):
            try:
                for entry in sorted(os.scandir(path), key=lambda e: e.name.lower()):
                    if entry.is_file() and _is_image(entry.name):
                        out.append(entry.path)
            except OSError:
                continue
        elif _is_image(path) and os.path.isfile(path):
            out.append(path)
    return out


def _placeholder(index: int) -> QIcon:
    pix = QPixmap(THUMB_W, THUMB_H)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#0d131b"))
    painter.drawRoundedRect(0, 0, THUMB_W, THUMB_H, 7, 7)
    # a handful of deterministic stars
    seed = (index * 2654435761) & 0xFFFFFFFF
    painter.setBrush(QColor(ACCENT_SOFT))
    for i in range(6):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        x = 8 + (seed >> 8) % (THUMB_W - 16)
        y = 8 + (seed >> 16) % (THUMB_H - 18)
        r = 0.8 + ((seed >> 4) % 3) * 0.5
        painter.drawEllipse(x, y, r, r)
    painter.setPen(QPen(QColor(BORDER), 1))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(0.5, 0.5, THUMB_W - 1, THUMB_H - 1, 7, 7)
    font = QFont()
    font.setPointSize(8)
    painter.setFont(font)
    painter.setPen(QColor(MUTED))
    painter.drawText(pix.rect().adjusted(0, 0, -5, -3),
                     Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
                     f"{index + 1}")
    painter.end()
    return QIcon(pix)


def _auto_expose(image: QImage) -> QImage:
    """Lift a very dark frame so the thumbnail is not a black rectangle."""
    try:
        import numpy as np

        img = image.convertToFormat(QImage.Format.Format_RGB888)
        w, h = img.width(), img.height()
        if w <= 0 or h <= 0:
            return image
        stride = img.bytesPerLine()
        buf = np.frombuffer(img.constBits(), dtype=np.uint8)
        if buf.size < stride * h:
            return image
        arr = buf[:stride * h].reshape(h, stride)[:, :w * 3].reshape(h, w, 3)
        step_y = max(1, h // 120)
        step_x = max(1, w // 160)
        sample = arr[::step_y, ::step_x].reshape(-1, 3)
        lo, hi = np.percentile(sample, (1.5, 99.6))
        if hi <= 6:
            return image
        span = max(float(hi - lo), 6.0)
        gain = min(225.0 / span, 7.0)
        out = np.clip((arr.astype(np.float32) - float(lo)) * gain, 0, 255)
        out = np.power(out / 255.0, 0.85) * 255.0
        out = np.ascontiguousarray(out.astype(np.uint8))
        return QImage(out.data, w, h, out.strides[0],
                      QImage.Format.Format_RGB888).copy()
    except Exception:
        return image


def _icon_from_image(image: QImage, badge: str = "",
                     warn: bool = False) -> QIcon:
    if image.isNull():
        return QIcon()
    image = _auto_expose(image)
    pix = QPixmap.fromImage(image)
    pix = pix.scaled(THUMB_W, THUMB_H,
                     Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                     Qt.TransformationMode.SmoothTransformation)
    x = max(0, (pix.width() - THUMB_W) // 2)
    y = max(0, (pix.height() - THUMB_H) // 2)
    pix = pix.copy(x, y, THUMB_W, THUMB_H)

    rounded = QPixmap(THUMB_W, THUMB_H)
    rounded.fill(Qt.GlobalColor.transparent)
    painter = QPainter(rounded)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor(BG))
    painter.setPen(Qt.PenStyle.NoPen)
    clip = QPainterPath()
    clip.addRoundedRect(0, 0, THUMB_W, THUMB_H, 8, 8)
    painter.setClipPath(clip)
    painter.drawPixmap(0, 0, pix)
    if badge:
        font = QFont(painter.font())
        font.setPointSize(8)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(badge) + 12
        pill = QRectF(6, THUMB_H - 23, min(width, THUMB_W - 12), 17)
        painter.setOpacity(0.84)
        painter.setBrush(QColor(DANGER if warn else BG))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(pill, 8, 8)
        painter.setOpacity(1.0)
        painter.setPen(QColor("#ffffff" if warn else ACCENT))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, badge)
    painter.end()
    return QIcon(rounded)


def load_thumbnail(path: str) -> QImage | None:
    """Decode a small thumbnail without touching the full-resolution pipeline."""
    ext = os.path.splitext(path)[1].lower()
    raw_exts = {
        ".nef", ".nrw", ".cr2", ".cr3", ".crw", ".arw", ".srf", ".sr2",
        ".raf", ".orf", ".rw2", ".pef", ".dng", ".raw", ".rwl", ".3fr",
        ".fff", ".iiq", ".mos", ".mrw", ".x3f", ".erf", ".kdc", ".dcr",
        ".srw", ".rwz",
    }
    if ext not in raw_exts:
        try:
            reader = QImageReader(path)
            reader.setAutoTransform(True)
            size = reader.size()
            if size.isValid() and size.width() > 0 and size.height() > 0:
                scaled = size.scaled(QSize(THUMB_W * 2, THUMB_H * 2),
                                     Qt.AspectRatioMode.KeepAspectRatio)
                reader.setScaledSize(scaled)
            image = reader.read()
            if not image.isNull():
                return image
        except Exception:
            pass

    try:
        import rawpy

        with rawpy.imread(path) as raw:
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    image = QImage.fromData(bytes(thumb.data), "JPG")
                    if not image.isNull():
                        return image
                elif thumb.format == rawpy.ThumbFormat.BITMAP:
                    data = thumb.data
                    if data.ndim == 2:
                        data = data[..., None].repeat(3, axis=2)
                    data = data[..., :3]
                    h, w = data.shape[:2]
                    image = QImage(data.data, w, h, data.strides[0],
                                   QImage.Format.Format_RGB888).copy()
                    if not image.isNull():
                        return image
            except Exception:
                pass
            data = raw.postprocess(
                half_size=True, use_camera_wb=True, no_auto_bright=True,
                output_bps=8, gamma=(1, 1), output_color=rawpy.ColorSpace.sRGB,
            )
    except Exception:
        pass

    try:
        from ..rawio import decode_image
        from ..imageops import resize_to_max

        arr, _ = decode_image(path, half_size=True, max_dim=THUMB_W * 3)
        small, _ = resize_to_max(arr, THUMB_W * 2)
        if small.dtype != "uint8":
            small = (small / 257).astype("uint8")
        h, w = small.shape[:2]
        return QImage(small.data, w, h, small.strides[0],
                      QImage.Format.Format_RGB888).copy()
    except Exception:
        return None


class _ThumbSignals(QObject):
    ready = Signal(str, object, int)     # path, QImage, generation


class _ThumbTask(QRunnable):
    def __init__(self, path: str, signals: _ThumbSignals, generation: int = 0):
        super().__init__()
        self.path = path
        self.signals = signals
        self.generation = int(generation)
        self.setAutoDelete(True)

    def run(self):
        image = load_thumbnail(self.path)
        if image is not None:
            self.signals.ready.emit(self.path, image, self.generation)


class _GalleryList(QListWidget):
    files_dropped = Signal(list)
    order_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("gallery")
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setMovement(QListWidget.Movement.Snap)
        self.setIconSize(QSize(THUMB_W, THUMB_H))
        self.setGridSize(QSize(ITEM_W, ITEM_H))
        self.setUniformItemSizes(True)
        self.setWordWrap(False)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setSpacing(2)
        self.setAccessibleName("Light frames")
        self.setAccessibleDescription(
            "Drop light frames here or use the Add button.")
        self.setToolTip("Drop light frames here, or use ＋ Add")
        self.model().rowsMoved.connect(lambda *_: self.order_changed.emit())

    def paintEvent(self, event):  # noqa: N802 - Qt API
        super().paintEvent(event)
        if self.count():
            return
        viewport = self.viewport()
        painter = QPainter(viewport)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Quiet dashed drop zone so the empty gallery still reads as a target.
        frame = QRectF(viewport.rect()).adjusted(9.5, 9.5, -9.5, -9.5)
        pen = QPen(QColor(BORDER), 1.0)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setDashPattern([4.0, 5.0])
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(frame, 10, 10)

        centre = frame.center()
        title_font = QFont(self.font())
        title_font.setPixelSize(12)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(TEXT_DIM))
        painter.drawText(
            QRectF(frame.left(), centre.y() - 30, frame.width(), 26),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom
            | Qt.TextFlag.TextWordWrap,
            "Drop light frames here")

        hint_font = QFont(self.font())
        hint_font.setPixelSize(10)
        painter.setFont(hint_font)
        painter.setPen(QColor(MUTED))
        painter.drawText(
            QRectF(frame.left(), centre.y() - 1, frame.width(), 24),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
            | Qt.TextFlag.TextWordWrap,
            "RAW, TIFF, FITS or PNG")
        painter.end()

    def dragEnterEvent(self, event):  # noqa: N802 - Qt API
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):  # noqa: N802 - Qt API
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):  # noqa: N802 - Qt API
        if event.mimeData().hasUrls():
            paths = [url.toLocalFile() for url in event.mimeData().urls()
                     if url.isLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class FrameGallery(QFrame):
    changed = Signal()
    selection_changed = Signal(int)
    base_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self._paths: list[str] = []
        self._base_path: str | None = None
        self._items: dict[str, QListWidgetItem] = {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._signals = _ThumbSignals(self)
        self._signals.ready.connect(self._thumbnail_ready)
        self._generation = 0
        self._thumbs: dict[str, QImage] = {}
        self._badges: dict[str, tuple[str, bool]] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 9, 11, 9)
        layout.setSpacing(7)

        head = QHBoxLayout()
        head.setContentsMargins(1, 0, 1, 0)
        head.setSpacing(6)
        title = QLabel("LIGHT FRAMES")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addWidget(HelpButton("gallery.frames"))
        head.addStretch(1)
        self.count_pill = Pill(_count_text(0))
        self.count_pill.setAccessibleName("Light frame count")
        self.count_pill.setToolTip("No light frames yet")
        head.addWidget(self.count_pill)
        layout.addLayout(head)

        self.list = _GalleryList()
        self.list.setMinimumHeight(156)
        layout.addWidget(self.list, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(4)
        self.add_button = small_button(
            "＋ Add", "Add light frames (or drop them here)")
        self.add_button.setStyleSheet(f"color: {ACCENT};")
        self.add_button.clicked.connect(self.pick_files)
        self.remove_button = small_button("Remove", "Remove the selected frames")
        self.remove_button.clicked.connect(self.remove_selected)
        self.sort_button = small_button("Sort", "Sort frames by file name")
        self.sort_button.clicked.connect(self.sort_by_name)
        footer.addWidget(self.add_button)
        footer.addWidget(self.remove_button)
        footer.addStretch(1)
        footer.addWidget(self.sort_button)
        layout.addLayout(footer)

        self.list.files_dropped.connect(self._external_drop)
        self.list.order_changed.connect(self._sync_order)
        self.list.currentRowChanged.connect(self._selection)
        self.list.itemSelectionChanged.connect(self._update_remove_state)
        self.list.itemDoubleClicked.connect(self._double_clicked)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context_menu)
        self._refresh()

    # ----------------------------------------------------------------- data
    def paths(self) -> list[str]:
        return list(self._paths)

    def count(self) -> int:
        return len(self._paths)

    def base_index(self) -> int:
        if self._base_path is None:
            return -1
        try:
            return self._paths.index(self._base_path)
        except ValueError:
            return -1

    def base_path(self) -> str | None:
        return self._base_path

    def set_base_index(self, index: int):
        if 0 <= index < len(self._paths):
            self._base_path = self._paths[index]
        else:
            self._base_path = None
        self._decorate()
        self.changed.emit()
        self.base_changed.emit(self.base_index())

    def current_index(self) -> int:
        return self.list.currentRow()

    def current_path(self) -> str | None:
        row = self.current_index()
        if 0 <= row < len(self._paths):
            return self._paths[row]
        return None

    def set_current_index(self, index: int):
        if 0 <= index < self.list.count():
            self.list.setCurrentRow(index)

    # ----------------------------------------------------------------- edits
    def add_paths(self, paths: list[str], quiet: bool = False) -> int:
        expanded = _expand(paths)
        known = {os.path.normcase(os.path.realpath(p)) for p in self._paths}
        added = 0
        for path in expanded:
            key = os.path.normcase(os.path.realpath(path))
            if key in known:
                continue
            known.add(key)
            self._paths.append(path)
            item = QListWidgetItem(_placeholder(len(self._paths) - 1), "")
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter
                                  | Qt.AlignmentFlag.AlignTop)
            self._items[path] = item
            self.list.addItem(item)
            self._pool.start(_ThumbTask(path, self._signals, self._generation))
            added += 1
        if added:
            self._decorate()
            self._refresh()
            if not quiet:
                self.changed.emit()
        return added

    def remove_selected(self):
        rows = sorted({self.list.row(item) for item in self.list.selectedItems()},
                      reverse=True)
        if not rows:
            return
        for row in rows:
            if 0 <= row < len(self._paths):
                path = self._paths.pop(row)
                self._items.pop(path, None)
                self._thumbs.pop(path, None)
                self._badges.pop(path, None)
                if path == self._base_path:
                    self._base_path = None
                self.list.takeItem(row)
        self._decorate()
        self._refresh()
        self.changed.emit()

    def clear(self):
        if not self._paths:
            return
        self._generation += 1
        self._pool.clear()
        self._paths.clear()
        self._items.clear()
        self._thumbs.clear()
        self._badges.clear()
        self._base_path = None
        self.list.clear()
        self._refresh()
        self.changed.emit()

    def set_paths(self, paths: list[str], base_index: int = -1):
        self._generation += 1
        self._pool.clear()
        self._paths.clear()
        self._items.clear()
        self._thumbs.clear()
        self._badges.clear()
        self.list.clear()
        self._base_path = None
        self.add_paths(paths, quiet=True)
        if 0 <= base_index < len(self._paths):
            self._base_path = self._paths[base_index]
        self._decorate()
        self._refresh()
        self.changed.emit()

    def sort_by_name(self):
        self._paths.sort(key=lambda p: os.path.basename(p).lower())
        self._rebuild_items()
        self._decorate()
        self.changed.emit()

    def pick_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add light frames", "", FILTER_IMAGES)
        if paths and self.add_paths(paths) == 0:
            QMessageBox.information(
                self, "No images added",
                "Those files are not supported images, or they are already in the list.")

    # ------------------------------------------------------------- internals
    def _external_drop(self, paths: list[str]):
        if self.add_paths(paths) == 0:
            QMessageBox.information(
                self, "No images added",
                "Those files are not supported images, or they are already in the list.")

    def _sync_order(self):
        paths = []
        for row in range(self.list.count()):
            item = self.list.item(row)
            path = item.data(Qt.ItemDataRole.UserRole)
            if path:
                paths.append(path)
        if len(paths) == len(self._paths):
            self._paths = paths
            self._decorate()
            self.changed.emit()

    def _selection(self, row: int):
        self.selection_changed.emit(row)

    def _double_clicked(self, item: QListWidgetItem):
        path = item.data(Qt.ItemDataRole.UserRole)
        if path in self._paths:
            self._base_path = path
            self._decorate()
            self.changed.emit()
            self.base_changed.emit(self.base_index())

    def _context_menu(self, pos):
        item = self.list.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        set_base = menu.addAction("Set as alignment base")
        reveal = menu.addAction("Reveal in Finder")
        menu.addSeparator()
        remove = menu.addAction("Remove from list")
        chosen = menu.exec(self.list.mapToGlobal(pos))
        if chosen == set_base:
            self._double_clicked(item)
        elif chosen == reveal:
            import subprocess
            path = item.data(Qt.ItemDataRole.UserRole)
            subprocess.Popen(["open", "-R", path])
        elif chosen == remove:
            self.list.setCurrentItem(item)
            self.remove_selected()

    def _thumbnail_ready(self, path: str, image: object, generation: int = 0):
        if generation != self._generation:
            return
        item = self._items.get(path)
        if item is None or not isinstance(image, QImage):
            return
        self._thumbs[path] = image
        self._refresh_icon(path)

    def _refresh_icon(self, path: str):
        item = self._items.get(path)
        image = self._thumbs.get(path)
        if item is None or image is None:
            return
        badge, warn = self._badges.get(path, ("", False))
        icon = _icon_from_image(image, badge=badge, warn=warn)
        if not icon.isNull():
            item.setIcon(icon)

    def set_badges(self, rows: list[dict]):
        """Overlay the last stack's star count and sky noise on each frame."""
        self._badges = {}
        for row in rows or []:
            try:
                index = int(row.get("index"))
            except (TypeError, ValueError):
                continue
            if not (0 <= index < len(self._paths)):
                continue
            stars = int(row.get("stars") or 0)
            noise = float(row.get("noise") or 0.0)
            if not stars and not noise:
                continue
            text = f"★ {stars}"
            if noise:
                text += f" · σ {noise * 1e4:.0f}"
            self._badges[self._paths[index]] = (
                text, row.get("status") != "used")
        for path in self._paths:
            self._refresh_icon(path)

    def clear_badges(self):
        self._badges = {}
        for path in self._paths:
            self._refresh_icon(path)

    def _decorate(self):
        base = self.base_index()
        if base < 0 and self._paths:
            # Show the frame the stacker will actually use before the user has
            # picked one: the engine falls back to the middle of the list, and
            # an invisible reference made that choice look arbitrary.
            base = len(self._paths) // 2
        for index, path in enumerate(self._paths):
            item = self._items.get(path)
            if item is None:
                continue
            name = os.path.basename(path)
            stem = os.path.splitext(name)[0]
            is_base = index == base
            font = QFont(self.list.font())
            font.setPixelSize(11)
            font.setWeight(
                QFont.Weight.DemiBold if is_base else QFont.Weight.Normal)
            item.setFont(font)
            # Keep a fixed-width index marker, elide only the filename.
            marker = f"★ {index + 1:02d}" if is_base else f"{index + 1:02d}"
            label = _elide_stem(stem, font, ITEM_W - 24)
            item.setText(f"{marker} · {label}")
            if is_base:
                item.setForeground(QColor(ACCENT))
                item.setToolTip(f"{path}\nAlignment base")
            else:
                item.setForeground(QColor(TEXT_DIM))
                item.setToolTip(path)

    def _rebuild_items(self):
        self.list.clear()
        self._items.clear()
        for index, path in enumerate(self._paths):
            item = QListWidgetItem(_placeholder(index), "")
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter
                                  | Qt.AlignmentFlag.AlignTop)
            self._items[path] = item
            self.list.addItem(item)
            self._pool.start(_ThumbTask(path, self._signals, self._generation))

    def _refresh(self):
        count = len(self._paths)
        self.count_pill.setText(_count_text(count))
        self.count_pill.setToolTip(
            "No light frames yet" if not count else f"{_count_text(count)} loaded")
        self._update_remove_state()
        self.sort_button.setEnabled(count > 1)
        self.list.setMinimumHeight(190 if self._paths else 138)
        self.list.viewport().update()

    def _update_remove_state(self):
        """Removing is only meaningful with a selection."""
        self.remove_button.setEnabled(bool(self.list.selectedItems()))

    def set_busy(self, busy: bool):
        self.setEnabled(not busy)
