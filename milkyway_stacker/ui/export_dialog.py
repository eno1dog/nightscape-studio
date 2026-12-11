"""Export dialog for stills, image sequences and movies."""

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
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import COLOR_SPACES, ExportSettings, OUTPUT_FORMATS
from ..export import ensure_extension, video_available
from .help import HelpButton
from .theme import DANGER, TEXT_DIM
from .widgets import ComboField, Divider, SegmentedControl, SliderField, ToggleField


CODECS = {"h264": "H.264", "hevc": "HEVC", "prores": "ProRes"}
RESOLUTIONS = {"original": "Original", "4k": "4K", "1080p": "1080p", "720p": "720p"}


def _format_bytes(size: float) -> str:
    size = max(0.0, float(size))
    if size < 1024:
        return f"{size:.0f} B"
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024.0
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
    return f"{size:.1f} TB"


class ExportDialog(QDialog):
    def __init__(self, settings: ExportSettings | None = None,
                 default_path: str = "", parent=None,
                 source_size: tuple[int, int] | None = None,
                 frame_count: int = 0):
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.setModal(True)
        self.setMinimumWidth(500)
        self._settings = settings or ExportSettings()
        self._path = default_path
        self._source_size = source_size
        self._frame_count = int(frame_count)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(14)

        title = QLabel("Export")
        title.setObjectName("title")
        outer.addWidget(title)
        subtitle = QLabel(
            "Write the finished image. Sequence and video re-render the "
            "original source frames, not the stack.")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        outer.addWidget(subtitle)

        card = QFrame()
        card.setObjectName("card")
        body = QVBoxLayout(card)
        body.setContentsMargins(14, 12, 14, 14)
        body.setSpacing(11)

        self.kind = SegmentedControl(
            [("image", "Image"), ("sequence", "Sequence"), ("video", "Video")],
            "export.kind")
        body.addWidget(self.kind)

        self.format = ComboField("Format", "export.format", OUTPUT_FORMATS)
        body.addWidget(self.format)
        self.quality = SliderField(
            "Quality", "export.quality", 1, 100, self._settings.quality,
            step=1, default=95)
        body.addWidget(self.quality)
        self.resize_field = SliderField(
            "Resize", "export.resize", 10, 100, self._settings.resize,
            step=1, default=100, suffix="%")
        body.addWidget(self.resize_field)
        self.color = ComboField("Colour", "export.color", COLOR_SPACES)
        body.addWidget(self.color)

        self.codec = ComboField("Codec", "export.codec", CODECS)
        body.addWidget(self.codec)
        self.resolution = ComboField(
            "Resolution", "export.resolution", RESOLUTIONS)
        body.addWidget(self.resolution)

        fps_row = QHBoxLayout()
        fps_row.setSpacing(6)
        label = QLabel("Frame rate")
        label.setStyleSheet(f"color: {TEXT_DIM};")
        fps_row.addWidget(label)
        fps_row.addWidget(HelpButton("export.fps"))
        fps_row.addStretch(1)
        self.fps = QSpinBox()
        self.fps.setRange(1, 120)
        self.fps.setValue(int(self._settings.fps))
        self.fps.setSuffix(" fps")
        self.fps.setFixedWidth(92)
        fps_row.addWidget(self.fps)
        self.fps_widget = QWidget()
        self.fps_widget.setLayout(fps_row)
        body.addWidget(self.fps_widget)

        self.apply_develop = ToggleField(
            "Apply develop edits", "export.develop",
            self._settings.apply_develop)
        body.addWidget(self.apply_develop)

        body.addWidget(Divider())
        path_label = QLabel("DESTINATION")
        path_label.setObjectName("sectionTitle")
        body.addWidget(path_label)
        path_row = QHBoxLayout()
        path_row.setSpacing(6)
        self.path_edit = QLineEdit(self._path)
        self.path_edit.setPlaceholderText("Choose a destination…")
        self.browse = QPushButton("Browse…")
        self.browse.setProperty("flat", True)
        self.browse.clicked.connect(self._browse)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(self.browse, 0)
        body.addLayout(path_row)

        self.note = QLabel("")
        self.note.setObjectName("hint")
        self.note.setWordWrap(True)
        body.addWidget(self.note)

        self.estimate = QLabel("")
        self.estimate.setObjectName("hint")
        self.estimate.setWordWrap(True)
        body.addWidget(self.estimate)
        outer.addWidget(card)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.warning = QLabel("")
        self.warning.setStyleSheet(f"color: {DANGER}; font-size: 11px;")
        self.warning.setWordWrap(True)
        buttons.addWidget(self.warning, 1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.export_button = QPushButton("Export")
        self.export_button.setProperty("accent", True)
        self.export_button.setDefault(True)
        self.export_button.clicked.connect(self._accept)
        buttons.addWidget(cancel, 0)
        buttons.addWidget(self.export_button, 0)
        outer.addLayout(buttons)

        self.kind.changed.connect(self._kind_changed)
        self.codec.changed.connect(self._kind_changed)
        self.format.changed.connect(self._format_changed)
        self.apply_develop.changed.connect(self._refresh_note)
        self.color.changed.connect(self._color_changed)
        self.resize_field.changed.connect(self._update_estimate)
        self.format.changed.connect(self._update_estimate)
        self.kind.changed.connect(self._update_estimate)
        self.resolution.changed.connect(self._update_estimate)
        self._load_settings(self._settings)
        self._kind_changed(self._settings.kind)
        self._sync_output()
        self._update_estimate()

    def _update_estimate(self, *_):
        """Show the output dimensions and a rough file size before writing."""
        if self._source_size is None:
            self.estimate.setText("")
            return
        src_w, src_h = self._source_size
        kind = self.kind.key() or "image"
        percent = max(1, int(round(self.resize_field.value()))) / 100.0
        if kind == "video":
            self.estimate.setText(
                f"{src_w} × {src_h} source · video is encoded at the selected "
                "resolution")
            return
        width = max(1, int(round(src_w * percent)))
        height = max(1, int(round(src_h * percent)))
        fmt = self.format.key() or "tiff"
        bits = {"tiff": 16, "tiff8": 8, "jpeg": 8, "png": 8,
                "fits": 32}.get(fmt, 16)
        pixels = width * height * 3
        raw = pixels * (4 if bits == 32 else bits / 8)
        ratio = {"jpeg": 0.18, "png": 0.55}.get(fmt, 1.0)
        size = raw * ratio
        label = f"{width} × {height} · {bits}-bit {fmt.upper()}"
        if kind == "sequence":
            frames = max(0, self._frame_count)
            if frames:
                label += f" · {frames} frames"
                size *= frames
        self.estimate.setText(f"{label} · ≈ {_format_bytes(size)}")

    def _sync_output(self, *_):
        if (self.kind.key() or "image") == "video":
            return
        if self.color.key() == "linear" and self.format.key() not in ("tiff", "fits"):
            self.format.set_key("tiff")

    def _quality_applies(self) -> bool:
        """Quality only shapes JPEG stills (and video, as CRF)."""
        return ((self.kind.key() or "image") == "video"
                or (self.format.key() or "tiff") == "jpeg")

    def _format_changed(self, *_):
        """Linear output is only legal as 16-bit TIFF or float FITS."""
        if self.format.key() not in ("tiff", "fits") \
                and self.color.key() == "linear":
            self.color.set_key("srgb")
        # The suggested destination should already wear the extension the
        # chosen format writes, instead of silently changing after Export.
        if (self.kind.key() or "image") == "image":
            ext = {"tiff": ".tif", "tiff8": ".tif", "jpeg": ".jpg",
                   "png": ".png", "fits": ".fits"}.get(
                       self.format.key() or "tiff", ".tif")
            self._path = self._replace_extension(
                self.path() or self._path, ext)
            self.path_edit.setText(self._path)
        self.quality.setVisible(self._quality_applies())

    def _color_changed(self, *_):
        if self.color.key() == "linear" \
                and self.format.key() not in ("tiff", "fits"):
            self.format.set_key("tiff")

    # ----------------------------------------------------------------- state
    def _load_settings(self, settings: ExportSettings):
        self.kind.set_key(settings.kind if settings.kind in ("image", "sequence", "video")
                          else "image")
        self.format.set_key(settings.format)
        self.quality.set_value(settings.quality)
        self.resize_field.set_value(settings.resize)
        self.color.set_key(settings.color_space)
        self.codec.set_key(settings.video_codec)
        self.resolution.set_key(settings.resolution)
        self.fps.setValue(int(settings.fps))
        self.apply_develop.setChecked(settings.apply_develop)

    def settings(self) -> ExportSettings:
        kind = self.kind.key() or "image"
        codec = self.codec.key() or "h264"
        return ExportSettings(
            kind=kind,
            format=self.format.key() or "tiff",
            quality=int(round(self.quality.value())),
            resize=int(round(self.resize_field.value())),
            color_space=self.color.key() or "srgb",
            video_codec=codec,
            fps=int(self.fps.value()),
            resolution=self.resolution.key() or "original",
            apply_develop=self.apply_develop.isChecked(),
        )

    def path(self) -> str:
        return self.path_edit.text().strip()

    # -------------------------------------------------------------- handlers
    def _kind_changed(self, *_):
        kind = self.kind.key() or "image"
        video = kind == "video"
        sequence = kind == "sequence"
        for widget in (self.format, self.resize_field, self.color):
            widget.setVisible(not video)
        self.quality.setVisible(self._quality_applies())
        for widget in (self.codec, self.resolution, self.fps_widget):
            widget.setVisible(video)
        self.apply_develop.setVisible(True)
        self.resize_field.setVisible(not video)
        self.browse.setText("Folder…" if sequence else "Browse…")
        if video:
            codec = self.codec.key() or "h264"
            ext = ".mov" if codec == "prores" else ".mp4"
            self._path = self._replace_extension(self.path() or self._path, ext)
            self.path_edit.setText(self._path)
        elif sequence:
            folder = self._path
            if os.path.splitext(folder)[1].lower() in (
                    ".tif", ".tiff", ".jpg", ".jpeg", ".png", ".mp4", ".mov",
                    ".fit", ".fits", ".fts"):
                folder = os.path.splitext(folder)[0] + "_sequence"
            self._path = folder
            self.path_edit.setText(folder)
        else:
            ext = {"tiff": ".tif", "tiff8": ".tif", "jpeg": ".jpg",
                   "png": ".png", "fits": ".fits"}.get(
                       self.format.key() or "tiff", ".tif")
            self._path = self._replace_extension(self.path() or self._path, ext)
            self.path_edit.setText(self._path)
        self._refresh_note()

        if video and not video_available():
            self.warning.setText(
                "ffmpeg was not found. Install it with Homebrew to export video.")
        else:
            self.warning.setText("")
        self.export_button.setEnabled(not (video and not video_available()))

    def _refresh_note(self, *_):
        """The sentence under Destination follows kind and develop toggle."""
        kind = self.kind.key() or "image"
        baked = self.apply_develop.isChecked()
        if kind == "video":
            self.note.setText(
                "Video frames come from the source sequence with the current "
                "develop edits baked in." if baked
                else "Video frames come from the source sequence.")
        elif kind == "sequence":
            self.note.setText(
                "Numbered stills are written into this folder. The current "
                "develop edits are baked in." if baked
                else "Numbered stills are written into this folder.")
        else:
            self.note.setText("One finished image is written to this file.")

    def _replace_extension(self, path: str, extension: str) -> str:
        root, ext = os.path.splitext(path)
        if ext.lower() in (".tif", ".tiff", ".jpg", ".jpeg", ".png",
                           ".fit", ".fits", ".fts",
                           ".mp4", ".mov", ".m4v"):
            return root + extension
        return path + extension if path else path

    def _browse(self):
        kind = self.kind.key() or "image"
        if kind == "sequence":
            start = self.path() or os.path.expanduser("~")
            if not os.path.isdir(start):
                start = os.path.dirname(start) or os.path.expanduser("~")
            folder = QFileDialog.getExistingDirectory(
                self, "Choose a folder for the sequence", start)
            if folder:
                self.path_edit.setText(folder)
            return
        video = kind == "video"
        if video:
            codec = self.codec.key() or "h264"
            ext = ".mov" if codec == "prores" else ".mp4"
            filt = "QuickTime movie (*.mov)" if codec == "prores" else "MP4 video (*.mp4)"
        else:
            fmt = self.format.key() or "tiff"
            if fmt in ("tiff", "tiff8"):
                ext, filt = ".tif", "TIFF image (*.tif *.tiff)"
            elif fmt == "jpeg":
                ext, filt = ".jpg", "JPEG image (*.jpg *.jpeg)"
            elif fmt == "fits":
                ext, filt = ".fits", "FITS image (*.fit *.fits *.fts)"
            else:
                ext, filt = ".png", "PNG image (*.png)"
        start = self.path() or os.path.expanduser("~")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export as", start, filt)
        if path:
            self.path_edit.setText(self._replace_extension(path, ext))

    def _accept(self):
        path = self.path().strip()
        if not path:
            QMessageBox.information(self, "Choose a destination",
                                    "Choose where the export should be written.")
            return
        kind = self.kind.key() or "image"
        if kind == "image":
            fmt = self.format.key() or "tiff"
            path = ensure_extension(path, fmt)
        elif kind == "video":
            codec = self.codec.key() or "h264"
            ext = ".mov" if codec == "prores" else ".mp4"
            path = self._replace_extension(path, ext)
        else:
            path = os.path.splitext(path)[0] if os.path.splitext(path)[1].lower() in (
                ".tif", ".tiff", ".jpg", ".jpeg", ".png", ".fit", ".fits",
                ".fts") else path
        self.path_edit.setText(path)
        self.accept()
