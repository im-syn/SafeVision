#!/usr/bin/env python3
"""SafeVision Batch Folder Scan GUI.

Workflow
  1. Scan & analyze: pick a folder, tick files, and run the detectors. Analysis is
     read-only: nothing is exported.
  2. Review & export: look at each image with its detected regions, choose which
     regions to blur (or draw your own), choose which images to export, then export
     to a folder of your choice. Originals are never modified.

Detection and blurring run in separate engine processes (review_engine.py), so the
GUI itself stays light.
"""

import csv
import hashlib
import json
import re
import shlex
import sys
import tempfile
import urllib.request
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import (
    Qt, QPoint, QProcess, QProcessEnvironment, QRect, QRectF, QSettings, QThread, QUrl, pyqtSignal,
)
from PyQt5.QtGui import QColor, QDesktopServices, QFont, QImage, QImageReader, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget, QSizePolicy,
)

if getattr(sys, "frozen", False):  # PyInstaller build: bundled files live here
    APP_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    # The frozen GUI has no Python: engine scripts run through the sibling engine exe.
    PYTHON = str(Path(sys.executable).parent / "SafeVisionEngine.exe")
else:
    APP_DIR = Path(__file__).resolve().parents[2]
    PYTHON = sys.executable

CLI = APP_DIR / "safeVisionCLI.py"
REVIEW_ENGINE = APP_DIR / "review_engine.py"
RULE_DIR = APP_DIR / "rule_templates"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}

RESULT_RE = re.compile(r"@@SV_RESULT_BEGIN@@\s*(\{.*?\})\s*@@SV_RESULT_END@@", re.S)

AGE_MODEL_PATH = APP_DIR / "Models" / "onnx-communityage-gender-prediction-ONNX.onnx"
AGE_MODEL_URL = "https://huggingface.co/onnx-community/age-gender-prediction-ONNX/resolve/main/onnx/model.onnx"
AGE_MODEL_SHA256 = "0c35c868ea8ffba6d5fe727c1a6b82d9da600e690342d58ca268270560e28304"
AGE_MODEL_SIZE = 344969849


class ModelDownloader(QThread):
    """Downloads a model file, verifies its SHA-256, then moves it into place."""

    progress = pyqtSignal(int, int)   # bytes done, bytes total
    finished_ok = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, url, dest, sha256, parent=None):
        super().__init__(parent)
        self.url, self.dest, self.sha256 = url, Path(dest), sha256.lower()
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        tmp = self.dest.with_suffix(self.dest.suffix + ".part")
        try:
            self.dest.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            req = urllib.request.Request(self.url, headers={"User-Agent": "SafeVisionBatchGUI"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    if self._cancel:
                        raise RuntimeError("Download cancelled")
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    self.progress.emit(done, total)
            if digest.hexdigest() != self.sha256:
                raise RuntimeError("Checksum mismatch - the downloaded file was discarded.")
            tmp.replace(self.dest)
            self.finished_ok.emit()
        except Exception as exc:  # noqa: BLE001 - report any failure to the UI
            try:
                tmp.unlink()
            except OSError:
                pass
            self.failed.emit(str(exc))


COL_CHECK, COL_FILE, COL_TYPE, COL_SIZE, COL_STATUS = range(5)
HEADERS = ["", "File", "Type", "Size", "Status"]


def human_size(num_bytes):
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


def media_kind(path):
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def load_qimage(path):
    """Load an image the way OpenCV does (EXIF rotation applied) so boxes line up."""
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    image = reader.read()
    return image if not image.isNull() else None


# --------------------------------------------------------------------------
# Image viewer with selectable regions
# --------------------------------------------------------------------------
class ImageReviewView(QWidget):
    """Shows an image with region boxes. Click a box to toggle it; drag to add one."""

    regionToggled = pyqtSignal(int)
    regionAdded = pyqtSignal(list)         # [x, y, w, h] in image pixels
    regionSelected = pyqtSignal(int)

    COLOR_ON = QColor(230, 40, 40)
    COLOR_OFF = QColor(60, 190, 90)
    COLOR_MANUAL = QColor(70, 140, 255)

    def __init__(self):
        super().__init__()
        self.image = None
        self.regions = []       # dicts: box, checked, manual, label, score
        self.selected = -1
        self.preview = True
        self._pix_cache = {}
        self._drag_start = None
        self._drag_now = None
        self.setMinimumSize(360, 280)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def set_content(self, image, regions):
        self.image, self.regions, self.selected = image, regions, -1
        self._pix_cache.clear()
        self.update()

    def refresh(self):
        self.update()

    # geometry helpers
    def _fit_rect(self):
        if self.image is None:
            return QRectF()
        iw, ih = self.image.width(), self.image.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = iw * scale, ih * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_widget(self, box):
        fit = self._fit_rect()
        s = fit.width() / self.image.width()
        x, y, w, h = box
        return QRectF(fit.x() + x * s, fit.y() + y * s, w * s, h * s)

    def _to_image(self, point):
        fit = self._fit_rect()
        s = fit.width() / self.image.width()
        x = (point.x() - fit.x()) / s
        y = (point.y() - fit.y()) / s
        return max(0, min(self.image.width(), x)), max(0, min(self.image.height(), y))

    def _pixelated(self, index, box):
        key = (index, tuple(box))
        cached = self._pix_cache.get(key)
        if cached is None:
            x, y, w, h = [int(v) for v in box]
            patch = self.image.copy(QRect(x, y, w, h))
            small = patch.scaled(max(1, w // 14), max(1, h // 14), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            cached = small.scaled(w, h, Qt.IgnoreAspectRatio, Qt.FastTransformation)
            self._pix_cache[key] = cached
        return cached

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(32, 32, 36))
        if self.image is None:
            painter.setPen(QColor(170, 170, 170))
            painter.drawText(self.rect(), Qt.AlignCenter, "Analyze some images, then pick one from the list")
            return
        fit = self._fit_rect()
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawImage(fit, self.image)
        for i, region in enumerate(self.regions):
            rect = self._to_widget(region["box"])
            checked = region["checked"]
            if checked and self.preview:
                painter.drawImage(rect, self._pixelated(i, region["box"]))
            color = self.COLOR_MANUAL if region.get("manual") else (self.COLOR_ON if checked else self.COLOR_OFF)
            pen = QPen(color, 3 if i == self.selected else 2)
            if not checked:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rect)
            if i == self.selected:
                text = f"{region['label']} {region.get('score', 0):.2f}" if region.get("score") else region["label"]
                painter.setFont(QFont("Sans", 9, QFont.Bold))
                metrics = painter.fontMetrics()
                tag = QRectF(rect.x(), max(0, rect.y() - metrics.height() - 4), metrics.horizontalAdvance(text) + 10, metrics.height() + 4)
                painter.fillRect(tag, color)
                painter.setPen(Qt.white)
                painter.drawText(tag, Qt.AlignCenter, text)
        if self._drag_start and self._drag_now:
            painter.setPen(QPen(self.COLOR_MANUAL, 2, Qt.DotLine))
            painter.drawRect(QRect(self._drag_start, self._drag_now).normalized())

    # interaction
    def mousePressEvent(self, event):
        if self.image is not None and event.button() == Qt.LeftButton:
            self._drag_start = event.pos()
            self._drag_now = event.pos()

    def mouseMoveEvent(self, event):
        if self._drag_start:
            self._drag_now = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if not self._drag_start or event.button() != Qt.LeftButton:
            return
        start, end = self._drag_start, event.pos()
        self._drag_start = self._drag_now = None
        if (start - end).manhattanLength() < 8:
            hit = self._hit_test(end)
            if hit >= 0:
                self.selected = hit
                self.regionSelected.emit(hit)
                self.regionToggled.emit(hit)
        else:
            x1, y1 = self._to_image(start)
            x2, y2 = self._to_image(end)
            x, y, w, h = int(min(x1, x2)), int(min(y1, y2)), int(abs(x2 - x1)), int(abs(y2 - y1))
            if w >= 4 and h >= 4:
                self.regionAdded.emit([x, y, w, h])
        self.update()

    def _hit_test(self, point):
        best, best_area = -1, None
        for i, region in enumerate(self.regions):
            rect = self._to_widget(region["box"])
            if rect.contains(point):
                area = rect.width() * rect.height()
                if best_area is None or area < best_area:
                    best, best_area = i, area
        return best


# --------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------
class BatchFolderScanWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SafeVision - Batch Folder Scan")
        self.resize(1300, 820)
        self.settings = QSettings("SafeVision", "BatchFolderScan")

        self.root = None
        self.jobs = []
        self.total_jobs = 0
        self.done_jobs = 0
        self.cancelled = False
        self.process = None
        self._skip_log = False
        self._tmpdir = None
        self.results = {}          # path -> dict(width, height, regions, include, user_include, verdict)
        self.current_path = None
        self.last_export_dir = None

        self._build_ui()
        self._restore_settings()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        src = QGroupBox("Source folder")
        src_layout = QHBoxLayout(src)
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Choose a folder to scan...")
        browse = QPushButton("Browse...")
        browse.clicked.connect(self.browse_folder)
        self.recursive_box = QCheckBox("Include subfolders")
        self.recursive_box.setChecked(True)
        self.type_combo = QComboBox()
        self.type_combo.addItems(["Images + videos", "Images only", "Videos only"])
        scan_btn = QPushButton("Scan")
        scan_btn.clicked.connect(self.scan_folder)
        for w in (self.folder_edit, browse, self.recursive_box, self.type_combo, scan_btn):
            src_layout.addWidget(w)
        src_layout.setStretch(0, 1)
        outer.addWidget(src)

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_scan_tab(), "1. Scan && analyze")
        self.tabs.addTab(self._build_review_tab(), "2. Review && export")

        bar = QHBoxLayout()
        self.progress = QProgressBar()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_batch)
        bar.addWidget(self.progress, 1)
        bar.addWidget(self.cancel_btn)
        outer.addLayout(bar)

    def _build_scan_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)

        opts = QGroupBox("Options")
        form = QFormLayout(opts)
        self.rule_combo = QComboBox()
        self.rule_combo.addItem("(use active settings)", "")
        if RULE_DIR.exists():
            for rule in sorted(RULE_DIR.glob("*.rule")):
                self.rule_combo.addItem(rule.stem, str(rule))
        self.rule_combo.setToolTip("Decides which detected regions start out ticked for blurring.")
        form.addRow("Rule template", self.rule_combo)

        det_box = QGroupBox("Detectors")
        det_layout = QVBoxLayout(det_box)
        self.det_nude = QCheckBox("Nudity / explicit regions")
        self.det_nude.setChecked(True)
        self.det_age = QCheckBox("Age / gender estimation (child-protection checks)")
        self.det_objects = QCheckBox("Safety objects")
        det_layout.addWidget(self.det_nude)
        det_layout.addWidget(self.det_age)
        det_layout.addWidget(self.det_objects)
        model_row = QHBoxLayout()
        self.model_label = QLabel()
        self.model_btn = QPushButton("Download model")
        self.model_btn.clicked.connect(self.download_age_model)
        model_row.addWidget(self.model_label, 1)
        model_row.addWidget(self.model_btn)
        det_layout.addLayout(model_row)
        self.model_progress = QProgressBar()
        self.model_progress.setVisible(False)
        det_layout.addWidget(self.model_progress)
        form.addRow(det_box)
        self.downloader = None
        self._refresh_model_state(initial=True)

        self.extra_edit = QLineEdit()
        self.extra_edit.setPlaceholderText("e.g. --providers CPUExecutionProvider")
        form.addRow("Extra CLI args", self.extra_edit)
        self.stop_err_box = QCheckBox("Stop on first error")
        form.addRow(self.stop_err_box)

        vid = QGroupBox("Videos (optional, exports directly)")
        vform = QFormLayout(vid)
        self.video_out_edit = QLineEdit(str(APP_DIR / "output" / "videos"))
        vbrowse = QPushButton("...")
        vbrowse.setMaximumWidth(32)
        vbrowse.clicked.connect(self.browse_video_output)
        vrow = QHBoxLayout()
        vrow.addWidget(self.video_out_edit)
        vrow.addWidget(vbrowse)
        vform.addRow("Output folder", vrow)
        self.analyze_box = QCheckBox("Analyze only (no rendering)")
        self.report_box = QCheckBox("Save JSON/CSV report")
        vform.addRow(self.analyze_box)
        vform.addRow(self.report_box)
        form.addRow(vid)
        split.addWidget(opts)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.horizontalHeader().setSectionResizeMode(COL_FILE, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(COL_CHECK, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        right_layout.addWidget(self.table, 3)

        sel_row = QHBoxLayout()
        self.count_label = QLabel("No folder scanned yet.")
        all_btn = QPushButton("Select all")
        none_btn = QPushButton("Select none")
        all_btn.clicked.connect(lambda: self._set_all_checked(True))
        none_btn.clicked.connect(lambda: self._set_all_checked(False))
        sel_row.addWidget(self.count_label, 1)
        sel_row.addWidget(all_btn)
        sel_row.addWidget(none_btn)
        right_layout.addLayout(sel_row)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        right_layout.addWidget(self.log, 2)

        run_row = QHBoxLayout()
        self.analyze_btn = QPushButton("Analyze selected images")
        self.analyze_btn.setToolTip("Finds regions only. Nothing is exported until you choose to in step 2.")
        self.analyze_btn.clicked.connect(self.start_analysis)
        self.video_btn = QPushButton("Process selected videos (exports)")
        self.video_btn.clicked.connect(self.start_videos)
        self.csv_btn = QPushButton("Export list as CSV...")
        self.csv_btn.clicked.connect(self.export_csv)
        run_row.addWidget(self.analyze_btn)
        run_row.addWidget(self.video_btn)
        run_row.addStretch(1)
        run_row.addWidget(self.csv_btn)
        right_layout.addLayout(run_row)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([380, 900])
        return tab

    def _build_review_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)

        # left: analyzed images
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.review_count = QLabel("No images analyzed yet.")
        left_layout.addWidget(self.review_count)
        self.file_list = QListWidget()
        self.file_list.currentItemChanged.connect(self._on_file_selected)
        self.file_list.itemChanged.connect(self._on_file_item_changed)
        left_layout.addWidget(self.file_list, 1)
        row = QHBoxLayout()
        inc_all = QPushButton("Tick all")
        inc_none = QPushButton("Untick all")
        inc_all.clicked.connect(lambda: self._set_all_includes(True))
        inc_none.clicked.connect(lambda: self._set_all_includes(False))
        row.addWidget(inc_all)
        row.addWidget(inc_none)
        left_layout.addLayout(row)
        left_layout.addWidget(QLabel("Ticked images are exported."))
        split.addWidget(left)

        # centre: viewer
        centre = QWidget()
        c_layout = QVBoxLayout(centre)
        c_layout.setContentsMargins(0, 0, 0, 0)
        self.path_label = QLabel("File: -")
        self.path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.path_label.setWordWrap(True)
        self.folder_label = QLabel("Location: -")
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.folder_label.setWordWrap(True)
        open_row = QHBoxLayout()
        self.open_folder_btn = QPushButton("Open folder")
        self.open_folder_btn.clicked.connect(self._open_current_folder)
        self.copy_path_btn = QPushButton("Copy path")
        self.copy_path_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.current_path or ""))
        self.verdict_label = QLabel("")
        open_row.addWidget(self.open_folder_btn)
        open_row.addWidget(self.copy_path_btn)
        open_row.addWidget(self.verdict_label, 1)
        c_layout.addWidget(self.path_label)
        c_layout.addWidget(self.folder_label)
        c_layout.addLayout(open_row)
        self.viewer = ImageReviewView()
        self.viewer.regionToggled.connect(self._on_region_toggled)
        self.viewer.regionAdded.connect(self._on_region_added)
        self.viewer.regionSelected.connect(self._on_region_selected_in_view)
        c_layout.addWidget(self.viewer, 1)
        hint = QLabel("Click a box to blur / unblur it. Drag on the image to add your own region. "
                      "The preview is approximate; the exported blur uses the settings on the right.")
        hint.setWordWrap(True)
        c_layout.addWidget(hint)
        split.addWidget(centre)

        # right: regions and style
        side = QWidget()
        s_layout = QVBoxLayout(side)
        s_layout.setContentsMargins(0, 0, 0, 0)
        s_layout.addWidget(QLabel("Regions (ticked = blurred):"))
        self.region_list = QListWidget()
        self.region_list.itemChanged.connect(self._on_region_item_changed)
        self.region_list.currentRowChanged.connect(self._on_region_row_changed)
        s_layout.addWidget(self.region_list, 1)
        rrow = QHBoxLayout()
        r_all = QPushButton("Blur all")
        r_none = QPushButton("Blur none")
        r_all.clicked.connect(lambda: self._set_regions(True))
        r_none.clicked.connect(lambda: self._set_regions(False))
        rrow.addWidget(r_all)
        rrow.addWidget(r_none)
        s_layout.addLayout(rrow)
        self.remove_manual_btn = QPushButton("Delete selected manual region")
        self.remove_manual_btn.clicked.connect(self._remove_manual_region)
        s_layout.addWidget(self.remove_manual_btn)
        self.preview_box = QCheckBox("Preview blur on ticked regions")
        self.preview_box.setChecked(True)
        self.preview_box.toggled.connect(self._on_preview_toggled)
        s_layout.addWidget(self.preview_box)

        style = QGroupBox("Export style")
        sform = QFormLayout(style)
        self.style_combo = QComboBox()
        self.style_combo.addItem("Blur", "blur")
        self.style_combo.addItem("Solid colour", "solid")
        self.strength_spin = QSpinBox()
        self.strength_spin.setRange(3, 151)
        self.strength_spin.setSingleStep(2)
        self.strength_spin.setValue(51)
        self.shape_combo = QComboBox()
        self.shape_combo.addItem("Rectangle", "rectangle")
        self.shape_combo.addItem("Ellipse", "ellipse")
        sform.addRow("Style", self.style_combo)
        sform.addRow("Blur strength", self.strength_spin)
        sform.addRow("Shape", self.shape_combo)
        s_layout.addWidget(style)
        split.addWidget(side)
        split.setStretchFactor(1, 1)
        split.setSizes([280, 700, 320])

        # bottom: export
        exp = QGroupBox("Export (optional - nothing is written until you click Export)")
        e_layout = QHBoxLayout(exp)
        self.export_edit = QLineEdit()
        self.export_edit.setPlaceholderText("Choose where exported copies are saved...")
        e_browse = QPushButton("Browse...")
        e_browse.clicked.connect(self.browse_export)
        self.mirror_box = QCheckBox("Keep subfolder structure")
        self.mirror_box.setChecked(True)
        self.export_btn = QPushButton("Export ticked images")
        self.export_btn.clicked.connect(self.export_checked)
        self.open_export_btn = QPushButton("Open export folder")
        self.open_export_btn.setEnabled(False)
        self.open_export_btn.clicked.connect(self._open_export_folder)
        e_layout.addWidget(self.export_edit, 1)
        e_layout.addWidget(e_browse)
        e_layout.addWidget(self.mirror_box)
        e_layout.addWidget(self.export_btn)
        e_layout.addWidget(self.open_export_btn)
        layout.addWidget(exp)
        return tab

    # ------------------------------------------------------------ settings
    def _restore_settings(self):
        self.folder_edit.setText(self.settings.value("folder", ""))
        self.export_edit.setText(self.settings.value("export", ""))
        self.video_out_edit.setText(self.settings.value("video_output", self.video_out_edit.text()))

    def _save_settings(self):
        self.settings.setValue("folder", self.folder_edit.text())
        self.settings.setValue("export", self.export_edit.text())
        self.settings.setValue("video_output", self.video_out_edit.text())

    def closeEvent(self, event):
        self._save_settings()
        self.cancel_batch()
        if self.downloader:
            self.downloader.cancel()
            self.downloader.wait(3000)
        if self._tmpdir:
            self._tmpdir.cleanup()
        super().closeEvent(event)

    # ------------------------------------------------------------- detectors
    def _refresh_model_state(self, initial=False):
        present = AGE_MODEL_PATH.exists()
        self.det_age.setEnabled(present)
        if initial:
            self.det_age.setChecked(present)
        elif present:
            self.det_age.setChecked(True)
        else:
            self.det_age.setChecked(False)
        self.model_btn.setVisible(not present)
        if present:
            self.model_label.setText("Age/gender model: installed")
        else:
            self.model_label.setText(f"Age/gender model missing (~{AGE_MODEL_SIZE // (1024 * 1024)} MB)")

    def download_age_model(self):
        if self.downloader:
            self.downloader.cancel()
            return
        reply = QMessageBox.question(
            self, "Download age/gender model",
            f"Download the age/gender ONNX model (~{AGE_MODEL_SIZE // (1024 * 1024)} MB, Apache-2.0)\n"
            f"from Hugging Face (onnx-community/age-gender-prediction-ONNX)?\n\nSaved to:\n{AGE_MODEL_PATH}")
        if reply != QMessageBox.Yes:
            return
        self.downloader = ModelDownloader(AGE_MODEL_URL, AGE_MODEL_PATH, AGE_MODEL_SHA256, self)
        self.downloader.progress.connect(self._on_model_progress)
        self.downloader.finished_ok.connect(lambda: self._on_model_done(None))
        self.downloader.failed.connect(self._on_model_done)
        self.model_btn.setText("Cancel download")
        self.model_progress.setVisible(True)
        self.model_progress.setValue(0)
        self.downloader.start()

    def _on_model_progress(self, done, total):
        total = total or AGE_MODEL_SIZE
        self.model_progress.setMaximum(total)
        self.model_progress.setValue(min(done, total))

    def _on_model_done(self, error):
        self.downloader.wait()
        self.downloader = None
        self.model_progress.setVisible(False)
        self.model_btn.setText("Download model")
        self._refresh_model_state()
        if error:
            self._log(f"Model download failed: {error}")
            QMessageBox.warning(self, "Download failed", error)
        else:
            self._log("Age/gender model downloaded and verified.")

    def selected_detectors(self):
        names = []
        if self.det_nude.isChecked():
            names.append("nude")
        if self.det_age.isChecked():
            names += ["age", "gender"]
        if self.det_objects.isChecked():
            names.append("objects")
        return ",".join(names)

    # ------------------------------------------------------------ scanning
    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select folder to scan", self.folder_edit.text())
        if path:
            self.folder_edit.setText(path)
            self.scan_folder()

    def browse_video_output(self):
        path = QFileDialog.getExistingDirectory(self, "Select video output folder", self.video_out_edit.text())
        if path:
            self.video_out_edit.setText(path)

    def scan_folder(self):
        if self._busy():
            return
        folder = Path(self.folder_edit.text().strip())
        if not folder.is_dir():
            QMessageBox.warning(self, "Scan", f"Folder does not exist:\n{folder}")
            return
        self.root = folder
        mode = self.type_combo.currentIndex()
        pattern = "**/*" if self.recursive_box.isChecked() else "*"
        export_dir = Path(self.export_edit.text().strip()).resolve() if self.export_edit.text().strip() else None

        files = []
        for path in folder.glob(pattern):
            if not path.is_file():
                continue
            kind = media_kind(path)
            if kind is None or (mode == 1 and kind != "image") or (mode == 2 and kind != "video"):
                continue
            if export_dir is not None:  # never re-scan our own exports
                try:
                    path.resolve().relative_to(export_dir)
                    continue
                except ValueError:
                    pass
            files.append((path, kind))
        files.sort(key=lambda item: str(item[0]).lower())

        self.table.setRowCount(0)
        for path, kind in files:
            row = self.table.rowCount()
            self.table.insertRow(row)
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check.setCheckState(Qt.Checked)
            check.setData(Qt.UserRole, str(path))
            self.table.setItem(row, COL_CHECK, check)
            name_item = QTableWidgetItem(str(path.relative_to(folder)))
            name_item.setToolTip(str(path))
            self.table.setItem(row, COL_FILE, name_item)
            self.table.setItem(row, COL_TYPE, QTableWidgetItem(kind))
            self.table.setItem(row, COL_SIZE, QTableWidgetItem(human_size(path.stat().st_size)))
            self.table.setItem(row, COL_STATUS, QTableWidgetItem("Pending"))

        images = sum(1 for _, k in files if k == "image")
        self.count_label.setText(f"Found {images} images and {len(files) - images} videos in {folder}")
        self._log(f"Scan complete: {len(files)} media files.")
        self._save_settings()

    def _set_all_checked(self, checked):
        state = Qt.Checked if checked else Qt.Unchecked
        for row in range(self.table.rowCount()):
            self.table.item(row, COL_CHECK).setCheckState(state)

    # ------------------------------------------------------------- job runner
    def _busy(self):
        return self.process is not None or bool(self.jobs)

    def _set_busy(self, busy):
        for button in (self.analyze_btn, self.video_btn, self.export_btn):
            button.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _env_process(self, args):
        proc = QProcess(self)
        proc.setWorkingDirectory(str(APP_DIR))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        try:  # no console window flash for the engine process on Windows
            proc.setCreateProcessArgumentsModifier(lambda a: setattr(a, "flags", a.flags | 0x08000000))
        except Exception:  # noqa: BLE001 - not available on this platform
            pass
        return proc

    def _run(self, args, on_done):
        proc = self._env_process(args)
        buffer = []
        state = {"done": False}

        def read():
            data = bytes(proc.readAllStandardOutput()).decode("utf-8", "replace")
            if data:
                buffer.append(data)
                self._log_chunk(data)

        def finish(code):
            if state["done"]:
                return
            state["done"] = True
            read()
            proc.deleteLater()
            self.process = None
            on_done(code, "".join(buffer))

        proc.readyReadStandardOutput.connect(read)
        proc.finished.connect(lambda code, _status: finish(code))
        proc.errorOccurred.connect(lambda err: finish(-1) if err == QProcess.FailedToStart else None)
        self.process = proc
        proc.start(PYTHON, args)

    def _begin(self, jobs, label):
        self.jobs = jobs
        self.total_jobs = len(jobs)
        self.done_jobs = 0
        self.cancelled = False
        self.progress.setMaximum(self.total_jobs)
        self.progress.setValue(0)
        self._set_busy(True)
        self._log(f"\n=== {label}: {self.total_jobs} item(s) ===")
        self._next_job()

    def _next_job(self):
        if self.cancelled or not self.jobs:
            return self._finish()
        job = self.jobs.pop(0)
        self._set_status(job.get("row"), "Running...")
        self._log(f"\n>>> [{self.done_jobs + 1}/{self.total_jobs}] {job['label']}")
        job["start"](job)

    def _job_finished(self, job, ok, status):
        self._set_status(job.get("row"), status)
        self.done_jobs += 1
        self.progress.setValue(self.done_jobs)
        if not ok and self.stop_err_box.isChecked():
            self.cancelled = True
            for pending in self.jobs:
                self._set_status(pending.get("row"), "Cancelled")
            self.jobs = []
        self._next_job()

    def cancel_batch(self):
        self.cancelled = True
        for pending in self.jobs:
            self._set_status(pending.get("row"), "Cancelled")
        self.jobs = []
        if self.process:
            self.process.kill()

    def _finish(self):
        self._set_busy(False)
        kind = getattr(self, "_batch_kind", "")
        self._log(f"\nFinished ({self.done_jobs} processed).")
        if kind == "analyze" and self.file_list.count():
            self.tabs.setCurrentIndex(1)
            if self.file_list.currentRow() < 0:
                self.file_list.setCurrentRow(0)

    def _set_status(self, row, text):
        if row is not None and row < self.table.rowCount():
            self.table.item(row, COL_STATUS).setText(text)

    def _log(self, text):
        self.log.appendPlainText(text)

    def _log_chunk(self, data):
        for line in data.replace("\r", "\n").splitlines():
            if "@@SV_RESULT_BEGIN@@" in line:
                self._skip_log = True
                continue
            if "@@SV_RESULT_END@@" in line:
                self._skip_log = False
                continue
            if not self._skip_log and line.strip():
                self.log.appendPlainText(line.rstrip())

    def _checked_rows(self, kind):
        rows = []
        for row in range(self.table.rowCount()):
            if (self.table.item(row, COL_CHECK).checkState() == Qt.Checked
                    and self.table.item(row, COL_TYPE).text() == kind):
                rows.append(row)
        return rows

    def _common_args(self):
        args = ["--detectors", self.selected_detectors()]
        rule = self.rule_combo.currentData()
        if rule:
            args += ["-e", rule]
        extra = self.extra_edit.text().strip()
        if extra:
            args += shlex.split(extra)
        return args

    def _precheck(self):
        if self._busy():
            return False
        if not REVIEW_ENGINE.exists() or not CLI.exists():
            QMessageBox.critical(self, "SafeVision", f"Cannot find engine files in {APP_DIR}")
            return False
        if not self.selected_detectors():
            QMessageBox.information(self, "SafeVision", "Tick at least one detector.")
            return False
        return True

    # ------------------------------------------------------------- analysis
    def start_analysis(self):
        if not self._precheck():
            return
        rows = self._checked_rows("image")
        if not rows:
            QMessageBox.information(self, "Analyze", "No images selected. Scan a folder and tick some images.")
            return
        jobs = []
        for row in rows:
            path = self.table.item(row, COL_CHECK).data(Qt.UserRole)
            jobs.append({"row": row, "label": path, "path": path, "start": self._start_analyze_job})
            self._set_status(row, "Queued")
        self._batch_kind = "analyze"
        self._begin(jobs, "Analyzing (nothing is exported)")

    def _start_analyze_job(self, job):
        args = [str(REVIEW_ENGINE), "analyze", "-i", job["path"]] + self._common_args()

        def done(code, output):
            match = RESULT_RE.search(output)
            if code != 0 or not match:
                return self._job_finished(job, False, f"Error (exit {code})")
            try:
                data = json.loads(match.group(1))
            except ValueError:
                return self._job_finished(job, False, "Error (bad result)")
            count = self._store_result(job["path"], data)
            self._job_finished(job, True, f"Analyzed: {count} region(s)")

        self._run(args, done)

    def _store_result(self, path, data):
        regions = []
        for det in data.get("detections", []):
            regions.append({
                "label": det["label"], "score": det["score"], "source": det.get("source", ""),
                "category": det.get("category", ""), "box": det["box"],
                "checked": bool(det.get("default_blur")), "manual": False,
            })
        previous = self.results.get(path)
        self.results[path] = {
            "width": data.get("width"), "height": data.get("height"), "regions": regions,
            "include": any(r["checked"] for r in regions),
            "user_include": False,
            "verdict": data.get("verdict"), "underage": data.get("underage_detected"),
        }
        if previous is None:
            item = QListWidgetItem()
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setData(Qt.UserRole, path)
            self.file_list.addItem(item)
        self._refresh_file_item(path)
        self._update_review_count()
        return len(regions)

    # ------------------------------------------------------------ review UI
    def _item_for(self, path):
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.data(Qt.UserRole) == path:
                return item
        return None

    def _display_name(self, path):
        try:
            return str(Path(path).relative_to(self.root))
        except (ValueError, TypeError):
            return Path(path).name

    def _refresh_file_item(self, path):
        item = self._item_for(path)
        if item is None:
            return
        res = self.results[path]
        ticked = sum(1 for r in res["regions"] if r["checked"])
        self.file_list.blockSignals(True)  # programmatic updates must not look like user clicks
        item.setText(f"{self._display_name(path)}   [{ticked}/{len(res['regions'])} to blur]")
        item.setToolTip(path)
        item.setCheckState(Qt.Checked if res["include"] else Qt.Unchecked)
        self.file_list.blockSignals(False)

    def _update_review_count(self):
        n = len(self.results)
        inc = sum(1 for r in self.results.values() if r["include"])
        self.review_count.setText(f"{n} image(s) analyzed, {inc} ticked for export")

    def _on_file_item_changed(self, item):
        path = item.data(Qt.UserRole)
        res = self.results.get(path)
        if res is not None:
            res["include"] = item.checkState() == Qt.Checked
            res["user_include"] = True
            self._update_review_count()

    def _set_all_includes(self, state):
        for path, res in self.results.items():
            res["include"] = state
            res["user_include"] = True
            self._refresh_file_item(path)
        self._update_review_count()

    def _on_file_selected(self, item, _previous=None):
        if item is None:
            return
        path = item.data(Qt.UserRole)
        self.current_path = path
        res = self.results[path]
        image = load_qimage(path)
        if image is None:
            self.viewer.set_content(None, [])
            self.path_label.setText(f"File: {path}  (cannot be displayed)")
            return
        if res["width"] and image.width() != res["width"]:  # defensive: keep boxes aligned
            image = image.scaled(res["width"], res["height"], Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self.viewer.preview = self.preview_box.isChecked()
        self.viewer.set_content(image, res["regions"])
        self.path_label.setText(f"File: {Path(path).name}")
        self.folder_label.setText(f"Location: {Path(path).parent}")
        self.folder_label.setToolTip(path)
        verdict = res.get("verdict") or ""
        flags = []
        if res.get("underage"):
            flags.append("possible underage detected")
        self.verdict_label.setText(f"Protection verdict: {verdict}" + (f" ({', '.join(flags)})" if flags else ""))
        self._fill_region_list()

    def _fill_region_list(self):
        self.region_list.blockSignals(True)
        self.region_list.clear()
        res = self.results.get(self.current_path)
        if res:
            for i, region in enumerate(res["regions"]):
                text = f"{region['label']}" + (f"  {region['score']:.2f}" if region.get("score") else "")
                if region.get("manual"):
                    text = "Manual region"
                item = QListWidgetItem(f"{i + 1}. {text}")
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if region["checked"] else Qt.Unchecked)
                self.region_list.addItem(item)
        self.region_list.blockSignals(False)

    def _after_regions_changed(self):
        res = self.results.get(self.current_path)
        if res is None:
            return
        if not res["user_include"]:
            res["include"] = any(r["checked"] for r in res["regions"])
        self._refresh_file_item(self.current_path)
        self._update_review_count()
        self.viewer.refresh()

    def _on_region_toggled(self, index):  # click in the viewer
        res = self.results.get(self.current_path)
        if res and 0 <= index < len(res["regions"]):
            res["regions"][index]["checked"] = not res["regions"][index]["checked"]
            item = self.region_list.item(index)
            self.region_list.blockSignals(True)
            item.setCheckState(Qt.Checked if res["regions"][index]["checked"] else Qt.Unchecked)
            self.region_list.setCurrentRow(index)
            self.region_list.blockSignals(False)
            self._after_regions_changed()

    def _on_region_item_changed(self, item):  # checkbox in the list
        res = self.results.get(self.current_path)
        index = self.region_list.row(item)
        if res and 0 <= index < len(res["regions"]):
            res["regions"][index]["checked"] = item.checkState() == Qt.Checked
            self._after_regions_changed()

    def _on_region_row_changed(self, row):
        self.viewer.selected = row
        self.viewer.refresh()

    def _on_region_selected_in_view(self, index):
        self.region_list.blockSignals(True)
        self.region_list.setCurrentRow(index)
        self.region_list.blockSignals(False)

    def _on_region_added(self, box):
        res = self.results.get(self.current_path)
        if res is None:
            return
        res["regions"].append({"label": "MANUAL", "score": 0.0, "source": "manual", "category": "manual",
                               "box": box, "checked": True, "manual": True})
        self._fill_region_list()
        self.viewer.selected = len(res["regions"]) - 1
        self.region_list.setCurrentRow(self.viewer.selected)
        self._after_regions_changed()

    def _remove_manual_region(self):
        res = self.results.get(self.current_path)
        row = self.region_list.currentRow()
        if res and 0 <= row < len(res["regions"]) and res["regions"][row].get("manual"):
            del res["regions"][row]
            self.viewer.selected = -1
            self.viewer._pix_cache.clear()
            self._fill_region_list()
            self._after_regions_changed()

    def _set_regions(self, state):
        res = self.results.get(self.current_path)
        if res:
            for region in res["regions"]:
                region["checked"] = state
            self._fill_region_list()
            self._after_regions_changed()

    def _on_preview_toggled(self, state):
        self.viewer.preview = state
        self.viewer.refresh()

    def _open_current_folder(self):
        if self.current_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.current_path).parent)))

    def _open_export_folder(self):
        if self.last_export_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_export_dir)))

    # --------------------------------------------------------------- export
    def browse_export(self):
        path = QFileDialog.getExistingDirectory(self, "Select export folder", self.export_edit.text())
        if path:
            self.export_edit.setText(path)

    def _export_destination(self, src, used):
        out_root = Path(self.export_edit.text().strip())
        dest = out_root / Path(src).name
        if self.mirror_box.isChecked() and self.root:
            try:
                dest = out_root / Path(src).relative_to(self.root)
            except ValueError:
                pass
        base, n = dest, 1
        while str(dest).lower() in used:
            dest = base.with_name(f"{base.stem}_{n}{base.suffix}")
            n += 1
        used.add(str(dest).lower())
        return dest

    def export_checked(self):
        if self._busy():
            return
        todo = [(p, r) for p, r in self.results.items()
                if r["include"] and any(reg["checked"] for reg in r["regions"])]
        skipped = [p for p, r in self.results.items()
                   if r["include"] and not any(reg["checked"] for reg in r["regions"])]
        if not todo:
            QMessageBox.information(self, "Export", "No ticked images have any regions selected to blur.")
            return
        if not self.export_edit.text().strip():
            self.browse_export()
            if not self.export_edit.text().strip():
                return
        out_root = Path(self.export_edit.text().strip())
        used = set()
        plan = [(p, r, self._export_destination(p, used)) for p, r in todo]
        for src, _res, dest in plan:
            if dest.resolve() == Path(src).resolve():
                QMessageBox.warning(self, "Export", "The export folder would overwrite your original images.\n"
                                    "Choose a different export folder.")
                return
        existing = [d for _p, _r, d in plan if d.exists()]
        overwrite = True
        if existing:
            answer = QMessageBox.question(
                self, "Export", f"{len(existing)} file(s) already exist in the export folder.\n"
                "Yes = overwrite them, No = skip those files.",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if answer == QMessageBox.Cancel:
                return
            overwrite = answer == QMessageBox.Yes
        else:
            answer = QMessageBox.question(
                self, "Export", f"Export {len(plan)} image(s) with the ticked regions blurred to:\n{out_root}\n\n"
                "Originals are not modified.")
            if answer != QMessageBox.Yes:
                return

        if self._tmpdir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="safevision_export_")
        jobs = []
        for i, (src, res, dest) in enumerate(plan):
            if dest.exists() and not overwrite:
                self._log(f"Skipped (exists): {dest}")
                continue
            spec = {
                "input": src, "output": str(dest),
                "regions": [r["box"] for r in res["regions"] if r["checked"]],
                "style": self.style_combo.currentData(),
                "blur_strength": self.strength_spin.value(),
                "mask_shape": self.shape_combo.currentData(),
            }
            spec_path = Path(self._tmpdir.name) / f"spec_{i}.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            jobs.append({"row": None, "label": f"{src} -> {dest}", "spec": str(spec_path), "dest": str(dest),
                         "start": self._start_export_job})
        if skipped:
            self._log(f"{len(skipped)} ticked image(s) skipped: no regions selected.")
        if not jobs:
            return
        self.last_export_dir = out_root
        self.export_exported = 0
        self._batch_kind = "export"
        self._begin(jobs, "Exporting")

    def _start_export_job(self, job):
        def done(code, _output):
            ok = code == 0 and Path(job["dest"]).exists()
            if ok:
                self.export_exported += 1
            self._job_finished(job, ok, "Exported" if ok else f"Error (exit {code})")
            if not self.jobs and not self.process:
                self.open_export_btn.setEnabled(True)
                self._log(f"Exported {self.export_exported} image(s) to {self.last_export_dir}")

        self._run([str(REVIEW_ENGINE), "render", job["spec"]], done)

    # --------------------------------------------------------------- videos
    def start_videos(self):
        if not self._precheck():
            return
        rows = self._checked_rows("video")
        if not rows:
            QMessageBox.information(self, "Videos", "No videos selected.")
            return
        Path(self.video_out_edit.text().strip()).mkdir(parents=True, exist_ok=True)
        if QMessageBox.question(self, "Process videos",
                                f"Videos are processed and exported straight to:\n{self.video_out_edit.text()}\n\nContinue?"
                                ) != QMessageBox.Yes:
            return
        jobs = []
        for row in rows:
            path = self.table.item(row, COL_CHECK).data(Qt.UserRole)
            jobs.append({"row": row, "label": path, "path": path, "start": self._start_video_job})
            self._set_status(row, "Queued")
        self._batch_kind = "video"
        self._begin(jobs, "Processing videos")

    def _start_video_job(self, job):
        args = [str(CLI), "process", job["path"]] + self._common_args() + ["--blur"]
        args += ["--output-dir", self.video_out_edit.text().strip()]
        if self.analyze_box.isChecked():
            args.append("--analyze-only")
        if self.report_box.isChecked():
            args.append("--save-report")

        def done(code, _output):
            self._job_finished(job, code == 0, "Done" if code == 0 else f"Error (exit {code})")

        self._run(args, done)

    # -------------------------------------------------------------- export
    def export_csv(self):
        if self.table.rowCount() == 0:
            return
        default = str(Path.home() / f"safevision_scan_{datetime.now():%Y%m%d_%H%M%S}.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export summary", default, "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file", "type", "size", "status"])
            for row in range(self.table.rowCount()):
                writer.writerow([self.table.item(row, c).text() for c in (COL_FILE, COL_TYPE, COL_SIZE, COL_STATUS)])
        self._log(f"Summary written to {path}")


def main():
    app = QApplication(sys.argv)
    window = BatchFolderScanWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
