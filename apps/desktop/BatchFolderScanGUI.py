#!/usr/bin/env python3
"""SafeVision Batch Folder Scan GUI.

Scan a whole folder (optionally recursive) for images and videos, pick which
files to process, and run each one through ``safeVisionCLI.py process`` with
live progress, per-file status, and a CSV summary.

It reuses the existing engines unchanged, so every file is handled exactly as
if you had run ``safeVisionCLI.py process <file>`` yourself.
"""

import csv
import hashlib
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt, QProcess, QProcessEnvironment, QSettings, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QFormLayout,
)

if getattr(sys, "frozen", False):  # PyInstaller build: bundled files live here
    APP_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    # The frozen GUI has no Python: engine scripts run through the sibling engine exe.
    PYTHON = str(Path(sys.executable).parent / "SafeVisionEngine.exe")
else:
    APP_DIR = Path(__file__).resolve().parents[2]
    PYTHON = sys.executable
CLI = APP_DIR / "safeVisionCLI.py"
RULE_DIR = APP_DIR / "rule_templates"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}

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


class BatchFolderScanWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SafeVision - Batch Folder Scan")
        self.resize(1200, 780)
        self.settings = QSettings("SafeVision", "BatchFolderScan")

        self.root = None
        self.queue = []          # table row indexes waiting to run
        self.current_row = None
        self.total_jobs = 0
        self.done_jobs = 0
        self.cancelled = False
        self.process = None

        self._build_ui()
        self._restore_settings()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        # Source row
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

        # Options + table
        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split, 1)

        opts = QGroupBox("Processing options")
        form = QFormLayout(opts)
        self.rule_combo = QComboBox()
        self.rule_combo.addItem("(use active settings)", "")
        if RULE_DIR.exists():
            for rule in sorted(RULE_DIR.glob("*.rule")):
                self.rule_combo.addItem(rule.stem, str(rule))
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

        self.out_edit = QLineEdit(str(APP_DIR / "output" / "batch"))
        out_browse = QPushButton("...")
        out_browse.setMaximumWidth(32)
        out_browse.clicked.connect(self.browse_output)
        out_row = QHBoxLayout()
        out_row.addWidget(self.out_edit)
        out_row.addWidget(out_browse)
        form.addRow("Output folder", out_row)

        self.mirror_box = QCheckBox("Keep subfolder structure in output")
        self.mirror_box.setChecked(True)
        self.skip_box = QCheckBox("Skip files that already have output")
        self.blur_box = QCheckBox("Apply blur/mask to detections")
        self.blur_box.setChecked(True)
        self.analyze_box = QCheckBox("Videos: analyze only (no rendering)")
        self.report_box = QCheckBox("Videos: save JSON/CSV report")
        self.policy_box = QCheckBox("Flag child-protection policy blocks")
        self.underage_box = QCheckBox("Flag estimated-underage detections")
        self.stop_err_box = QCheckBox("Stop batch on first error")
        for w in (self.mirror_box, self.skip_box, self.blur_box, self.analyze_box,
                  self.report_box, self.policy_box, self.underage_box, self.stop_err_box):
            form.addRow(w)
        self.extra_edit = QLineEdit()
        self.extra_edit.setPlaceholderText("e.g. --providers CPUExecutionProvider")
        form.addRow("Extra CLI args", self.extra_edit)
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
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([360, 840])

        # Run row
        run_row = QHBoxLayout()
        self.progress = QProgressBar()
        self.run_btn = QPushButton("Process selected")
        self.run_btn.clicked.connect(self.start_batch)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_batch)
        self.csv_btn = QPushButton("Export CSV...")
        self.csv_btn.clicked.connect(self.export_csv)
        run_row.addWidget(self.progress, 1)
        run_row.addWidget(self.run_btn)
        run_row.addWidget(self.cancel_btn)
        run_row.addWidget(self.csv_btn)
        outer.addLayout(run_row)

    # ------------------------------------------------------------ settings
    def _restore_settings(self):
        self.folder_edit.setText(self.settings.value("folder", ""))
        self.out_edit.setText(self.settings.value("output", self.out_edit.text()))

    def _save_settings(self):
        self.settings.setValue("folder", self.folder_edit.text())
        self.settings.setValue("output", self.out_edit.text())

    def closeEvent(self, event):
        self._save_settings()
        self.cancel_batch()
        if self.downloader:
            self.downloader.cancel()
            self.downloader.wait(3000)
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

    def browse_output(self):
        path = QFileDialog.getExistingDirectory(self, "Select output folder", self.out_edit.text())
        if path:
            self.out_edit.setText(path)

    def scan_folder(self):
        if self._running():
            return
        folder = Path(self.folder_edit.text().strip())
        if not folder.is_dir():
            QMessageBox.warning(self, "Scan", f"Folder does not exist:\n{folder}")
            return
        self.root = folder
        mode = self.type_combo.currentIndex()
        pattern = "**/*" if self.recursive_box.isChecked() else "*"
        out_dir = Path(self.out_edit.text().strip() or ".").resolve()

        files = []
        for path in folder.glob(pattern):
            if not path.is_file():
                continue
            kind = media_kind(path)
            if kind is None or (mode == 1 and kind != "image") or (mode == 2 and kind != "video"):
                continue
            try:  # never re-scan our own output
                path.resolve().relative_to(out_dir)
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
            self.table.setItem(row, COL_FILE, QTableWidgetItem(str(path.relative_to(folder))))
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

    # ---------------------------------------------------------- processing
    def _running(self):
        return self.process is not None

    def start_batch(self):
        if self._running():
            return
        if not CLI.exists():
            QMessageBox.critical(self, "SafeVision", f"Cannot find {CLI}")
            return
        self.queue = [
            row for row in range(self.table.rowCount())
            if self.table.item(row, COL_CHECK).checkState() == Qt.Checked
        ]
        if not self.queue:
            QMessageBox.information(self, "Process", "No files selected. Scan a folder and tick some files.")
            return
        if not self.selected_detectors():
            QMessageBox.information(self, "Process", "Tick at least one detector.")
            return
        Path(self.out_edit.text().strip()).mkdir(parents=True, exist_ok=True)
        for row in self.queue:
            self._set_status(row, "Queued")
        self.total_jobs = len(self.queue)
        self.done_jobs = 0
        self.cancelled = False
        self.progress.setMaximum(self.total_jobs)
        self.progress.setValue(0)
        self._set_busy(True)
        self._log(f"Starting batch of {self.total_jobs} file(s).")
        self._next_job()

    def _output_path(self, src):
        out_root = Path(self.out_edit.text().strip())
        if self.mirror_box.isChecked() and self.root:
            try:
                return out_root / src.relative_to(self.root)
            except ValueError:
                pass
        return out_root / src.name

    def _build_command(self, src, kind):
        out_path = self._output_path(src)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        args = [str(CLI), "process", str(src)]
        rule = self.rule_combo.currentData()
        if rule:
            args += ["-e", rule]
        args += ["--detectors", self.selected_detectors()]
        if self.blur_box.isChecked():
            args.append("--blur")
        if kind == "image":
            args += ["-o", str(out_path)]
            if self.policy_box.isChecked():
                args.append("--fail-on-policy")
            if self.underage_box.isChecked():
                args.append("--fail-on-underage")
        else:
            args += ["--output-dir", str(out_path.parent)]
            if self.analyze_box.isChecked():
                args.append("--analyze-only")
            if self.report_box.isChecked():
                args.append("--save-report")
        extra = self.extra_edit.text().strip()
        if extra:
            import shlex
            args += shlex.split(extra)
        return args, out_path

    def _next_job(self):
        if self.cancelled or not self.queue:
            return self._finish()
        row = self.queue.pop(0)
        src = Path(self.table.item(row, COL_CHECK).data(Qt.UserRole))
        kind = self.table.item(row, COL_TYPE).text()
        args, out_path = self._build_command(src, kind)

        if self.skip_box.isChecked() and kind == "image" and out_path.exists():
            self._set_status(row, "Skipped (exists)")
            self._job_done()
            return self._next_job()

        self.current_row = row
        self._set_status(row, "Running...")
        self.table.scrollToItem(self.table.item(row, COL_FILE))
        self._log(f"\n>>> [{self.done_jobs + 1}/{self.total_jobs}] {src}")

        proc = QProcess(self)
        proc.setWorkingDirectory(str(APP_DIR))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._read_output)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        self.process = proc
        try:  # no console window flash for the engine process on Windows
            proc.setCreateProcessArgumentsModifier(
                lambda a: setattr(a, "flags", a.flags | 0x08000000))
        except Exception:
            pass
        proc.start(PYTHON, args)

    def _read_output(self):
        if self.process:
            text = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
            text = text.replace("\r", "\n")
            for line in text.splitlines():
                if line.strip():
                    self.log.appendPlainText(line.rstrip())

    def _on_finished(self, code, _status):
        self._read_output()
        row = self.current_row
        if self.cancelled:
            self._set_status(row, "Cancelled")
        elif code == 0:
            self._set_status(row, "Done")
        elif code == 2 and self.policy_box.isChecked():
            self._set_status(row, "Blocked/failed (exit 2)")
        elif code == 3 and self.underage_box.isChecked():
            self._set_status(row, "Flagged: underage (exit 3)")
        else:
            self._set_status(row, f"Error (exit {code})")
            if self.stop_err_box.isChecked():
                self.cancelled = True
                self.queue.clear()
        self.process.deleteLater()
        self.process = None
        self._job_done()
        self._next_job()

    def _on_error(self, err):
        if err == QProcess.FailedToStart and self.process:
            self._log("Failed to start Python process.")
            self._set_status(self.current_row, "Error (start failed)")
            self.process.deleteLater()
            self.process = None
            self._job_done()
            self._next_job()

    def _job_done(self):
        self.done_jobs += 1
        self.progress.setValue(self.done_jobs)

    def cancel_batch(self):
        self.cancelled = True
        for row in self.queue:
            self._set_status(row, "Cancelled")
        self.queue.clear()
        if self.process:
            self.process.kill()

    def _finish(self):
        self._set_busy(False)
        statuses = [self.table.item(r, COL_STATUS).text() for r in range(self.table.rowCount())]
        ok = sum(s == "Done" for s in statuses)
        bad = sum(s.startswith(("Error", "Blocked", "Flagged")) for s in statuses)
        self._log(f"\nBatch finished: {ok} done, {bad} flagged/errors, {self.done_jobs} processed.")

    def _set_busy(self, busy):
        self.run_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _set_status(self, row, text):
        if row is not None:
            self.table.item(row, COL_STATUS).setText(text)

    def _log(self, text):
        self.log.appendPlainText(text)

    # -------------------------------------------------------------- export
    def export_csv(self):
        if self.table.rowCount() == 0:
            return
        default = str(Path(self.out_edit.text()) / f"batch_{datetime.now():%Y%m%d_%H%M%S}.csv")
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
