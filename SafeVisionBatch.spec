# PyInstaller spec: pyinstaller SafeVisionBatch.spec
# Builds two exes in one folder: SafeVisionBatch.exe (GUI, PyQt5) and
# SafeVisionEngine.exe (runs the detection scripts; onnxruntime/OpenCV, no Qt).
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

root = Path(SPECPATH)
scripts = ["main.py", "video.py", "safeVisionCLI.py", "review_engine.py", "age_gender_detector.py",
           "object_detector.py", "safevision_utils.py", "marker_export.py", "BlurException.rule"]
datas = [(str(root / f), ".") for f in scripts]
for folder in ("Models", "rule_templates", "settings"):
    if (root / folder).exists():
        datas.append((str(root / folder), folder))

# Bundle OpenCV completely (native module, bootstrap files, Haar cascade data) so
# cv2.CascadeClassifier etc. work inside the frozen engine.
cv2_datas, cv2_binaries, cv2_hidden = collect_all("cv2")

engine = Analysis(
    ["engine_runner.py"],
    pathex=[str(root)],
    datas=datas + cv2_datas,
    binaries=cv2_binaries,
    hiddenimports=["cv2", "numpy", "onnx", "onnxruntime", "PIL", "tqdm", "colorama", "ffmpeg",
                   "age_gender_detector", "object_detector", "safevision_utils", "marker_export"] + cv2_hidden,
    excludes=["tkinter", "PyQt5"],
)
gui = Analysis(
    ["SafeVisionBatchGUI.py"],
    pathex=[str(root)],
    excludes=["tkinter", "cv2", "onnx", "onnxruntime", "numpy", "PIL"],
)
MERGE((engine, "engine_runner", "SafeVisionEngine"), (gui, "SafeVisionBatchGUI", "SafeVisionBatch"))

engine_pyz = PYZ(engine.pure)
engine_exe = EXE(engine_pyz, engine.scripts, [], exclude_binaries=True,
                 name="SafeVisionEngine", console=True)
gui_pyz = PYZ(gui.pure)
gui_exe = EXE(gui_pyz, gui.scripts, [], exclude_binaries=True,
              name="SafeVisionBatch", console=False)
COLLECT(engine_exe, engine.binaries, engine.datas,
        gui_exe, gui.binaries, gui.datas,
        name="SafeVisionBatch")
