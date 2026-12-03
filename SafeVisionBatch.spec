# PyInstaller spec: pyinstaller SafeVisionBatch.spec
import importlib.util
from pathlib import Path

root = Path(SPECPATH)
scripts = ["main.py", "video.py", "safeVisionCLI.py", "age_gender_detector.py",
           "object_detector.py", "safevision_utils.py", "marker_export.py", "BlurException.rule"]
datas = [(str(root / f), ".") for f in scripts]
for folder in ("Models", "rule_templates", "settings"):
    if (root / folder).exists():
        datas.append((str(root / folder), folder))

# onnxruntime is bundled as plain files: PyInstaller's own analysis imports it in a
# process that already loaded PyQt5, which crashes on Windows. The GUI never imports
# it itself; the engine scripts (run in separate processes) find it on sys.path.
ort_spec = importlib.util.find_spec("onnxruntime")
if ort_spec and ort_spec.submodule_search_locations:
    datas.append((list(ort_spec.submodule_search_locations)[0], "onnxruntime"))

a = Analysis(
    ["SafeVisionBatchGUI.py"],
    pathex=[str(root)],
    datas=datas,
    hiddenimports=["cv2", "numpy", "onnx", "PIL", "flatbuffers", "packaging", "google.protobuf", "tqdm", "colorama",
                   "ffmpeg", "age_gender_detector", "object_detector",
                   "safevision_utils", "marker_export"],
    excludes=["tkinter", "onnxruntime"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SafeVisionBatch", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="SafeVisionBatch")
