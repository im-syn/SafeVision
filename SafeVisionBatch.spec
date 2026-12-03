# PyInstaller spec: pyinstaller SafeVisionBatch.spec
from pathlib import Path

root = Path(SPECPATH)
scripts = ["main.py", "video.py", "safeVisionCLI.py", "age_gender_detector.py",
           "object_detector.py", "safevision_utils.py", "marker_export.py", "BlurException.rule"]
datas = [(str(root / f), ".") for f in scripts]
for folder in ("Models", "rule_templates", "settings"):
    if (root / folder).exists():
        datas.append((str(root / folder), folder))

a = Analysis(
    ["SafeVisionBatchGUI.py"],
    pathex=[str(root)],
    datas=datas,
    hiddenimports=["cv2", "numpy", "onnx", "onnxruntime", "PIL", "tqdm", "colorama",
                   "ffmpeg", "age_gender_detector", "object_detector",
                   "safevision_utils", "marker_export"],
    excludes=["tkinter"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SafeVisionBatch", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="SafeVisionBatch")
