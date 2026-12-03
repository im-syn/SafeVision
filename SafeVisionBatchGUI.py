#!/usr/bin/env python3
"""Launcher for the SafeVision Batch Folder Scan GUI.

When packaged as a Windows .exe there is no separate Python interpreter, so the
exe doubles as one: ``SafeVisionBatch.exe some_script.py args...`` runs the
script (this is how the GUI and CLI launch main.py / video.py).
"""

import os
import runpy
import sys


def _run_as_interpreter():
    if not (getattr(sys, "frozen", False) and len(sys.argv) > 1 and sys.argv[1].lower().endswith(".py")):
        return
    script = os.path.abspath(sys.argv[1])
    sys.argv = sys.argv[1:]
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:  # windowed exe with no console
            setattr(sys, name, open(os.devnull, "w"))
    sys.path.insert(0, os.path.dirname(script))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        raise
    except BaseException:  # a windowed exe would otherwise swallow this in a dialog
        import traceback
        traceback.print_exc()
        sys.exit(1)
    sys.exit(0)


_run_as_interpreter()

from apps.desktop.BatchFolderScanGUI import main  # noqa: E402

if __name__ == "__main__":
    main()
