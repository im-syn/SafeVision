#!/usr/bin/env python3
"""Frozen-build helper: lets SafeVisionEngine.exe act like ``python script.py args``.

The packaged GUI has no separate Python interpreter, so it launches this exe to run
safeVisionCLI.py / main.py / video.py. Kept separate from the GUI exe so PyQt5 and
onnxruntime never load in the same process.
"""

import faulthandler
import os
import runpy
import sys
import traceback


def main():
    faulthandler.enable()
    if len(sys.argv) < 2 or not sys.argv[1].lower().endswith(".py"):
        print("usage: SafeVisionEngine.exe <script.py> [args...]")
        return 2
    script = os.path.abspath(sys.argv[1])
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(script))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    except BaseException:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
