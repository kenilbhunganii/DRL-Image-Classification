"""Makes the existing backend packages (agents/, classifiers/, environment/, ...) importable from the frontend.

The frontend lives in <project>/app. The backend lives in <project>. We only add the project root and the app
folder to sys.path; no backend file is modified or copied.
"""
from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

for _p in (str(ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
