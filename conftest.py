"""Make repository-root modules (training/evaluation entry points, ``core``)
importable from the test suite regardless of how pytest is invoked."""

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
