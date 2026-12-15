"""CLI entry point for TAIMMA 2027 Paper 219 camera-ready post-review experiments."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from taimma.experiments.camera_ready.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
