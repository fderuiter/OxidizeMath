#!/usr/bin/env python3
"""Thin CLI shim for headless Chromium Playwright smoke and fault-injection checks."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from playwright_smoke import main, run_smoke_suite  # noqa: E402

__all__ = ["main", "run_smoke_suite"]

if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
