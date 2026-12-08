"""Headless Chromium Playwright smoke and fault-injection gate package."""

from .suite import main, run_smoke_suite

__all__ = ["main", "run_smoke_suite"]
