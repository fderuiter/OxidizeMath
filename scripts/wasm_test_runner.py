#!/usr/bin/env python3
"""Thin CLI shim for headless Chromium wasm32-unknown-unknown test execution."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from wasm_runner import (  # noqa: E402
    INDEX_HTML,
    PRODUCTION_CSP,
    RUNNER_JS,
    DiscoveredTest,
    TestRunnerOptions,
    WasmBinarySummary,
    WasmTestRequestHandler,
    _launch_chromium_suite,
    filter_tests,
    inspect_wasm_binary,
    main,
    parse_cargo_test_args,
    print_runner_help,
)

__all__ = [
    "INDEX_HTML",
    "PRODUCTION_CSP",
    "RUNNER_JS",
    "DiscoveredTest",
    "TestRunnerOptions",
    "WasmBinarySummary",
    "WasmTestRequestHandler",
    "_launch_chromium_suite",
    "filter_tests",
    "inspect_wasm_binary",
    "main",
    "parse_cargo_test_args",
    "print_runner_help",
]

if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    try:
        sys.exit(main())
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        sys.exit(0)
