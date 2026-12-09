"""Shared loader for apps/math_explorer_gui/web_shell_contract.json in Playwright smoke tests."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

CONTRACT_PATH = (
    Path(__file__).resolve().parents[2]
    / "apps"
    / "math_explorer_gui"
    / "web_shell_contract.json"
)


@lru_cache(maxsize=1)
def load_shell_contract() -> dict[str, Any]:
    with CONTRACT_PATH.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def _shell_paths() -> dict[str, Any]:
    shell_paths: dict[str, Any] = load_shell_contract()["shell_paths"]
    return shell_paths


def sw_cache_prefix() -> str:
    return str(_shell_paths()["sw_cache_prefix"])


def required_happy_path_assets() -> tuple[str, ...]:
    paths = _shell_paths()
    return tuple(f"/{entry}" for entry in (*paths["stylesheets"], *paths["startup_assets"]))


def expected_preboot_assets() -> frozenset[str]:
    return frozenset(("/", *required_happy_path_assets()))


def unrouted_shell_suffixes() -> tuple[str, ...]:
    return tuple(path for path in required_happy_path_assets() if not path.endswith(".wasm"))


def core_sw_cache_paths() -> list[str]:
    return [
        f"/{entry.removeprefix('./')}"
        for entry in _shell_paths()["core_sw_paths"]
        if entry not in ("./", "./sw.js")
    ]


def optional_sw_cache_paths() -> list[str]:
    return [
        f"/{entry.removeprefix('./')}"
        for entry in _shell_paths()["optional_sw_paths"]
        if entry.removeprefix("./")
    ]


def full_sw_cache_paths() -> list[str]:
    return [
        *core_sw_cache_paths(),
        "/math_explorer_gui.js",
        "/traceability_manifest.json",
        *optional_sw_cache_paths(),
    ]


def offline_manifest_and_icon_paths() -> list[str]:
    return ["/traceability_manifest.json", *optional_sw_cache_paths()]
