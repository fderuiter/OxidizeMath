#!/usr/bin/env python3
"""Thin CLI shim for deterministic Math Explorer brand icon generation."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from brand_icons import (  # noqa: E402
    encode_icns,
    encode_ico,
    encode_png_rgba,
    generate_all,
    main,
    render_apple_touch_icon,
    render_maskable_icon,
    render_og_image,
    render_standard_icon,
)

__all__ = [
    "encode_icns",
    "encode_ico",
    "encode_png_rgba",
    "generate_all",
    "main",
    "render_apple_touch_icon",
    "render_maskable_icon",
    "render_og_image",
    "render_standard_icon",
]

if __name__ == "__main__":
    main()
