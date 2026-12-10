#!/usr/bin/env python3
"""Capture light and dark README screenshots of the Math Explorer web app.

Serves a built web bundle (``trunk build --release`` output) on localhost,
opens deep links with headless Chromium in both color schemes, and writes
WebP files to docs/assets/screenshots/.

Usage:
    (cd apps/math_explorer_gui && trunk build --release)
    python3 scripts/readme/capture_readme_screenshots.py --dist apps/math_explorer_gui/dist

Requires the ``playwright`` and ``pillow`` Python packages and a Playwright
Chromium build. Set PLAYWRIGHT_CHROMIUM_EXECUTABLE to reuse a preinstalled
Chromium binary.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import io
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from web_test_common import (  # noqa: E402
    WEBGL_SWIFTSHADER_ARGS,
    ReusableThreadingTCPServer,
    raise_nofile_limit,
)

VIEWPORT = {"width": 1280, "height": 760}
BOOT_TIMEOUT_MS = 120_000

# (file stem, URL fragment, settle time in ms, optional clip as x, y, width, height).
# Fragments use the app's #tab=<slug> share format; an empty fragment is a cold start,
# which opens the Starter & Challenge Gallery.
VIEWS = [
    ("chaos-attractor", "#tab=chaos", 30_000, None),
    ("starter-gallery", "", 4_000, (250, 72, 782, 616)),
    ("quantum-wave", "#tab=quantum", 4_000, (280, 118, 722, 390)),
]


class DistHandler(http.server.SimpleHTTPRequestHandler):
    """Static handler that serves .wasm with the MIME type browsers require."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "text/javascript",
    }

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def serve(dist: Path) -> tuple[ReusableThreadingTCPServer, str]:
    """Start a background HTTP server for dist and return it with its base URL."""
    handler = functools.partial(DistHandler, directory=str(dist))
    server = ReusableThreadingTCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def wait_for_app(page, settle_ms: int) -> None:
    """Wait until the loading shell is gone and the egui canvas is painted."""
    page.wait_for_selector("canvas", state="attached", timeout=BOOT_TIMEOUT_MS)
    page.wait_for_function(
        """() => {
            const el = document.getElementById('loading_indicator');
            return !el || el.hidden || getComputedStyle(el).display === 'none'
                || getComputedStyle(el).visibility === 'hidden';
        }""",
        timeout=BOOT_TIMEOUT_MS,
    )
    page.wait_for_timeout(settle_ms)


def save_webp(png: bytes, path: Path) -> int:
    """Convert a PNG screenshot to lossy WebP and return the byte size."""
    from PIL import Image

    with Image.open(io.BytesIO(png)) as img:
        img.convert("RGB").save(path, "WEBP", quality=82, method=6)
    return path.stat().st_size


def capture(browser, base_url: str, out: Path) -> None:
    """Capture every view in both color schemes."""
    for stem, fragment, settle_ms, clip in VIEWS:
        for scheme in ("light", "dark"):
            context = browser.new_context(
                viewport=VIEWPORT, color_scheme=scheme, device_scale_factor=1
            )
            page = context.new_page()
            page.goto(base_url + fragment)
            wait_for_app(page, settle_ms)
            shot_clip = (
                None
                if clip is None
                else dict(zip(("x", "y", "width", "height"), clip, strict=True))
            )
            target = out / f"{stem}-{scheme}.webp"
            size = save_webp(page.screenshot(clip=shot_clip), target)
            print(f"wrote {target.relative_to(ROOT)} ({size} bytes)")
            context.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dist", type=Path, default=ROOT / "apps" / "math_explorer_gui" / "dist"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "docs" / "assets" / "screenshots"
    )
    args = parser.parse_args()
    if not (args.dist / "index.html").is_file():
        print(
            f"{args.dist} has no index.html; run `trunk build --release` in apps/math_explorer_gui first"
        )
        return 1

    from playwright.sync_api import sync_playwright

    raise_nofile_limit()
    args.out.mkdir(parents=True, exist_ok=True)
    server, base_url = serve(args.dist)
    executable = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE") or None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                args=WEBGL_SWIFTSHADER_ARGS, executable_path=executable
            )
            capture(browser, base_url, args.out)
            browser.close()
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
