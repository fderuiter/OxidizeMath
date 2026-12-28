#!/usr/bin/env python3
"""Deterministic Playwright capture pipeline for Living README visual assets.

Reuses scripts/playwright_smoke/ server and Chromium SwiftShader helpers to boot
apps/math_explorer_gui/dist in light and dark color schemes, capture hero and
cropped feature panels, recompress PNG output losslessly, and rasterize
docs/assets/social-preview.svg to 1280x640 docs/assets/social-preview.png.
"""

from __future__ import annotations

import argparse
import functools
import struct
import sys
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path

from playwright.sync_api import Browser, FloatRect, sync_playwright

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from playwright_smoke.browser import BrowserPool  # noqa: E402
from playwright_smoke.server import (  # noqa: E402
    CspDistRequestHandler,
    configure_mimetypes,
    load_and_verify_production_csp,
)
from web_test_common import (  # noqa: E402
    WEBGL_SWIFTSHADER_ARGS,
    ReusableThreadingTCPServer,
    raise_nofile_limit,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIST_DIR = REPO_ROOT / "apps" / "math_explorer_gui" / "dist"
DEFAULT_TRUNK_TOML = REPO_ROOT / "apps" / "math_explorer_gui" / "Trunk.toml"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "assets"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class CaptureSpec:
    name: str
    url_fragment: str
    viewport_width: int = 1280
    viewport_height: int = 720
    crop_box: tuple[int, int, int, int] | None = None

    def clip(self) -> FloatRect:
        """Returns the captured page region, defaulting to the full viewport."""
        left, top, right, bottom = self.crop_box or (0, 0, self.viewport_width, self.viewport_height)
        return {"x": left, "y": top, "width": right - left, "height": bottom - top}


CAPTURE_SPECS: tuple[CaptureSpec, ...] = (
    CaptureSpec(name="workbench-hero", url_fragment="#tab=chaos"),
    CaptureSpec(
        name="feature-chaos-panel",
        url_fragment="#tab=chaos",
        crop_box=(240, 48, 1260, 700),
    ),
    CaptureSpec(
        name="feature-mri-panel",
        url_fragment="#tab=mri",
        crop_box=(240, 48, 1260, 700),
    ),
    CaptureSpec(
        name="feature-traceability-panel",
        url_fragment="#tab=traceability",
        crop_box=(200, 48, 1260, 700),
    ),
)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def optimize_png(path: Path) -> None:
    """Losslessly recompress a Chromium screenshot's image data at the highest zlib level."""
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{path} is not a PNG file")
    header, idat, trailer = PNG_SIGNATURE, b"", b""
    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        (length,) = struct.unpack_from(">I", data, offset)
        kind = data[offset + 4 : offset + 8]
        end = offset + 12 + length
        if kind == b"IDAT":
            idat += data[offset + 8 : end - 4]
        elif idat:
            trailer += data[offset:end]
        else:
            header += data[offset:end]
        offset = end
    recompressed = _png_chunk(b"IDAT", zlib.compress(zlib.decompress(idat), level=9))
    optimized = header + recompressed + trailer
    if len(optimized) < len(data):
        path.write_bytes(optimized)


def render_social_preview(svg_path: Path, png_path: Path) -> None:
    """Rasterize social-preview.svg to a crisp 1280x640 PNG using Chromium."""
    if not svg_path.is_file():
        raise FileNotFoundError(f"Missing social preview SVG at {svg_path}")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=["--no-sandbox"])
        try:
            ctx = browser.new_context(
                viewport={"width": 1280, "height": 640},
                device_scale_factor=1,
            )
            page = ctx.new_page()
            page.goto(svg_path.resolve().as_uri(), wait_until="load")
            page.screenshot(path=str(png_path), full_page=False)
            ctx.close()
        finally:
            browser.close()
    optimize_png(png_path)
    print(f"[OK] Rendered social preview: {png_path} ({png_path.stat().st_size} bytes)")


def _capture_single_view(
    browser: Browser,
    base_url: str,
    spec: CaptureSpec,
    scheme: str,
    out_dir: Path,
) -> Path:
    ctx = browser.new_context(
        viewport={"width": spec.viewport_width, "height": spec.viewport_height},
        color_scheme=scheme,
        device_scale_factor=1,
    )
    out_path = out_dir / f"{spec.name}-{scheme}.png"
    try:
        page = ctx.new_page()
        page.goto(f"{base_url}/{spec.url_fragment}", wait_until="domcontentloaded")
        page.locator("#loading_indicator").wait_for(state="hidden", timeout=25_000)
        page.locator("#the_canvas_id").wait_for(state="visible", timeout=10_000)
        page.wait_for_timeout(1_200)
        page.screenshot(path=str(out_path), clip=spec.clip())
    finally:
        ctx.close()
    optimize_png(out_path)
    print(f"[OK] Captured {out_path.name} ({out_path.stat().st_size} bytes)")
    return out_path


def capture_workbench_views(dist_dir: Path, trunk_toml: Path, out_dir: Path) -> list[Path]:
    """Serve apps/math_explorer_gui/dist and capture light/dark workbench views."""
    if not (dist_dir / "index.html").is_file():
        raise FileNotFoundError(
            f"Built WASM dist not found at {dist_dir}. "
            "Run 'cd apps/math_explorer_gui && trunk build --release' first."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_mimetypes()
    raise_nofile_limit()

    CspDistRequestHandler.csp_header = load_and_verify_production_csp(trunk_toml, dist_dir)
    handler = functools.partial(CspDistRequestHandler, directory=str(dist_dir))
    server = ReusableThreadingTCPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    written: list[Path] = []
    try:
        with sync_playwright() as pw:
            pool = BrowserPool(pw, list(WEBGL_SWIFTSHADER_ARGS))
            try:
                for spec in CAPTURE_SPECS:
                    for scheme in ("light", "dark"):
                        written.append(_capture_single_view(pool.browser, base_url, spec, scheme, out_dir))
            finally:
                pool.close()
    finally:
        server.shutdown()
        server.server_close()
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture light and dark README assets via Playwright.")
    parser.add_argument("--dist-dir", type=Path, default=DEFAULT_DIST_DIR)
    parser.add_argument("--trunk-toml", type=Path, default=DEFAULT_TRUNK_TOML)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--render-social-preview",
        action="store_true",
        help="Rasterize docs/assets/social-preview.svg to 1280x640 docs/assets/social-preview.png.",
    )
    parser.add_argument(
        "--social-only",
        action="store_true",
        help="Only render social-preview.png without booting apps/math_explorer_gui/dist.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.render_social_preview or args.social_only:
        render_social_preview(args.out_dir / "social-preview.svg", args.out_dir / "social-preview.png")
    if not args.social_only:
        capture_workbench_views(args.dist_dir, args.trunk_toml, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
