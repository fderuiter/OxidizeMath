"""Suite orchestration and CLI entrypoint for Playwright Chromium smoke checks."""

from __future__ import annotations

import argparse
import functools
import subprocess
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright
from web_test_common import (
    WEBGL_DISABLED_ARGS,
    WEBGL_SWIFTSHADER_ARGS,
    ReusableThreadingTCPServer,
    raise_nofile_limit,
)

from .a11y import run_forced_colors_and_recovery_overlay_checks
from .browser import (
    BrowserPool,
    run_with_crash_retry,
    verify_disabled_webgl_regression_detection,
    verify_network_regression_detection,
)
from .faults import (
    run_fault_scenario,
    run_html_wasm_and_reduced_motion_checks,
    run_internal_error_and_fallback_compile_checks,
)
from .happy_path import run_happy_path_check
from .offline_recovery import run_offline_sw_shell_recovery_check
from .panic_recovery import run_runtime_panic_quarantine_and_reset_checks
from .pwa_cache import run_parallel_preload_and_sw_http_cache_check
from .server import (
    CspDistRequestHandler,
    configure_mimetypes,
    load_and_verify_production_csp,
    verify_stamped_dist_artifacts,
)
from .stream_progress import (
    run_compressed_progress_and_aria_check,
    run_truncated_stream_check,
)


def _run_webgl_pool_checks(
    webgl_pool: BrowserPool,
    base_url: str,
    dist_dir: Path,
    csp: str,
    wasm_size: int,
    br_size: int,
    gz_size: int,
    screenshot_dir: Path | None,
    check_regressions: bool,
) -> None:
    run_with_crash_retry(
        webgl_pool,
        "happy_path",
        lambda b: run_happy_path_check(b, base_url, csp, screenshot_dir),
    )
    run_with_crash_retry(
        webgl_pool,
        "forced_colors_and_recovery_overlay",
        lambda b: run_forced_colors_and_recovery_overlay_checks(
            b, base_url, dist_dir, screenshot_dir
        ),
    )
    run_with_crash_retry(
        webgl_pool,
        "runtime_panic_quarantine_and_reset",
        lambda b: run_runtime_panic_quarantine_and_reset_checks(
            b, base_url, dist_dir, screenshot_dir
        ),
    )
    run_with_crash_retry(
        webgl_pool,
        "parallel_preload_and_sw_http_cache",
        lambda b: run_parallel_preload_and_sw_http_cache_check(b, dist_dir, csp),
    )
    run_with_crash_retry(
        webgl_pool,
        "offline_sw_shell_recovery",
        lambda b: run_offline_sw_shell_recovery_check(
            b,
            base_url,
            screenshot_dir / "smoke_offline_sw_shell_recovery.png" if screenshot_dir else None,
        ),
    )
    run_with_crash_retry(
        webgl_pool,
        "fault_missing_wasm",
        lambda b: run_fault_scenario(
            b,
            base_url,
            "fault_missing_wasm",
            "network",
            "/",
            lambda page: page.route(
                "**/math_explorer_gui_bg.wasm*",
                lambda route: route.fulfill(
                    status=404, content_type="text/plain", body=b"Not Found"
                ),
            ),
            screenshot_dir / "smoke_fault_network_wasm_404.png" if screenshot_dir else None,
        ),
    )
    run_with_crash_retry(
        webgl_pool,
        "fault_broken_loader_script",
        lambda b: run_fault_scenario(
            b,
            base_url,
            "fault_broken_loader_script",
            "network",
            "/",
            lambda page: page.route(
                "**/math_explorer_gui.js*",
                lambda route: route.fulfill(
                    status=404, content_type="text/plain", body=b"Not Found"
                ),
            ),
        ),
    )
    run_with_crash_retry(
        webgl_pool,
        "fault_broken_bootstrap_script",
        lambda b: run_fault_scenario(
            b,
            base_url,
            "fault_broken_bootstrap_script",
            "network",
            "/",
            lambda page: page.route(
                "**/bootstrap.js*",
                lambda route: route.fulfill(
                    status=500, content_type="text/plain", body=b"Server Error"
                ),
            ),
        ),
    )
    run_with_crash_retry(
        webgl_pool,
        "fault_corrupt_wasm",
        lambda b: run_fault_scenario(
            b,
            base_url,
            "fault_corrupt_wasm",
            "compile",
            "/",
            lambda page: page.route(
                "**/math_explorer_gui_bg.wasm*",
                lambda route: route.fulfill(
                    status=200,
                    content_type="application/wasm",
                    body=b"corrupted-wasm-payload-bytes",
                ),
            ),
            screenshot_dir / "smoke_fault_compile_corrupt_wasm.png" if screenshot_dir else None,
        ),
    )
    run_with_crash_retry(
        webgl_pool,
        "fault_html_wasm_fallback",
        lambda b: run_html_wasm_and_reduced_motion_checks(
            b,
            base_url,
            dist_dir,
            screenshot_dir / "smoke_fault_network_html_wasm.png" if screenshot_dir else None,
        ),
    )
    for trunc_scenario, trunc_mode, trunc_shot in (
        (
            "fault_wasm_socket_drop_identity",
            "drop_identity",
            screenshot_dir / "smoke_fault_network_truncated_stream.png" if screenshot_dir else None,
        ),
        ("fault_wasm_socket_drop_brotli", "drop_brotli", None),
        ("fault_wasm_truncated_chunked", "truncated_chunked", None),
        ("fault_wasm_truncated_brotli_chunked", "truncated_brotli_chunked", None),
    ):
        run_with_crash_retry(
            webgl_pool,
            trunc_scenario,
            lambda b, sc=trunc_scenario, md=trunc_mode, sh=trunc_shot: run_truncated_stream_check(
                b, base_url, dist_dir, sc, md, sh
            ),
        )
    for enc_scenario, enc_mode, expected_wire in (
        ("compressed_brotli_wire_progress", "full_br", br_size),
        ("compressed_brotli_chunked_progress", "chunked_br", br_size),
        ("compressed_gzip_wire_progress", "full_gz", gz_size),
        ("compressed_gzip_chunked_progress", "chunked_gz", gz_size),
    ):
        run_with_crash_retry(
            webgl_pool,
            enc_scenario,
            lambda b, sc=enc_scenario, md=enc_mode, ew=expected_wire: run_compressed_progress_and_aria_check(
                b, base_url, dist_dir, sc, md, ew, wasm_size
            ),
        )
    run_with_crash_retry(
        webgl_pool,
        "internal_error_and_fallback_compile",
        lambda b: run_internal_error_and_fallback_compile_checks(
            b,
            base_url,
            screenshot_dir / "smoke_fault_compile_internal_error.png" if screenshot_dir else None,
        ),
    )
    run_with_crash_retry(
        webgl_pool,
        "fault_stall_timeout",
        lambda b: run_fault_scenario(
            b,
            base_url,
            "fault_stall_timeout",
            "timeout",
            "/?stall_timeout_ms=250",
            None,
            screenshot_dir / "smoke_fault_timeout_stall.png" if screenshot_dir else None,
        ),
    )
    if check_regressions:
        run_with_crash_retry(
            webgl_pool,
            "regression_network",
            lambda b: verify_network_regression_detection(b, base_url),
        )


def run_smoke_suite(
    dist_dir: Path,
    trunk_toml: Path,
    screenshot_dir: Path | None,
    check_regressions: bool,
) -> None:
    configure_mimetypes()
    csp = load_and_verify_production_csp(trunk_toml, dist_dir)
    wasm_size, br_size, gz_size = verify_stamped_dist_artifacts(dist_dir)
    if screenshot_dir is not None:
        screenshot_dir.mkdir(parents=True, exist_ok=True)

    raw_wasm_prefix = (dist_dir / "math_explorer_gui_bg.wasm").read_bytes()[:131072]
    truncated_br_prefix = subprocess.run(
        ["brotli", "-c", "-9"], input=raw_wasm_prefix, capture_output=True, check=True
    ).stdout

    class BoundHandler(CspDistRequestHandler):
        csp_header = csp
        truncated_br_chunk = truncated_br_prefix

    handler = functools.partial(BoundHandler, directory=str(dist_dir))
    server = ReusableThreadingTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        with sync_playwright() as playwright:
            webgl_pool = BrowserPool(playwright, WEBGL_SWIFTSHADER_ARGS)
            try:
                _run_webgl_pool_checks(
                    webgl_pool,
                    base_url,
                    dist_dir,
                    csp,
                    wasm_size,
                    br_size,
                    gz_size,
                    screenshot_dir,
                    check_regressions,
                )
            finally:
                webgl_pool.close()

            disabled_pool = BrowserPool(playwright, WEBGL_DISABLED_ARGS)
            try:
                if check_regressions:
                    run_with_crash_retry(
                        disabled_pool,
                        "regression_disabled_webgl",
                        lambda b: verify_disabled_webgl_regression_detection(b, base_url),
                    )
                run_with_crash_retry(
                    disabled_pool,
                    "fault_disabled_webgl",
                    lambda b: run_fault_scenario(
                        b,
                        base_url,
                        "fault_disabled_webgl",
                        "webgl",
                        "/",
                        None,
                        screenshot_dir / "smoke_fault_webgl_disabled.png" if screenshot_dir else None,
                    ),
                )
            finally:
                disabled_pool.close()
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    raise_nofile_limit()
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run Playwright Chromium smoke checks on web dist.")
    parser.add_argument(
        "--dist",
        type=Path,
        default=repo_root / "apps" / "math_explorer_gui" / "dist",
        help="Path to built Trunk web distribution directory",
    )
    parser.add_argument(
        "--trunk-toml",
        type=Path,
        default=repo_root / "apps" / "math_explorer_gui" / "Trunk.toml",
        help="Path to Trunk.toml defining production CSP headers",
    )
    parser.add_argument(
        "--screenshot-dir",
        type=Path,
        default=None,
        help="Optional directory to write verification PNG screenshots",
    )
    parser.add_argument(
        "--verify-regression-detection",
        action="store_true",
        help="Also verify that simulated broken recovery causes smoke assertions to fail",
    )
    args = parser.parse_args()
    run_smoke_suite(
        dist_dir=args.dist.resolve(),
        trunk_toml=args.trunk_toml.resolve(),
        screenshot_dir=args.screenshot_dir.resolve() if args.screenshot_dir else None,
        check_regressions=args.verify_regression_detection,
    )
    return 0
