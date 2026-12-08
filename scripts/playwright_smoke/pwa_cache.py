"""Parallel preload wave, service worker HTTP cache reuse, and hard-refresh passthrough checks."""

from __future__ import annotations

import http.server
import mimetypes
import threading
import urllib.parse
from pathlib import Path

from playwright.sync_api import Browser, BrowserContext, Page, expect
from web_test_common import ReusableThreadingTCPServer

from .browser import assert_zero_csp_violations, attach_csp_observer

EXPECTED_PREBOOT_ASSETS = frozenset(
    {
        "/",
        "/shell_themes.css",
        "/shell_base.css",
        "/shell_recovery.css",
        "/shell_a11y.css",
        "/shell_contract_data.js",
        "/shell_storage.js",
        "/error_catalog.js",
        "/webgl_recovery_ui.js",
        "/reload.js",
        "/bootstrap_fallback.js",
        "/bootstrap_stream.js",
        "/bootstrap.js",
        "/initializer.js",
        "/math_explorer_gui.js",
        "/math_explorer_gui_bg.wasm",
    }
)


def _select_encoded_payload(
    clean_path: str,
    target: Path,
    rev: int,
    accept_header: str,
) -> tuple[bytes, str | None]:
    accept_tokens = {
        tok.split(";")[0].strip().lower()
        for tok in accept_header.split(",")
        if tok.strip()
    }
    br_target = Path(f"{target}.br")
    gz_target = Path(f"{target}.gz")
    if clean_path == "/bootstrap.js" and rev > 1:
        return target.read_bytes() + f"\n// origin-rev-{rev}\n".encode(), None
    if (
        clean_path.endswith(".wasm")
        and "br" in accept_tokens
        and br_target.is_file()
        and br_target.stat().st_size > 0
    ):
        return br_target.read_bytes(), "br"
    if (
        clean_path.endswith(".wasm")
        and "gzip" in accept_tokens
        and gz_target.is_file()
        and gz_target.stat().st_size > 0
    ):
        return gz_target.read_bytes(), "gzip"
    return target.read_bytes(), None


class _CacheableOriginHandler(http.server.SimpleHTTPRequestHandler):
    dist_dir: Path
    resolved_dist: str
    csp: str
    origin_hits: list[tuple[str, int]]
    origin_lock: threading.Lock
    revision_state: dict[str, int]

    def _send_404(self, clean_path: str) -> None:
        with self.origin_lock:
            self.origin_hits.append((clean_path, 404))
        self.send_response(404)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Security-Policy", self.csp)
        self.end_headers()
        self.wfile.write(b"Not Found")

    def _send_304(self, clean_path: str, etag: str) -> None:
        with self.origin_lock:
            self.origin_hits.append((clean_path, 304))
        self.send_response(304)
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", "public, max-age=600")
        if clean_path.endswith(".wasm"):
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Security-Policy", self.csp)
        self.end_headers()

    def do_GET(self) -> None:
        clean_path = self.path.split("?")[0]
        rel_name = "index.html" if clean_path in ("", "/") else clean_path.lstrip("/")
        target = (self.dist_dir / rel_name).resolve()
        if not str(target).startswith(self.resolved_dist) or not target.is_file():
            self._send_404(clean_path)
            return

        rev = self.revision_state["rev"]
        payload, content_encoding = _select_encoded_payload(
            clean_path, target, rev, self.headers.get("Accept-Encoding", "")
        )
        enc_tag = content_encoding or "identity"
        etag = f'"{rel_name}-{enc_tag}-v{rev}-{len(payload)}"'
        if self.headers.get("If-None-Match") == etag:
            self._send_304(clean_path, etag)
            return

        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        with self.origin_lock:
            self.origin_hits.append((clean_path, 200))
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if content_encoding:
            self.send_header("Content-Encoding", content_encoding)
        if clean_path.endswith(".wasm"):
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", "public, max-age=600")
        self.send_header("Content-Security-Policy", self.csp)
        self.end_headers()
        try:
            self.wfile.write(payload)
        except OSError:
            pass

    def log_message(self, fmt: str, *args: object) -> None:
        return


def _make_cacheable_origin_handler(
    dist_dir: Path,
    csp: str,
    origin_hits: list[tuple[str, int]],
    origin_lock: threading.Lock,
    revision_state: dict[str, int],
) -> type[http.server.SimpleHTTPRequestHandler]:
    return type(
        "BoundCacheableOriginHandler",
        (_CacheableOriginHandler,),
        {
            "dist_dir": dist_dir,
            "resolved_dist": str(dist_dir.resolve()),
            "csp": csp,
            "origin_hits": origin_hits,
            "origin_lock": origin_lock,
            "revision_state": revision_state,
        },
    )


def _verify_cold_boot_and_sw_install(
    context: BrowserContext,
    cache_url: str,
    origin_hits: list[tuple[str, int]],
    origin_lock: threading.Lock,
    csp_violations: list[str],
) -> None:
    page1 = context.new_page()
    preload_warnings: list[str] = []
    pre_sw_requests: list[str] = []
    saw_sw_request = False
    attach_csp_observer(page1, csp_violations)

    def on_console(msg: object) -> None:
        text = getattr(msg, "text", "")
        if "preload" in text.lower() and (
            "not used" in text.lower() or "credentials mode" in text.lower()
        ):
            preload_warnings.append(text)

    def on_request(req: object) -> None:
        nonlocal saw_sw_request
        url_path = urllib.parse.urlsplit(getattr(req, "url", "")).path
        if url_path.endswith("/sw.js"):
            saw_sw_request = True
            return
        if not saw_sw_request:
            pre_sw_requests.append(url_path)

    page1.on("console", on_console)
    page1.on("request", on_request)

    page1.goto(f"{cache_url}/", wait_until="domcontentloaded")
    expect(page1.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
    expect(page1.locator("#the_canvas_id")).to_be_focused()
    assert_zero_csp_violations("cold_parallel_wave", csp_violations)
    if preload_warnings:
        raise AssertionError(
            f"[cold_parallel_wave] Preload credential/reuse warnings detected: {preload_warnings}"
        )
    if len(pre_sw_requests) != len(EXPECTED_PREBOOT_ASSETS) or set(pre_sw_requests) != EXPECTED_PREBOOT_ASSETS:
        raise AssertionError(
            f"[cold_parallel_wave] Expected {len(EXPECTED_PREBOOT_ASSETS)} pre-boot requests {sorted(EXPECTED_PREBOOT_ASSETS)}, got {pre_sw_requests}"
        )

    page1.wait_for_function(
        """async () => {
            if (!navigator.serviceWorker) return false;
            await navigator.serviceWorker.ready;
            if (!navigator.serviceWorker.controller) return false;
            const names = await caches.keys();
            const shellCacheName = names.find((name) => name.startsWith('math-explorer-shell-'));
            if (!shellCacheName) return false;
            const cache = await caches.open(shellCacheName);
            const keys = (await cache.keys()).map((r) => new URL(r.url).pathname);
            return (
                keys.includes('/index.html') &&
                keys.includes('/shell_themes.css') &&
                keys.includes('/shell_base.css') &&
                keys.includes('/shell_recovery.css') &&
                keys.includes('/shell_a11y.css') &&
                keys.includes('/shell_contract_data.js') &&
                keys.includes('/shell_storage.js') &&
                keys.includes('/bootstrap.js')
            );
        }""",
        timeout=10_000,
    )

    with origin_lock:
        post_install_hits = list(origin_hits)
    for boot_asset in sorted(EXPECTED_PREBOOT_ASSETS):
        asset_hits = [code for path, code in post_install_hits if path == boot_asset]
        if asset_hits != [200]:
            raise AssertionError(
                f"[sw_precache_http_reuse] Expected single origin 200 for {boot_asset} across boot+precacheShell, got {asset_hits}"
            )


def _verify_warm_navigation_and_hard_refresh(
    context: BrowserContext,
    cache_url: str,
    origin_hits: list[tuple[str, int]],
    origin_lock: threading.Lock,
    revision_state: dict[str, int],
    csp_violations: list[str],
) -> None:
    with origin_lock:
        origin_hits.clear()

    page2: Page = context.new_page()
    repeat_statuses: list[tuple[str, int]] = []
    attach_csp_observer(page2, csp_violations)
    page2.on(
        "response",
        lambda resp: repeat_statuses.append((urllib.parse.urlsplit(resp.url).path, resp.status)),
    )
    page2.goto(f"{cache_url}/", wait_until="domcontentloaded")
    expect(page2.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
    expect(page2.locator("#the_canvas_id")).to_be_focused()
    assert_zero_csp_violations("warm_repeat_navigation", csp_violations)

    revalidations_304 = [(p, c) for p, c in repeat_statuses if c == 304]
    if revalidations_304:
        raise AssertionError(
            f"[warm_repeat_navigation] Unexpected 304 responses on warm navigation: {revalidations_304}"
        )
    with origin_lock:
        warm_origin_hits = list(origin_hits)
    cached_boot_hits = [(p, c) for p, c in warm_origin_hits if p in EXPECTED_PREBOOT_ASSETS]
    if cached_boot_hits:
        raise AssertionError(
            f"[warm_repeat_navigation] Expected zero origin requests within max-age, got {cached_boot_hits}"
        )

    revision_state["rev"] = 2
    with origin_lock:
        origin_hits.clear()

    reload_probe = page2.evaluate(
        """async () => {
            const reloadResp = await fetch('./bootstrap.js', { cache: 'reload' });
            const reloadText = await reloadResp.text();
            const revalidateResp = await fetch('./math_explorer_gui_bg.wasm', { cache: 'no-cache' });
            return {
                reloadStatus: reloadResp.status,
                hasUpdatedMarker: reloadText.includes('// origin-rev-2'),
                revalidateStatus: revalidateResp.status,
            };
        }"""
    )
    with origin_lock:
        bypass_hits = list(origin_hits)
    if not reload_probe["hasUpdatedMarker"] or reload_probe["reloadStatus"] != 200:
        raise AssertionError(
            f"[sw_hard_refresh_passthrough] cache:'reload' did not fetch updated origin asset: {reload_probe}"
        )
    if not any(p == "/bootstrap.js" and c == 200 for p, c in bypass_hits) or not any(
        p == "/math_explorer_gui_bg.wasm" for p, _ in bypass_hits
    ):
        raise AssertionError(
            f"[sw_hard_refresh_passthrough] Expected origin hits for reload/no-cache modes, got {bypass_hits}"
        )


def run_parallel_preload_and_sw_http_cache_check(
    browser: Browser,
    dist_dir: Path,
    csp: str,
) -> None:
    origin_hits: list[tuple[str, int]] = []
    origin_lock = threading.Lock()
    revision_state = {"rev": 1}

    handler_cls = _make_cacheable_origin_handler(
        dist_dir, csp, origin_hits, origin_lock, revision_state
    )
    cache_server = ReusableThreadingTCPServer(("127.0.0.1", 0), handler_cls)
    cache_url = f"http://127.0.0.1:{cache_server.server_address[1]}"
    threading.Thread(target=cache_server.serve_forever, daemon=True).start()

    context = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        csp_violations: list[str] = []
        _verify_cold_boot_and_sw_install(
            context, cache_url, origin_hits, origin_lock, csp_violations
        )
        _verify_warm_navigation_and_hard_refresh(
            context, cache_url, origin_hits, origin_lock, revision_state, csp_violations
        )
        print(
            "[PASS] parallel_preload_and_sw_http_cache: 6 pre-boot requests in 1 wave, HTTP-cached precacheShell, 0 warm 304s, reload/no-cache forwarded"
        )
    finally:
        context.close()
        cache_server.shutdown()
        cache_server.server_close()
