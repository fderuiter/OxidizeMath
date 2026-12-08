"""Offline Service Worker shell recovery, captive-portal defense, and compact overlay reflow checks."""

from __future__ import annotations

import urllib.parse
from pathlib import Path

from playwright.sync_api import Browser, BrowserContext, Page, Route, expect

from .browser import assert_zero_csp_violations, attach_csp_observer


def _wait_for_full_shell_cache(page: Page) -> None:
    page.wait_for_function(
        """async () => {
            if (!navigator.serviceWorker) return false;
            await navigator.serviceWorker.ready;
            if (!navigator.serviceWorker.controller) return false;
            const names = await caches.keys();
            const shellCacheName = names.find((name) => name.startsWith('math-explorer-shell-'));
            if (!shellCacheName) return false;
            const cache = await caches.open(shellCacheName);
            const keys = (await cache.keys()).map((r) => new URL(r.url).pathname);
            const hasWasm = keys.some((p) => p.endsWith('.wasm'));
            return (
                hasWasm &&
                keys.includes('/index.html') &&
                keys.includes('/shell_themes.css') &&
                keys.includes('/shell_base.css') &&
                keys.includes('/shell_recovery.css') &&
                keys.includes('/shell_a11y.css') &&
                keys.includes('/shell_contract_data.js') &&
                keys.includes('/shell_storage.js') &&
                keys.includes('/error_catalog.js') &&
                keys.includes('/webgl_recovery_ui.js') &&
                keys.includes('/reload.js') &&
                keys.includes('/bootstrap_fallback.js') &&
                keys.includes('/bootstrap_stream.js') &&
                keys.includes('/bootstrap.js') &&
                keys.includes('/initializer.js') &&
                keys.includes('/math_explorer_gui.js') &&
                keys.includes('/traceability_manifest.json') &&
                keys.includes('/site.webmanifest') &&
                keys.includes('/favicon.svg') &&
                keys.includes('/32x32.png') &&
                keys.includes('/128x128.png') &&
                keys.includes('/192x192.png') &&
                keys.includes('/256x256.png') &&
                keys.includes('/512x512.png') &&
                keys.includes('/512x512-maskable.png')
            );
        }""",
        timeout=15_000,
    )


def _verify_captive_portal_does_not_poison_cache(context: BrowserContext, page: Page) -> None:
    def _poison_reload_js(route: Route) -> None:
        route.fulfill(
            status=200,
            content_type="text/html; charset=utf-8",
            body="<!doctype html><html><body>Captive Portal</body></html>",
        )

    context.route("**/reload.js", _poison_reload_js)
    try:
        cached_ct = page.evaluate(
            """async () => {
                await fetch('/reload.js', { cache: 'no-store' }).catch(() => {});
                const names = await caches.keys();
                const shellCacheName = names.find((n) => n.startsWith('math-explorer-shell-'));
                const cache = await caches.open(shellCacheName);
                const hit = await cache.match('/reload.js');
                return hit ? (hit.headers.get('content-type') || '') : '';
            }"""
        )
        if "text/html" in cached_ct.lower():
            raise AssertionError(
                f"[offline_sw_shell_recovery] Captive-portal text/html poisoned /reload.js in cache: {cached_ct!r}"
            )
    finally:
        context.unroute("**/reload.js", _poison_reload_js)


def _verify_compact_overlay_reflow(page: Page) -> None:
    for vp in [{"width": 640, "height": 512}, {"width": 320, "height": 256}]:
        page.set_viewport_size(vp)
        page.evaluate(
            """() => {
                const c = document.getElementById('the_canvas_id');
                c.dispatchEvent(new Event('webglcontextlost', { cancelable: true }));
            }"""
        )
        expect(page.locator("#webgl_recovery_overlay")).to_be_visible()
        geom = page.evaluate(
            """() => {
                const heading = document.getElementById('webgl_recovery_title');
                const dl = document.getElementById('webgl_recovery_download_button');
                const hRect = heading.getBoundingClientRect();
                dl.scrollIntoView({ block: 'nearest' });
                const dlRect = dl.getBoundingClientRect();
                return {
                    headingTop: hRect.top,
                    dlBottom: dlRect.bottom,
                    dlHeight: dlRect.height,
                    innerHeight: window.innerHeight,
                };
            }"""
        )
        if geom["headingTop"] < -1.0:
            raise AssertionError(
                f"[offline_sw_shell_recovery] #webgl_recovery_title clipped above viewport at {vp}: {geom}"
            )
        if geom["dlHeight"] <= 0 or geom["dlBottom"] > geom["innerHeight"] + 2.0:
            raise AssertionError(
                f"[offline_sw_shell_recovery] #webgl_recovery_download_button unreachable at {vp}: {geom}"
            )
        page.evaluate(
            """() => {
                const c = document.getElementById('the_canvas_id');
                c.dispatchEvent(new Event('webglcontextrestored'));
            }"""
        )


def run_offline_sw_shell_recovery_check(
    browser: Browser,
    base_url: str,
    screenshot_path: Path | None = None,
) -> None:
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = context.new_page()
        csp_violations: list[str] = []
        attach_csp_observer(page, csp_violations)

        page.goto(f"{base_url}/", wait_until="domcontentloaded")
        expect(page.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
        expect(page.locator("#the_canvas_id")).to_be_focused()

        _wait_for_full_shell_cache(page)
        _verify_captive_portal_does_not_poison_cache(context, page)

        offline_statuses: dict[str, list[int]] = {}
        page.on(
            "response",
            lambda resp: offline_statuses.setdefault(
                urllib.parse.urlsplit(resp.url).path, []
            ).append(resp.status),
        )

        context.set_offline(True)
        doc_resp = page.reload(wait_until="domcontentloaded")
        if doc_resp is None or doc_resp.status != 200:
            raise AssertionError(
                f"[offline_sw_shell_recovery] Expected HTTP 200 shell navigation from SHELL_CACHE_NAME, got {doc_resp.status if doc_resp else None}"
            )

        expect(page.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
        expect(page.locator("#error_container")).to_be_hidden()

        wasm_hits = [
            codes for path, codes in offline_statuses.items() if path.endswith(".wasm") and 200 in codes
        ]
        if not wasm_hits:
            raise AssertionError(
                f"[offline_sw_shell_recovery] Expected HTTP 200 for stamped .wasm offline, observed: {offline_statuses}"
            )
        if 200 not in offline_statuses.get("/math_explorer_gui.js", []):
            raise AssertionError(
                f"[offline_sw_shell_recovery] Expected HTTP 200 for /math_explorer_gui.js offline, observed: {offline_statuses}"
            )

        offline_asset_results = page.evaluate(
            """async () => {
                const paths = [
                    '/traceability_manifest.json',
                    '/site.webmanifest',
                    '/favicon.svg',
                    '/32x32.png',
                    '/128x128.png',
                    '/192x192.png',
                    '/256x256.png',
                    '/512x512.png',
                    '/512x512-maskable.png',
                ];
                const out = {};
                for (const p of paths) {
                    const r = await fetch(p);
                    out[p] = r.status;
                }
                return out;
            }"""
        )
        bad_assets = {k: v for k, v in offline_asset_results.items() if v != 200}
        if bad_assets:
            raise AssertionError(
                f"[offline_sw_shell_recovery] Expected HTTP 200 for all offline manifest/icon assets, failed: {bad_assets}"
            )

        _verify_compact_overlay_reflow(page)
        assert_zero_csp_violations("offline_sw_shell_recovery", csp_violations)

        if screenshot_path is not None:
            page.set_viewport_size({"width": 1280, "height": 800})
            page.screenshot(path=str(screenshot_path))
        print(
            "[PASS] offline_sw_shell_recovery: stamped offline boot 200, captive-portal rejected, compact overlay reflow verified"
        )
    finally:
        context.close()
