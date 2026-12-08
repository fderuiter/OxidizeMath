"""Runtime panic diagnostics, workspace quarantine, Safe Mode banner, and reset checks."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from .browser import (
    EXPECTED_FAULTS,
    TransientBrowserCrashError,
    assert_zero_csp_violations,
    attach_csp_observer,
    attach_unrouted_script_abort_observer,
    verify_error_recovery,
)

LIGHT_ENVELOPE = (
    '{"schema_version":"1.0.0","app_version":"0.4.0",'
    '"timestamp":"2026-12-02T00:00:00Z",'
    '"app_state":{"theme":"Light","selected_tab":0,"tab_states":{}}}'
)

POISONED_APP_JSON = (
    '{"schema_version":"1.0.0","app_version":"0.4.0",'
    '"timestamp":"2026-12-02T00:00:00Z",'
    '"app_state":{"theme":"Light","selected_tab":0,"tab_states":{"poisoned":true}}}'
)


def _check_postboot_panic_and_manual_reset(
    browser: Browser,
    base_url: str,
    screenshot_dir: Path | None,
) -> None:
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, accept_downloads=True)
    try:
        pg = ctx.new_page()
        csp_violations: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(pg, csp_violations)
        attach_unrouted_script_abort_observer(pg, aborted_unrouted)

        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        try:
            expect(pg.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
            expect(pg.locator("#the_canvas_id")).to_be_focused()
            expect(pg.locator("html")).to_have_attribute("data-first-frame-rendered", "true", timeout=5_000)
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[postboot_runtime_panic] Unrouted script aborted: {aborted_unrouted}"
                ) from exc
            raise

        pg.evaluate(
            """(envelope) => {
                window.localStorage.setItem('app', envelope);
                window.__mathExplorerBoot.recordFatalPanic(
                    'simulation step overflow',
                    'crates/solver.rs:77',
                    'Thread panicked at crates/solver.rs:77: simulation step overflow'
                );
                window.setTimeout(() => {
                    throw new WebAssembly.RuntimeError('unreachable');
                }, 0);
            }""",
            LIGHT_ENVELOPE,
        )
        verify_error_recovery(pg, "postboot_runtime_panic", EXPECTED_FAULTS["runtime"])
        expect(pg.locator("#error_recovery_steps")).to_be_visible()
        expect(pg.locator("#reset_workspace_button")).to_be_visible()
        expect(pg.locator("#download_workspace_button")).to_be_visible()
        expect(pg.locator("#error_details")).to_be_visible()
        expect(pg.locator("#error_details")).to_contain_text(
            "Thread panicked at crates/solver.rs:77: simulation step overflow"
        )
        expect(pg.locator("#error_details")).to_contain_text("unreachable")

        if screenshot_dir is not None:
            pg.screenshot(path=str(screenshot_dir / "smoke_postboot_runtime_panic_recovery.png"))

        pg.locator("#reset_workspace_button").click()
        expect(pg.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
        expect(pg.locator("#error_container")).to_be_hidden()
        expect(pg.locator("#the_canvas_id")).to_be_visible()
        expect(pg.locator("html")).to_have_attribute("data-theme", "light")
        expect(pg.locator("#safe_mode_banner")).to_be_visible()
        expect(pg.locator("#safe_mode_download_button")).to_be_visible()

        storage_after_reset = pg.evaluate(
            """() => ({
                quarantined: window.localStorage.getItem('math_explorer_quarantined_app'),
                sentinel: window.localStorage.getItem('math_explorer_boot_sentinel'),
            })"""
        )
        if storage_after_reset["quarantined"] != LIGHT_ENVELOPE:
            raise AssertionError(
                f"[manual_workspace_reset] Expected quarantined workspace to match saved state, got {storage_after_reset}"
            )
        if storage_after_reset["sentinel"] is not None:
            raise AssertionError(
                f"[manual_workspace_reset] Expected boot sentinel cleared after recovered frame, got {storage_after_reset}"
            )
        assert_zero_csp_violations("postboot_runtime_panic_and_reset", csp_violations)
    finally:
        ctx.close()


def _check_postboot_unhandled_rejection(browser: Browser, base_url: str) -> None:
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        pg = ctx.new_page()
        csp_violations: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(pg, csp_violations)
        attach_unrouted_script_abort_observer(pg, aborted_unrouted)

        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        try:
            expect(pg.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
            expect(pg.locator("#the_canvas_id")).to_be_focused()
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[postboot_unhandled_rejection] Unrouted script aborted: {aborted_unrouted}"
                ) from exc
            raise

        pg.evaluate(
            """() => {
                window.setTimeout(() => {
                    Promise.reject(new WebAssembly.RuntimeError('unreachable in async future'));
                }, 0);
            }"""
        )
        verify_error_recovery(pg, "postboot_unhandled_rejection", EXPECTED_FAULTS["runtime"])
        expect(pg.locator("#error_details")).to_contain_text("unreachable in async future")
        assert_zero_csp_violations("postboot_unhandled_rejection", csp_violations)
    finally:
        ctx.close()


def _check_poisoned_startup_quarantine(
    browser: Browser,
    base_url: str,
    screenshot_dir: Path | None,
) -> None:
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, accept_downloads=True)
    try:
        pg = ctx.new_page()
        csp_violations: list[str] = []
        status_codes: list[int] = []
        attach_csp_observer(pg, csp_violations)
        pg.on("response", lambda resp: status_codes.append(resp.status))

        loader_calls = {"count": 0}

        def maybe_trap_first_boot(route: Route) -> None:
            loader_calls["count"] += 1
            if loader_calls["count"] == 1:
                trap_js = (
                    b"export default async function init() {\n"
                    b"  if (window.__mathExplorerBoot && window.__mathExplorerBoot.recordFatalPanic) {\n"
                    b"    window.__mathExplorerBoot.recordFatalPanic(\n"
                    b"      'poisoned workspace parameter',\n"
                    b"      'apps/math_explorer_gui/src/app/theme.rs:323',\n"
                    b"      'Thread panicked at apps/math_explorer_gui/src/app/theme.rs:323: poisoned workspace parameter'\n"
                    b"    );\n"
                    b"  }\n"
                    b"  throw new WebAssembly.RuntimeError('unreachable');\n"
                    b"}\n"
                )
                route.fulfill(status=200, content_type="text/javascript", body=trap_js)
            else:
                route.continue_()

        pg.route("**/math_explorer_gui.js*", maybe_trap_first_boot)
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        verify_error_recovery(pg, "startup_poisoned_trap_probe", EXPECTED_FAULTS["runtime"])

        loader_calls["count"] = 0
        status_codes.clear()
        pg.evaluate(
            "(raw) => { window.localStorage.clear(); window.localStorage.setItem('app', raw); }",
            POISONED_APP_JSON,
        )
        pg.reload(wait_until="domcontentloaded")
        verify_error_recovery(pg, "startup_poisoned_app_runtime_not_network", EXPECTED_FAULTS["runtime"])
        if any(code >= 400 for code in status_codes):
            raise AssertionError(
                f"[startup_poisoned_app] Expected HTTP 200 bundle responses, got {status_codes}"
            )
        expect(pg.locator("#error_details")).to_contain_text("poisoned workspace parameter")
        sentinel_during_crash = pg.evaluate(
            "() => window.localStorage.getItem('math_explorer_boot_sentinel')"
        )
        if not sentinel_during_crash:
            raise AssertionError(
                "[startup_poisoned_app] Expected math_explorer_boot_sentinel to stay armed on startup runtime trap"
            )

        pg.reload(wait_until="domcontentloaded")
        expect(pg.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
        expect(pg.locator("#error_container")).to_be_hidden()
        expect(pg.locator("#the_canvas_id")).to_be_visible()
        expect(pg.locator("html")).to_have_attribute("data-first-frame-rendered", "true", timeout=5_000)
        expect(pg.locator("html")).to_have_attribute("data-theme", "light")
        expect(pg.locator("#safe_mode_banner")).to_be_visible()
        expect(pg.locator("#safe_mode_download_button")).to_be_visible()

        post_quarantine = pg.evaluate(
            """() => ({
                activeApp: window.localStorage.getItem('app'),
                quarantinedApp: window.localStorage.getItem('math_explorer_quarantined_app'),
                sentinel: window.localStorage.getItem('math_explorer_boot_sentinel'),
            })"""
        )
        if post_quarantine["quarantinedApp"] != POISONED_APP_JSON:
            raise AssertionError(
                f"[startup_quarantine_reload] Expected quarantined payload preserved, got {post_quarantine}"
            )
        if post_quarantine["activeApp"] == POISONED_APP_JSON:
            raise AssertionError(
                "[startup_quarantine_reload] Poisoned localStorage['app'] was not quarantined"
            )
        if post_quarantine["sentinel"] is not None:
            raise AssertionError(
                f"[startup_quarantine_reload] Expected sentinel cleared after first frame, got {post_quarantine}"
            )

        with pg.expect_download() as dl_info:
            pg.locator("#safe_mode_download_button").click()
        dl = dl_info.value
        if not dl.suggested_filename.endswith(".mws"):
            raise AssertionError(
                f"[startup_quarantine_download] Expected .mws download, got {dl.suggested_filename}"
            )

        if screenshot_dir is not None:
            pg.screenshot(path=str(screenshot_dir / "smoke_safe_mode_quarantine_recovered.png"))
        assert_zero_csp_violations("startup_quarantine_reload", csp_violations)
    finally:
        ctx.close()


def run_runtime_panic_quarantine_and_reset_checks(
    browser: Browser,
    base_url: str,
    dist_dir: Path,
    screenshot_dir: Path | None = None,
) -> None:
    _ = dist_dir
    _check_postboot_panic_and_manual_reset(browser, base_url, screenshot_dir)
    _check_postboot_unhandled_rejection(browser, base_url)
    _check_poisoned_startup_quarantine(browser, base_url, screenshot_dir)
    print(
        "[PASS] runtime_panic_quarantine_and_reset: post-boot traps/rejections, HTTP-200 startup runtime classification, auto-quarantine, preserved theme, .mws export, and workspace reset verified"
    )
