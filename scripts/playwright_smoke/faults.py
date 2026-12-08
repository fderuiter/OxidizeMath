"""Fault-injection, regression-detection, InternalError, and HTML/octet-stream WASM checks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from playwright.sync_api import Browser, BrowserContext, Route, expect

from .browser import (
    EXPECTED_FAULTS,
    TransientBrowserCrashError,
    assert_zero_csp_violations,
    attach_csp_observer,
    attach_unrouted_script_abort_observer,
    verify_error_recovery,
)


def run_fault_scenario(
    browser: Browser,
    base_url: str,
    scenario: str,
    category: str,
    url_suffix: str,
    configure_routes: object,
    screenshot_path: Path | None = None,
) -> None:
    context: BrowserContext = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = context.new_page()
        csp_violations: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(page, csp_violations)
        page.on(
            "requestfailed",
            lambda req: aborted_unrouted.append(f"{req.url}: {req.failure}")
            if req.failure == "net::ERR_ABORTED"
            and any(
                req.url.split("?")[0].endswith(s)
                for s in ("/reload.js", "/initializer.js")
                + (("/bootstrap.js",) if scenario != "fault_broken_bootstrap_script" else ())
                + (("/math_explorer_gui.js",) if scenario != "fault_broken_loader_script" else ())
                + (
                    ("/math_explorer_gui_bg.wasm",)
                    if scenario
                    not in (
                        "fault_missing_wasm",
                        "fault_corrupt_wasm",
                        "fault_html_wasm_fallback",
                        "fault_octet_stream_html_wasm",
                        "fault_stall_timeout",
                    )
                    else ()
                )
            )
            else None,
        )
        if callable(configure_routes):
            configure_routes(page)

        page.goto(f"{base_url}{url_suffix}", wait_until="domcontentloaded")
        try:
            verify_error_recovery(page, scenario, EXPECTED_FAULTS[category])
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[{scenario}] Unrouted script aborted by Chromium NetworkService: {aborted_unrouted}"
                ) from exc
            raise
        assert_zero_csp_violations(scenario, csp_violations)

        if screenshot_path is not None:
            page.screenshot(path=str(screenshot_path))
        print(f"[PASS] {scenario}: category={category!r}, reload button focused, zero CSP violations")
    finally:
        context.close()


def _make_loader_fulfiller(payload: bytes) -> Callable[[Route], None]:
    def _fulfill(route: Route) -> None:
        route.fulfill(status=200, content_type="text/javascript", body=payload)

    return _fulfill


def _check_single_internal_error_trap(
    browser: Browser,
    base_url: str,
    trap_msg: str,
    mode_label: str,
    use_fallback: bool,
    fulfill_loader: Callable[[Route], None],
    screenshot_path: Path | None,
) -> bool:
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        pg = ctx.new_page()
        csp_violations: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(pg, csp_violations)
        attach_unrouted_script_abort_observer(pg, aborted_unrouted)
        if use_fallback:
            pg.route(
                "**/reload.js*",
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/javascript",
                    body=b"// fallback handler check without reload.js\n",
                ),
            )
        pg.route("**/math_explorer_gui.js*", fulfill_loader)
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        try:
            err_box = pg.locator("#error_container")
            expect(err_box).to_be_visible(timeout=12_000)
            expect(err_box).to_have_attribute("data-error-active", "true")
            expect(err_box).to_have_attribute("data-error-category", "compile")
            expect(pg.locator("#error_title")).to_have_text("WebAssembly Startup Error")
            expect(pg.locator("#webgl_reload_button")).to_be_focused()
            if not use_fallback:
                expect(pg.locator("#aria-live-assertive")).to_contain_text(
                    "WebAssembly startup error"
                )
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[internal_error_{mode_label}] Unrouted script aborted by Chromium NetworkService: {aborted_unrouted}"
                ) from exc
            raise
        assert_zero_csp_violations(f"internal_error_{mode_label}_{trap_msg}", csp_violations)
        if screenshot_path is not None:
            pg.screenshot(path=str(screenshot_path), full_page=True)
            return True
        return False
    finally:
        ctx.close()


def _check_fallback_corrupt_wasm(browser: Browser, base_url: str) -> None:
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        pg = ctx.new_page()
        csp_violations: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(pg, csp_violations)
        attach_unrouted_script_abort_observer(pg, aborted_unrouted)
        pg.route(
            "**/reload.js*",
            lambda route: route.fulfill(
                status=200,
                content_type="text/javascript",
                body=b"// fallback handler corrupt wasm check\n",
            ),
        )
        pg.route(
            "**/math_explorer_gui_bg.wasm*",
            lambda route: route.fulfill(
                status=200,
                content_type="application/wasm",
                body=b"corrupted-wasm-payload-bytes",
            ),
        )
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        try:
            err_box = pg.locator("#error_container")
            expect(err_box).to_be_visible(timeout=12_000)
            expect(err_box).to_have_attribute("data-error-category", "compile")
            expect(pg.locator("#error_title")).to_have_text("WebAssembly Startup Error")
            expect(pg.locator("#webgl_reload_button")).to_be_focused()
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[fallback_corrupt_wasm] Unrouted script aborted by Chromium NetworkService: {aborted_unrouted}"
                ) from exc
            raise
        assert_zero_csp_violations("fallback_corrupt_wasm", csp_violations)
    finally:
        ctx.close()


def run_internal_error_and_fallback_compile_checks(
    browser: Browser,
    base_url: str,
    screenshot_path: Path | None = None,
) -> None:
    internal_messages = (
        "out of memory",
        "too much recursion",
        "allocation size overflow",
    )
    captured_shot = False
    for trap_msg in internal_messages:
        loader_stub = (
            "export default async function init() {\n"
            f"    const err = new Error({trap_msg!r});\n"
            "    err.name = 'InternalError';\n"
            "    throw err;\n"
            "}\n"
        ).encode()
        fulfill_loader = _make_loader_fulfiller(loader_stub)
        for mode_label, use_fallback in (("reload", False), ("bootstrap_fallback", True)):
            shot = screenshot_path if (screenshot_path and not captured_shot and not use_fallback) else None
            if _check_single_internal_error_trap(
                browser, base_url, trap_msg, mode_label, use_fallback, fulfill_loader, shot
            ):
                captured_shot = True

    _check_fallback_corrupt_wasm(browser, base_url)
    print(
        "[PASS] internal_error_and_fallback_compile: Firefox InternalError traps and corrupt WASM route to 'compile' in reload.js and bootstrap.js"
    )


def _check_html_wasm_fallback_mode(
    browser: Browser,
    base_url: str,
    html_fallback_body: bytes,
    mode_label: str,
    use_fallback: bool,
    screenshot_path: Path | None,
) -> None:
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        pg = ctx.new_page()
        csp_violations: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(pg, csp_violations)
        attach_unrouted_script_abort_observer(pg, aborted_unrouted)
        if use_fallback:
            pg.route(
                "**/reload.js*",
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/javascript",
                    body=b"// fallback handler html wasm check\n",
                ),
            )
        pg.route(
            "**/math_explorer_gui_bg.wasm*",
            lambda route: route.fulfill(
                status=200,
                content_type="text/html; charset=utf-8",
                body=html_fallback_body,
            ),
        )
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        try:
            if not use_fallback:
                verify_error_recovery(pg, "fault_html_wasm_fallback", EXPECTED_FAULTS["network"])
            else:
                err_box = pg.locator("#error_container")
                expect(err_box).to_be_visible(timeout=12_000)
                expect(err_box).to_have_attribute("data-error-category", "network")
                expect(pg.locator("#error_title")).to_have_text("Network Error Loading Math Explorer")
                expect(pg.locator("#webgl_reload_button")).to_be_focused()
            expect(pg.locator("#error_details")).to_contain_text("text/html")
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[fault_html_wasm_{mode_label}] Unrouted script aborted by Chromium NetworkService: {aborted_unrouted}"
                ) from exc
            raise
        assert_zero_csp_violations(f"fault_html_wasm_{mode_label}", csp_violations)
        if screenshot_path is not None and not use_fallback:
            pg.screenshot(path=str(screenshot_path))
    finally:
        ctx.close()


def _check_octet_stream_valid_wasm_and_reduced_motion(
    browser: Browser,
    base_url: str,
    dist_dir: Path,
) -> None:
    valid_wasm_bytes = (dist_dir / "math_explorer_gui_bg.wasm").read_bytes()
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 800},
        reduced_motion="reduce",
    )
    try:
        pg = ctx.new_page()
        csp_violations: list[str] = []
        page_errors: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(pg, csp_violations)
        attach_unrouted_script_abort_observer(pg, aborted_unrouted)
        pg.on("pageerror", lambda exc: page_errors.append(str(exc)))
        pg.route(
            "**/math_explorer_gui_bg.wasm*",
            lambda route: route.fulfill(
                status=200,
                content_type="application/octet-stream",
                body=valid_wasm_bytes,
            ),
        )
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        try:
            expect(pg.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
            expect(pg.locator("#error_container")).to_be_hidden()
            expect(pg.locator("#the_canvas_id")).to_be_visible()
            expect(pg.locator("#the_canvas_id")).to_be_focused()
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[octet_stream_valid_wasm] Unrouted script aborted by Chromium NetworkService: {aborted_unrouted}"
                ) from exc
            raise
        reduced_info = pg.evaluate(
            """() => {
                const probe = document.createElement('progress');
                probe.className = 'loading-progress';
                document.body.appendChild(probe);
                const indBar = window.getComputedStyle(probe, '::-webkit-progress-bar');
                const indState = {
                    anim: indBar.animationName,
                    bgImg: indBar.backgroundImage,
                    bgPos: indBar.backgroundPosition,
                };
                probe.setAttribute('data-phase', 'compile');
                const compBar = window.getComputedStyle(probe, '::-webkit-progress-bar');
                const compState = {
                    anim: compBar.animationName,
                    bgImg: compBar.backgroundImage,
                    bgColor: compBar.backgroundColor,
                };
                probe.remove();
                return { indState, compState };
            }"""
        )
        if (
            reduced_info["indState"]["anim"] != "none"
            or "linear-gradient" not in reduced_info["indState"]["bgImg"]
            or not reduced_info["indState"]["bgPos"].startswith("50%")
        ):
            raise AssertionError(
                f"[reduced_motion_progress] Expected static centered :indeterminate band, got {reduced_info}"
            )
        if (
            reduced_info["compState"]["anim"] != "none"
            or reduced_info["compState"]["bgImg"] != "none"
            or reduced_info["compState"]["bgColor"] != "rgb(37, 99, 235)"
        ):
            raise AssertionError(
                f"[reduced_motion_progress] Expected solid [data-phase='compile'] fill without shimmer, got {reduced_info}"
            )
        assert_zero_csp_violations("octet_stream_valid_wasm", csp_violations)
        if page_errors:
            raise AssertionError(f"[octet_stream_valid_wasm] Uncaught page errors: {page_errors}")
    finally:
        ctx.close()


def run_html_wasm_and_reduced_motion_checks(
    browser: Browser,
    base_url: str,
    dist_dir: Path,
    screenshot_path: Path | None = None,
) -> None:
    html_fallback_body = b"<!DOCTYPE html><html><head><title>Portal</title></head><body>Sign in</body></html>"
    for mode_label, use_fallback in (("reload", False), ("bootstrap_fallback", True)):
        _check_html_wasm_fallback_mode(
            browser, base_url, html_fallback_body, mode_label, use_fallback, screenshot_path
        )

    run_fault_scenario(
        browser,
        base_url,
        "fault_octet_stream_html_wasm",
        "network",
        "/",
        lambda page: page.route(
            "**/math_explorer_gui_bg.wasm*",
            lambda route: route.fulfill(
                status=200,
                content_type="application/octet-stream",
                body=html_fallback_body,
            ),
        ),
    )

    _check_octet_stream_valid_wasm_and_reduced_motion(browser, base_url, dist_dir)
    print(
        "[PASS] fault_html_wasm_fallback: HTTP 200 text/html and non-WASM octet-stream route to 'network'; valid octet-stream WASM and reduced-motion styles verified"
    )
