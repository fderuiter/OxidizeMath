"""Browser pool, crash-retry wrapper, CSP/abort observers, and error recovery assertions."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

from playwright.sync_api import (
    Browser,
    Page,
    Playwright,
    expect,
)
from playwright.sync_api import (
    Error as PlaywrightError,
)


@dataclass(frozen=True)
class FaultExpectation:
    category: str
    title: str
    message_substr: str
    alert_substr: str


EXPECTED_FAULTS: dict[str, FaultExpectation] = {
    "network": FaultExpectation(
        category="network",
        title="Network Error Loading Math Explorer",
        message_substr="could not finish downloading",
        alert_substr="Network error loading Math Explorer",
    ),
    "compile": FaultExpectation(
        category="compile",
        title="WebAssembly Startup Error",
        message_substr="failed to compile, instantiate, or start",
        alert_substr="WebAssembly startup error",
    ),
    "timeout": FaultExpectation(
        category="timeout",
        title="Startup Timed Out",
        message_substr="before startup could complete",
        alert_substr="timed out",
    ),
    "runtime": FaultExpectation(
        category="runtime",
        title="Application Runtime Error",
        message_substr="unexpected runtime error or WebAssembly panic",
        alert_substr="Application runtime error",
    ),
    "webgl": FaultExpectation(
        category="webgl",
        title="WebGL Initialization Failed",
        message_substr="unable to initialize a WebGL rendering context",
        alert_substr="WebGL initialization failed",
    ),
}

UNROUTED_SHELL_SUFFIXES = (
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
    "/initializer.js",
    "/bootstrap.js",
    "/math_explorer_gui.js",
)


class TransientBrowserCrashError(RuntimeError):
    """Raised when headless Chromium's Renderer or NetworkService crashes in a container."""


def is_playwright_crash(exc: BaseException) -> bool:
    msg = str(exc)
    return any(
        token in msg
        for token in (
            "Page crashed",
            "Target crashed",
            "Target page, context or browser has been closed",
        )
    ) or (isinstance(exc, PlaywrightError) and "net::ERR_ABORTED" in msg)


class BrowserPool:
    def __init__(self, playwright: Playwright, args: list[str]) -> None:
        self._playwright = playwright
        self._args = args
        self.browser: Browser = playwright.chromium.launch(headless=True, args=args)

    def reset(self) -> None:
        try:
            self.browser.close()
        except PlaywrightError:
            pass
        time.sleep(0.2)
        self.browser = self._playwright.chromium.launch(headless=True, args=self._args)

    def close(self) -> None:
        try:
            self.browser.close()
        except PlaywrightError:
            pass


def run_with_crash_retry(pool: BrowserPool, label: str, fn: object) -> None:
    if not callable(fn):
        return
    for attempt in range(4):
        try:
            fn(pool.browser)
            return
        except (TransientBrowserCrashError, PlaywrightError, AssertionError) as exc:
            if attempt < 3 and (
                isinstance(exc, TransientBrowserCrashError) or is_playwright_crash(exc)
            ):
                print(
                    f"[RETRY {attempt + 1}/3] {label}: recovering from headless Chromium crash ({exc})",
                    file=sys.stderr,
                )
                pool.reset()
                continue
            raise


def attach_csp_observer(page: Page, csp_violations: list[str]) -> None:
    def on_console(msg: object) -> None:
        msg_type = getattr(msg, "type", "")
        msg_text = getattr(msg, "text", "")
        if msg_type == "error" and "Content Security Policy" in msg_text:
            csp_violations.append(msg_text)

    page.on("console", on_console)


def assert_zero_csp_violations(scenario: str, csp_violations: list[str]) -> None:
    if csp_violations:
        raise AssertionError(f"[{scenario}] CSP violations detected: {csp_violations}")


def attach_unrouted_script_abort_observer(page: Page, aborted_unrouted: list[str]) -> None:
    page.on(
        "requestfailed",
        lambda req: aborted_unrouted.append(f"{req.url}: {req.failure}")
        if req.failure == "net::ERR_ABORTED"
        and any(req.url.split("?")[0].endswith(s) for s in UNROUTED_SHELL_SUFFIXES)
        else None,
    )


def verify_error_recovery(
    page: Page,
    scenario: str,
    expectation: FaultExpectation,
    timeout_ms: int = 12_000,
) -> None:
    error_container = page.locator("#error_container")
    expect(error_container).to_be_visible(timeout=timeout_ms)
    expect(error_container).to_have_attribute("data-error-active", "true")
    expect(error_container).to_have_attribute("data-error-category", expectation.category)
    expect(error_container).to_have_attribute("role", "region")
    expect(error_container).to_have_attribute("aria-labelledby", "error_title")
    expect(error_container).to_have_attribute("aria-describedby", "error_message")
    if error_container.get_attribute("aria-live") is not None:
        raise AssertionError(
            f"[{scenario}] #error_container must not set aria-live alongside #aria-live-assertive"
        )
    expect(page.locator('[role="alert"]')).to_have_count(1)
    expect(page.locator("html")).to_have_attribute("data-boot-initialized", "true")
    expect(page.locator("html")).to_have_attribute("data-boot-failed", "true")
    expect(page.locator("#loading_indicator")).to_be_hidden()
    expect(page.locator("#the_canvas_id")).to_be_hidden()

    expect(page.locator("#error_title")).to_have_text(expectation.title)
    expect(page.locator("#error_message")).to_contain_text(expectation.message_substr)
    expect(page.locator("#aria-live-assertive")).to_contain_text(expectation.alert_substr)

    if expectation.category == "webgl":
        expect(page.locator("#webgl_instructions")).to_be_visible()
        expect(page.locator("#error_details")).to_be_visible()

    reload_btn = page.locator("#webgl_reload_button")
    expect(reload_btn).to_be_visible()
    expect(reload_btn).to_be_focused()


def break_recovery_scripts(page: Page) -> None:
    page.route(
        "**/reload.js*",
        lambda route: route.fulfill(
            status=200,
            content_type="text/javascript",
            body=b"// simulated broken recovery handler\n",
        ),
    )
    page.route(
        "**/bootstrap.js*",
        lambda route: route.fulfill(
            status=200,
            content_type="text/javascript",
            body=b"// simulated broken bootstrap without error boundary\n",
        ),
    )


def verify_network_regression_detection(
    swiftshader_browser: Browser,
    base_url: str,
) -> None:
    """Confirms that broken recovery logic causes network smoke assertions to fail."""

    def missing_wasm_broken(page: Page) -> None:
        break_recovery_scripts(page)
        page.route("**/math_explorer_gui_bg.wasm*", lambda route: route.fulfill(status=404, body=b"missing"))

    def broken_loader_broken(page: Page) -> None:
        break_recovery_scripts(page)
        page.route("**/math_explorer_gui.js*", lambda route: route.fulfill(status=500, body=b"broken"))

    for label, route_fn, cat in [
        ("regression_missing_wasm", missing_wasm_broken, "network"),
        ("regression_broken_loader", broken_loader_broken, "network"),
    ]:
        ctx = swiftshader_browser.new_context(viewport={"width": 1280, "height": 800})
        try:
            pg = ctx.new_page()
            route_fn(pg)
            pg.goto(f"{base_url}/", wait_until="domcontentloaded")
            failed_as_expected = False
            try:
                verify_error_recovery(pg, label, EXPECTED_FAULTS[cat], timeout_ms=800)
            except AssertionError:
                failed_as_expected = True
            if not failed_as_expected:
                raise RuntimeError(f"Smoke suite failed to catch broken recovery in {label}")
        finally:
            ctx.close()


def verify_disabled_webgl_regression_detection(
    disabled_webgl_browser: Browser,
    base_url: str,
) -> None:
    """Confirms that broken WebGL recovery causes disabled-WebGL smoke assertions to fail."""
    ctx = disabled_webgl_browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        pg = ctx.new_page()
        break_recovery_scripts(pg)
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        failed_as_expected = False
        try:
            verify_error_recovery(
                pg, "regression_disabled_webgl", EXPECTED_FAULTS["webgl"], timeout_ms=800
            )
        except AssertionError:
            failed_as_expected = True
        if not failed_as_expected:
            raise RuntimeError("Smoke suite failed to catch broken WebGL recovery")
    finally:
        ctx.close()

    print("[PASS] regression_detection: missing .wasm, broken loader, and disabled WebGL fail when recovery breaks")
