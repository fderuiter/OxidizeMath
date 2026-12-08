"""Happy-path WebGL boot, CSP header, progress bar theme, and asset status checks."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from .browser import (
    TransientBrowserCrashError,
    assert_zero_csp_violations,
    attach_csp_observer,
)

REQUIRED_HAPPY_PATH_ASSETS = (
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
)


def _check_live_progress_bar(page: Page) -> None:
    live_progress = page.evaluate(
        """() => {
            const el = document.getElementById('loading_progress');
            if (!el) return null;
            const rect = el.getBoundingClientRect();
            const bar = window.getComputedStyle(el, '::-webkit-progress-bar');
            return {
                width: rect.width,
                height: rect.height,
                indeterminate: el.matches(':indeterminate'),
                phase: el.getAttribute('data-phase'),
                bgImage: bar.backgroundImage,
                bgColor: bar.backgroundColor,
            };
        }"""
    )
    if live_progress is None:
        return
    if live_progress["width"] < 100 or live_progress["height"] < 8:
        raise AssertionError(f"[happy_path] Collapsed #loading_progress rect: {live_progress}")
    if live_progress["indeterminate"] and "linear-gradient" not in live_progress["bgImage"]:
        raise AssertionError(
            f"[happy_path] Expected gradient fill on live indeterminate #loading_progress: {live_progress}"
        )


def _check_themed_progress_styles(page: Page) -> None:
    progress_styles = page.evaluate(
        """() => {
            const root = document.documentElement;
            const prevTheme = root.getAttribute('data-theme');
            const probe = document.createElement('progress');
            probe.className = 'loading-progress';
            document.body.appendChild(probe);
            const readTheme = (theme) => {
                if (theme) root.setAttribute('data-theme', theme);
                else root.removeAttribute('data-theme');
                probe.removeAttribute('value');
                probe.removeAttribute('data-phase');
                const rect = probe.getBoundingClientRect();
                const indBar = window.getComputedStyle(probe, '::-webkit-progress-bar');
                const indBg = indBar.backgroundImage;
                const indAnim = indBar.animationName;
                probe.setAttribute('data-phase', 'compile');
                const compBar = window.getComputedStyle(probe, '::-webkit-progress-bar');
                return {
                    width: rect.width,
                    height: rect.height,
                    indBg,
                    indAnim,
                    compBg: compBar.backgroundImage,
                    compColor: compBar.backgroundColor,
                };
            };
            const result = {
                dark: readTheme('dark'),
                light: readTheme('light'),
                highContrast: readTheme('high-contrast'),
            };
            probe.remove();
            if (prevTheme !== null) root.setAttribute('data-theme', prevTheme);
            else root.removeAttribute('data-theme');
            return result;
        }"""
    )
    for theme_key, expected_comp_color in (
        ("dark", "rgb(37, 99, 235)"),
        ("light", "rgb(37, 99, 235)"),
        ("highContrast", "rgb(255, 255, 0)"),
    ):
        info = progress_styles[theme_key]
        if info["width"] < 100 or info["height"] < 8:
            raise AssertionError(f"[happy_path] Unexpected .loading-progress dimensions for {theme_key}: {info}")
        if "linear-gradient" not in info["indBg"] or info["indAnim"] == "none":
            raise AssertionError(f"[happy_path] Missing animated :indeterminate sweep for {theme_key}: {info}")
        if "linear-gradient" not in info["compBg"] or info["compColor"] != expected_comp_color:
            raise AssertionError(f"[happy_path] Missing compile shimmer fill for {theme_key}: {info}")


def _assert_required_assets_ok(
    status_by_url: dict[str, int],
    failed_requests: list[str],
    csp_violations: list[str],
    console_errors: list[str],
    page_errors: list[str],
) -> None:
    for suffix in REQUIRED_HAPPY_PATH_ASSETS:
        matched = [code for url, code in status_by_url.items() if url.split("?")[0].endswith(suffix)]
        if not matched or any(code != 200 for code in matched):
            raise AssertionError(
                f"[happy_path] Expected HTTP 200 for {suffix}, observed: {matched}"
            )
    non_200 = {url: code for url, code in status_by_url.items() if code != 200}
    if non_200:
        raise AssertionError(f"[happy_path] Non-200 asset responses observed: {non_200}")
    if failed_requests:
        raise AssertionError(f"[happy_path] Failed network requests: {failed_requests}")
    assert_zero_csp_violations("happy_path", csp_violations)
    if console_errors:
        raise AssertionError(f"[happy_path] Console errors detected: {console_errors}")
    if page_errors:
        raise AssertionError(f"[happy_path] Uncaught page errors detected: {page_errors}")


def run_happy_path_check(
    browser: Browser,
    base_url: str,
    expected_csp: str,
    screenshot_dir: Path | None,
) -> None:
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = context.new_page()
        console_errors: list[str] = []
        page_errors: list[str] = []
        csp_violations: list[str] = []
        failed_requests: list[str] = []
        status_by_url: dict[str, int] = {}

        attach_csp_observer(page, csp_violations)
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
        page.on(
            "requestfailed",
            lambda req: failed_requests.append(f"{req.method} {req.url}: {req.failure}"),
        )
        page.on("response", lambda resp: status_by_url.__setitem__(resp.url, resp.status))

        doc_resp = page.goto(f"{base_url}/", wait_until="domcontentloaded")
        if doc_resp is None:
            raise AssertionError("[happy_path] Navigation returned no main document response")
        if doc_resp.status != 200:
            raise AssertionError(f"[happy_path] Expected HTTP 200 on /, got {doc_resp.status}")
        actual_csp = doc_resp.headers.get("content-security-policy", "")
        if actual_csp != expected_csp:
            raise AssertionError(
                f"[happy_path] Response CSP header mismatch: {actual_csp!r} != {expected_csp!r}"
            )

        _check_live_progress_bar(page)

        expect(page.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
        if any("net::ERR_ABORTED" in req for req in failed_requests):
            raise TransientBrowserCrashError(
                f"[happy_path] Loopback request aborted by Chromium NetworkService: {failed_requests}"
            )
        expect(page.locator("#loading_indicator")).to_have_count(0, timeout=2_000)
        expect(page.locator("html")).to_have_attribute("data-boot-initialized", "true")
        if page.locator("html").get_attribute("data-boot-failed") is not None:
            raise AssertionError("[happy_path] html[data-boot-failed] must not be set on clean boot")
        expect(page.locator("#error_container")).to_be_hidden()

        _check_themed_progress_styles(page)

        canvas = page.locator("#the_canvas_id")
        expect(canvas).to_be_visible()
        expect(canvas).to_be_focused()

        box = canvas.bounding_box()
        if not box or box["width"] < 800 or box["height"] < 500:
            raise AssertionError(f"[happy_path] Unexpected WebGL canvas dimensions: {box}")

        page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        page.wait_for_timeout(150)
        expect(canvas).to_be_focused()

        _assert_required_assets_ok(
            status_by_url, failed_requests, csp_violations, console_errors, page_errors
        )

        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "smoke_healthy_webgl_boot.png"))
        print("[PASS] happy_path: HTTP 200 assets, strict CSP, WebGL canvas rendered and focused")
    finally:
        context.close()
