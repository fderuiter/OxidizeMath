"""Forced-colors WCAG contrast and WebGL recovery overlay accessibility checks."""

from __future__ import annotations

import re
from pathlib import Path

from playwright.sync_api import Browser, expect

from .browser import (
    TransientBrowserCrashError,
    assert_zero_csp_violations,
    attach_csp_observer,
    attach_unrouted_script_abort_observer,
)

WARM_HC_ENVELOPE = (
    '{"schema_version":"1.0.0","app_version":"0.4.0",'
    '"timestamp":"2026-11-27T00:00:00Z",'
    '"app_state":{"theme":"HighContrast","selected_tab":0,"tab_states":{}}}'
)


def _parse_css_rgba(raw: str) -> tuple[float, float, float, float]:
    nums = [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]+)?", raw)]
    if len(nums) == 3:
        return nums[0], nums[1], nums[2], 1.0
    if len(nums) >= 4:
        return nums[0], nums[1], nums[2], nums[3]
    raise AssertionError(f"Unable to parse CSS color value: {raw!r}")


def _wcag_contrast(fg_raw: str, bg_raw: str) -> float:
    fr, fg, fb, fa = _parse_css_rgba(fg_raw)
    br, bg_g, bb, _ = _parse_css_rgba(bg_raw)
    cr = fr * fa + br * (1.0 - fa)
    cg = fg * fa + bg_g * (1.0 - fa)
    cb = fb * fa + bb * (1.0 - fa)

    def _lum(rgb: tuple[float, float, float]) -> float:
        vals = []
        for ch in rgb:
            s = ch / 255.0
            vals.append(s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4)
        return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]

    l1 = _lum((cr, cg, cb))
    l2 = _lum((br, bg_g, bb))
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def _assert_forced_colors_preboot(
    label: str,
    scheme: str,
    reduced: str,
    preboot: dict[str, object],
) -> None:
    loading: dict[str, str] = preboot["loading"]  # type: ignore[assignment]
    spinner: dict[str, str] = preboot["spinner"]  # type: ignore[assignment]
    badge: dict[str, str] = preboot["badge"]  # type: ignore[assignment]
    wave: dict[str, str] = preboot["wave"]  # type: ignore[assignment]
    progress: dict[str, str] = preboot["progress"]  # type: ignore[assignment]

    canvas_bg = loading["bg"]
    if scheme == "light":
        if canvas_bg == "rgb(0, 0, 0)":
            raise AssertionError(f"[{label}] Light forced-colors Canvas turned black: {preboot}")
        if spinner["btc"] == "rgb(255, 255, 0)":
            raise AssertionError(f"[{label}] Dark #ffff00 leaked onto light forced-colors spinner: {preboot}")
        if wave["stroke"] == "rgb(255, 255, 0)":
            raise AssertionError(f"[{label}] Dark #ffff00 leaked onto light forced-colors brand-wave: {preboot}")

    spinner_ratio = _wcag_contrast(spinner["btc"], canvas_bg)
    if spinner_ratio < 3.0:
        raise AssertionError(
            f"[{label}] Spinner active indicator contrast {spinner_ratio:.2f}:1 < 3:1 ({preboot})"
        )
    wave_ratio = _wcag_contrast(wave["stroke"], badge["fill"])
    if wave_ratio < 3.0:
        raise AssertionError(
            f"[{label}] Brand wave contrast {wave_ratio:.2f}:1 < 3:1 ({preboot})"
        )
    progress_border_ratio = _wcag_contrast(progress["btc"], canvas_bg)
    if progress_border_ratio < 3.0:
        raise AssertionError(
            f"[{label}] Progress border contrast {progress_border_ratio:.2f}:1 < 3:1 ({preboot})"
        )
    if reduced == "reduce" and spinner["anim"] != "none":
        raise AssertionError(f"[{label}] Reduced-motion spinner still animating: {preboot}")


def _check_forced_colors_variant(
    browser: Browser,
    base_url: str,
    label: str,
    scheme: str,
    warm: bool,
    reduced: str,
    screenshot_dir: Path | None,
) -> None:
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 800},
        forced_colors="active",
        color_scheme=scheme,
        reduced_motion=reduced,
    )
    try:
        pg = ctx.new_page()
        csp_violations: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(pg, csp_violations)
        attach_unrouted_script_abort_observer(pg, aborted_unrouted)
        pg.add_init_script(
            """(() => {
                let releaseFn = null;
                const gate = new Promise((resolve) => { releaseFn = resolve; });
                window.__releaseWasmGate = () => { if (releaseFn) releaseFn(); };
                const origFetch = window.fetch.bind(window);
                window.fetch = async (input, init) => {
                    const url = typeof input === 'string' ? input : (input && input.url ? input.url : '');
                    if (url.includes('math_explorer_gui_bg.wasm')) {
                        await gate;
                    }
                    return origFetch(input, init);
                };
            })();"""
        )
        if warm:
            pg.add_init_script(f"window.localStorage.setItem('app', {WARM_HC_ENVELOPE!r});")

        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        expect(pg.locator("#loading_indicator")).to_be_visible()

        preboot = pg.evaluate(
            """() => {
                const cs = (sel) => {
                    const el = document.querySelector(sel);
                    const st = getComputedStyle(el);
                    return {
                        bg: st.backgroundColor,
                        fg: st.color,
                        btc: st.borderTopColor,
                        brc: st.borderRightColor,
                        fill: st.fill,
                        stroke: st.stroke,
                        anim: st.animationName,
                    };
                };
                return {
                    loading: cs('#loading_indicator'),
                    spinner: cs('.spinner'),
                    badge: cs('.brand-badge'),
                    wave: cs('.brand-wave'),
                    progress: cs('#loading_progress'),
                    metaScheme: document.querySelector('meta[name="color-scheme"]')?.getAttribute('content'),
                    metaTheme: document.querySelector('meta[name="theme-color"]')?.getAttribute('content'),
                };
            }"""
        )
        if screenshot_dir is not None and label == "warm_light_forced_colors":
            pg.screenshot(path=str(screenshot_dir / "smoke_forced_colors_light_startup.png"))

        pg.evaluate("window.__releaseWasmGate && window.__releaseWasmGate()")
        _assert_forced_colors_preboot(label, scheme, reduced, preboot)

        try:
            expect(pg.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
            expect(pg.locator("#the_canvas_id")).to_be_focused()
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[{label}] Unrouted script aborted by Chromium NetworkService: {aborted_unrouted}"
                ) from exc
            raise

        postboot_meta = pg.evaluate(
            """() => ({
                inlineScheme: document.documentElement.style.getPropertyValue('color-scheme'),
                metaScheme: document.querySelector('meta[name="color-scheme"]')?.getAttribute('content'),
                metaTheme: document.querySelector('meta[name="theme-color"]')?.getAttribute('content'),
            })"""
        )
        if postboot_meta["metaScheme"] != "dark light" or postboot_meta["inlineScheme"] != "":
            raise AssertionError(
                f"[{label}] Forced-colors color-scheme metadata clobbered: {postboot_meta}"
            )
        if scheme == "light" and postboot_meta["metaTheme"] == "#000000":
            raise AssertionError(
                f"[{label}] Light forced-colors theme-color clobbered to #000000: {postboot_meta}"
            )
        assert_zero_csp_violations(label, csp_violations)
    finally:
        ctx.close()


def _check_webgl_recovery_overlay_focus(
    browser: Browser,
    base_url: str,
    screenshot_dir: Path | None,
) -> None:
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
                    f"[webgl_recovery_focus] Unrouted script aborted: {aborted_unrouted}"
                ) from exc
            raise

        pg.evaluate(
            """() => {
                const c = document.getElementById('the_canvas_id');
                c.dispatchEvent(new Event('webglcontextlost', { cancelable: true }));
            }"""
        )
        overlay = pg.locator("#webgl_recovery_overlay")
        expect(overlay).to_be_visible()
        expect(overlay).to_have_attribute("aria-busy", "true")
        expect(pg.locator("#the_canvas_id")).to_have_attribute("aria-hidden", "true")
        if not pg.evaluate("() => document.getElementById('the_canvas_id').inert === true"):
            raise AssertionError("[webgl_recovery_focus] Expected #the_canvas_id.inert === true during recovery")
        expect(pg.locator("#webgl_recovery_reload_button")).to_be_visible()
        expect(pg.locator("#webgl_recovery_reload_button")).to_be_focused()
        expect(pg.locator("#webgl_recovery_download_button")).to_be_visible()

        if screenshot_dir is not None:
            pg.screenshot(path=str(screenshot_dir / "smoke_webgl_recovery_overlay_focus.png"))

        pg.keyboard.press("Tab")
        expect(pg.locator("#webgl_recovery_download_button")).to_be_focused()

        pg.evaluate(
            """() => {
                const c = document.getElementById('the_canvas_id');
                c.dispatchEvent(new Event('webglcontextrestored'));
            }"""
        )
        expect(overlay).to_be_hidden(timeout=15_000)
        expect(pg.locator("#the_canvas_id")).to_be_focused()
        restored_canvas = pg.evaluate(
            """() => {
                const c = document.getElementById('the_canvas_id');
                return {
                    inertProp: Boolean(c.inert),
                    inertAttr: c.hasAttribute('inert'),
                    ariaHidden: c.getAttribute('aria-hidden'),
                };
            }"""
        )
        if restored_canvas["inertProp"] or restored_canvas["inertAttr"] or restored_canvas["ariaHidden"] is not None:
            raise AssertionError(
                f"[webgl_recovery_focus] Expected inert/aria-hidden cleared after restore: {restored_canvas}"
            )

        pg.evaluate(
            """() => {
                Storage.prototype.setItem = function () {
                    throw new DOMException('Quota exceeded', 'QuotaExceededError');
                };
                const c = document.getElementById('the_canvas_id');
                c.dispatchEvent(new Event('webglcontextlost', { cancelable: true }));
            }"""
        )
        expect(overlay).to_be_visible()
        dl_btn = pg.locator("#webgl_recovery_download_button")
        expect(dl_btn).to_be_visible()
        expect(dl_btn).to_have_attribute("data-storage-blocked", "true")
        expect(dl_btn).to_be_focused()
        assert_zero_csp_violations("webgl_recovery_focus", csp_violations)
    finally:
        ctx.close()


def run_forced_colors_and_recovery_overlay_checks(
    browser: Browser,
    base_url: str,
    dist_dir: Path,
    screenshot_dir: Path | None = None,
) -> None:
    _ = dist_dir
    for label, scheme, warm, reduced in (
        ("cold_light_forced_colors", "light", False, "no-preference"),
        ("warm_light_forced_colors", "light", True, "no-preference"),
        ("warm_light_forced_colors_reduced_motion", "light", True, "reduce"),
        ("warm_dark_forced_colors", "dark", True, "no-preference"),
    ):
        _check_forced_colors_variant(
            browser, base_url, label, scheme, warm, reduced, screenshot_dir
        )

    _check_webgl_recovery_overlay_focus(browser, base_url, screenshot_dir)
    print(
        "[PASS] forced_colors_and_recovery_overlay: cold/warm light & dark forced-colors >=3:1 contrast, inert canvas, overlay focus, and restore refocus verified"
    )
