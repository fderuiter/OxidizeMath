"""Startup telemetry probe, truncated WASM stream checks, and compressed progress/ARIA checks."""

from __future__ import annotations

import re
from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from .browser import (
    EXPECTED_FAULTS,
    TransientBrowserCrashError,
    assert_zero_csp_violations,
    attach_csp_observer,
    attach_unrouted_script_abort_observer,
    verify_error_recovery,
)

STARTUP_TELEMETRY_PROBE_JS = b"""(function () {
    const trace = {
        bytesTexts: [],
        politeAnnouncements: [],
        sawHundredPercent: false,
        sawDownloadCompleteAnnouncement: false,
        sawIndeterminateFill: false,
        sawDeterminateClearPhase: false,
        sawCompilePhaseShimmer: false,
    };
    window.__mathExplorerSmokeTrace = trace;

    function recordDomSnapshot() {
        const bytesEl = document.getElementById('loading_bytes');
        if (bytesEl) {
            const txt = (bytesEl.textContent || '').trim();
            if (txt && trace.bytesTexts[trace.bytesTexts.length - 1] !== txt) {
                trace.bytesTexts.push(txt);
            }
            if (txt.indexOf('(100%)') !== -1) {
                trace.sawHundredPercent = true;
            }
        }
        const progressEl = document.getElementById('loading_progress');
        if (progressEl) {
            const vText = progressEl.getAttribute('aria-valuetext') || '';
            if (/^100%\\b/.test(vText)) {
                trace.sawHundredPercent = true;
            }
            const rect = progressEl.getBoundingClientRect();
            const barStyle = window.getComputedStyle(progressEl, '::-webkit-progress-bar');
            const phase = progressEl.getAttribute('data-phase');
            if (
                progressEl.matches(':indeterminate') &&
                !phase &&
                rect.width >= 100 &&
                rect.height >= 8 &&
                (barStyle.backgroundImage || '').indexOf('linear-gradient') !== -1
            ) {
                trace.sawIndeterminateFill = true;
            }
            if (progressEl.hasAttribute('value') && !phase) {
                trace.sawDeterminateClearPhase = true;
            }
            if (
                progressEl.matches(':indeterminate') &&
                phase === 'compile' &&
                rect.width >= 100 &&
                rect.height >= 8 &&
                barStyle.backgroundColor === 'rgb(37, 99, 235)' &&
                (barStyle.backgroundImage || '').indexOf('linear-gradient') !== -1
            ) {
                trace.sawCompilePhaseShimmer = true;
            }
        }
        const slot0 = document.getElementById('aria-live-polite-slot-0');
        const slot1 = document.getElementById('aria-live-polite-slot-1');
        const s0 = slot0 && slot0.textContent ? slot0.textContent.trim() : '';
        const s1 = slot1 && slot1.textContent ? slot1.textContent.trim() : '';
        const activePolite = s0 || s1;
        if (
            activePolite &&
            trace.politeAnnouncements[trace.politeAnnouncements.length - 1] !== activePolite
        ) {
            trace.politeAnnouncements.push(activePolite);
            if (activePolite.indexOf('Download complete.') !== -1) {
                trace.sawDownloadCompleteAnnouncement = true;
            }
        }
    }

    const attachObserver = () => {
        const root = document.documentElement || document;
        if (!root || typeof MutationObserver === 'undefined') {
            return;
        }
        recordDomSnapshot();
        const obs = new MutationObserver(() => {
            recordDomSnapshot();
        });
        obs.observe(root, {
            subtree: true,
            childList: true,
            characterData: true,
            attributes: true,
            attributeFilter: ['value', 'max', 'aria-valuenow', 'aria-valuetext', 'data-phase'],
        });
    };

    if (document.documentElement) {
        attachObserver();
    } else {
        document.addEventListener('DOMContentLoaded', attachObserver, { once: true });
    }
})();
"""


def install_telemetry_probe(page: Page, dist_dir: Path) -> None:
    reload_bytes = STARTUP_TELEMETRY_PROBE_JS + (dist_dir / "reload.js").read_bytes()
    page.route(
        "**/reload.js*",
        lambda route: route.fulfill(
            status=200,
            content_type="text/javascript",
            body=reload_bytes,
        ),
    )


def run_truncated_stream_check(
    browser: Browser,
    base_url: str,
    dist_dir: Path,
    scenario: str,
    wasm_mode: str,
    screenshot_path: Path | None = None,
) -> None:
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = context.new_page()
        csp_violations: list[str] = []
        aborted_unrouted: list[str] = []
        attach_csp_observer(page, csp_violations)
        attach_unrouted_script_abort_observer(page, aborted_unrouted)
        install_telemetry_probe(page, dist_dir)

        page.goto(f"{base_url}/?wasm_mode={wasm_mode}", wait_until="domcontentloaded")
        try:
            verify_error_recovery(page, scenario, EXPECTED_FAULTS["network"])
        except AssertionError as exc:
            if aborted_unrouted:
                raise TransientBrowserCrashError(
                    f"[{scenario}] Unrouted script aborted by Chromium NetworkService: {aborted_unrouted}"
                ) from exc
            raise
        page.wait_for_timeout(40)

        trace = page.evaluate("() => window.__mathExplorerSmokeTrace")
        if trace["sawHundredPercent"]:
            raise AssertionError(
                f"[{scenario}] Truncated stream flashed fake 100% progress: {trace['bytesTexts']}"
            )
        if trace["sawDownloadCompleteAnnouncement"]:
            raise AssertionError(
                f"[{scenario}] Truncated stream announced download completion: {trace['politeAnnouncements']}"
            )
        assert_zero_csp_violations(scenario, csp_violations)

        if screenshot_path is not None:
            page.screenshot(path=str(screenshot_path))
        print(
            f"[PASS] {scenario}: category='network', 0 fake 100% banners, 0 completion announcements"
        )
    finally:
        context.close()


def extract_reported_totals_mb(bytes_texts: list[str]) -> list[float]:
    totals: list[float] = []
    for entry in bytes_texts:
        slash_match = re.search(r"/\s*([0-9]+\.[0-9]+)\s*MB\b", entry)
        if slash_match:
            totals.append(float(slash_match.group(1)))
            continue
        loaded_match = re.search(r"^([0-9]+\.[0-9]+)\s*MB\s+loaded\b", entry)
        if loaded_match:
            totals.append(float(loaded_match.group(1)))
    return totals


def _assert_reported_wire_totals(
    scenario: str,
    bytes_texts: list[str],
    expected_mb: float,
    uncompressed_mb: float,
) -> list[float]:
    reported_totals = extract_reported_totals_mb(bytes_texts)
    if not reported_totals:
        raise AssertionError(
            f"[{scenario}] Expected MB totals in #loading_bytes, observed: {bytes_texts}"
        )
    for observed_mb in reported_totals:
        if abs(observed_mb - expected_mb) > 0.01:
            raise AssertionError(
                f"[{scenario}] Expected wire total {expected_mb:.2f} MB (±0.01 MB), got {observed_mb:.2f} MB in {bytes_texts}"
            )
        if abs(observed_mb - uncompressed_mb) <= 0.05:
            raise AssertionError(
                f"[{scenario}] Inflated decoded total {observed_mb:.2f} MB reported instead of wire {expected_mb:.2f} MB"
            )
    return reported_totals


def _assert_progress_phases_and_aria(scenario: str, trace: dict[str, object]) -> None:
    if not trace["sawIndeterminateFill"]:
        raise AssertionError(f"[{scenario}] Missing visible :indeterminate sweep fill on #loading_progress")
    if not trace["sawDeterminateClearPhase"]:
        raise AssertionError(f"[{scenario}] Expected determinate transfer to clear data-phase on #loading_progress")
    if not trace["sawCompilePhaseShimmer"]:
        raise AssertionError(f"[{scenario}] Missing [data-phase='compile'] full-track shimmer on #loading_progress")

    polite_log: list[str] = trace["politeAnnouncements"]  # type: ignore[assignment]
    required_sequence = [
        "WebAssembly download 25% complete.",
        "WebAssembly download 50% complete.",
        "WebAssembly download 75% complete.",
        "Download complete. Compiling WebAssembly module.",
    ]
    indices: list[int] = []
    for milestone in required_sequence:
        if milestone not in polite_log:
            raise AssertionError(
                f"[{scenario}] Missing polite ARIA milestone {milestone!r} in {polite_log}"
            )
        indices.append(polite_log.index(milestone))
    if indices != sorted(indices):
        raise AssertionError(
            f"[{scenario}] Polite ARIA milestones announced out of order: {polite_log}"
        )


def run_compressed_progress_and_aria_check(
    browser: Browser,
    base_url: str,
    dist_dir: Path,
    scenario: str,
    wasm_mode: str,
    expected_wire_bytes: int,
    uncompressed_bytes: int,
    screenshot_path: Path | None = None,
) -> None:
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = context.new_page()
        csp_violations: list[str] = []
        console_errors: list[str] = []
        page_errors: list[str] = []
        aborted_assets: list[str] = []
        attach_csp_observer(page, csp_violations)
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
        page.on(
            "requestfailed",
            lambda req: aborted_assets.append(f"{req.url}: {req.failure}")
            if req.failure == "net::ERR_ABORTED"
            else None,
        )
        install_telemetry_probe(page, dist_dir)

        page.goto(f"{base_url}/?wasm_mode={wasm_mode}", wait_until="domcontentloaded")
        try:
            expect(page.locator("#loading_indicator")).to_be_hidden(timeout=20_000)
            expect(page.locator("#error_container")).to_be_hidden()
            expect(page.locator("#the_canvas_id")).to_be_visible()
            expect(page.locator("#the_canvas_id")).to_be_focused()
        except AssertionError as exc:
            if aborted_assets:
                raise TransientBrowserCrashError(
                    f"[{scenario}] Loopback request aborted by Chromium NetworkService: {aborted_assets}"
                ) from exc
            raise

        trace = page.evaluate("() => window.__mathExplorerSmokeTrace")
        expected_mb = round(expected_wire_bytes / 1_000_000.0, 2)
        uncompressed_mb = round(uncompressed_bytes / 1_000_000.0, 2)
        reported_totals = _assert_reported_wire_totals(
            scenario, trace["bytesTexts"], expected_mb, uncompressed_mb
        )
        _assert_progress_phases_and_aria(scenario, trace)

        assert_zero_csp_violations(scenario, csp_violations)
        if console_errors:
            raise AssertionError(f"[{scenario}] Console errors detected: {console_errors}")
        if page_errors:
            raise AssertionError(f"[{scenario}] Uncaught page errors detected: {page_errors}")

        if screenshot_path is not None:
            page.screenshot(path=str(screenshot_path))
        print(
            f"[PASS] {scenario}: wire_total={reported_totals[-1]:.2f} MB (expected {expected_mb:.2f} MB), ARIA 25%->50%->75%->compile verified"
        )
    finally:
        context.close()
