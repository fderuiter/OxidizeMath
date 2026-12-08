"""HTML/JS test harness, HTTP server, and Playwright Chromium launcher for WASM tests."""

from __future__ import annotations

import functools
import http.server
import sys
import threading
import urllib.parse
from pathlib import Path

from web_test_common import WEBGL_SWIFTSHADER_ARGS, ReusableThreadingTCPServer

PRODUCTION_CSP = (
    "default-src 'self'; "
    "base-uri 'self'; "
    "object-src 'none'; "
    "script-src 'self' 'wasm-unsafe-eval' blob:; "
    "style-src 'self' 'unsafe-inline'; "
    "worker-src 'self' blob:; "
    "connect-src 'self' blob:;"
)

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="color-scheme" content="dark">
    <meta name="theme-color" content="#121214">
    <title>OxidizeMath WASM Unit Test Runner</title>
</head>
<body>
    <div id="loading_indicator" role="status" aria-live="polite" aria-busy="true">Loading...</div>
    <canvas id="the_canvas_id" tabindex="0"></canvas>
    <div id="error_container" role="region" aria-labelledby="error_title" aria-describedby="error_message" style="display: none;">
        <h1 id="error_title">Error</h1>
        <p id="error_message"></p>
        <div id="webgl_instructions"></div>
        <button id="webgl_reload_button" type="button">Reload</button>
        <pre id="error_details" style="display: none;"></pre>
    </div>
    <pre id="output"></pre>
    <script type="module" src="./runner.js"></script>
</body>
</html>
"""

RUNNER_JS = """const outputEl = document.getElementById("output");
const rawConsoleLog = console.log.bind(console);

function appendLine(value) {
    const text = typeof value === "string"
        ? value
        : (value && value.textContent ? value.textContent : String(value));
    if (outputEl) {
        outputEl.textContent += text + "\\n";
    }
}

globalThis.__wbg_test_invoke = (fn) => fn();
globalThis.__wbgtest_og_console_log = (line) => rawConsoleLog(line);
globalThis.__wbg_test_output_writeln = (value) => appendLine(value);

async function runWbgAndOptionalUnit(cfg) {
    const bindings = await import("./wasm_test_bin.js");
    const wasm = await bindings.default();
    if (typeof bindings.__wbgtest_console_log === "function") {
        console.log = (...args) => bindings.__wbgtest_console_log(args);
        console.info = (...args) => bindings.__wbgtest_console_info(args);
        console.warn = (...args) => bindings.__wbgtest_console_warn(args);
        console.error = (...args) => bindings.__wbgtest_console_error(args);
        console.debug = (...args) => bindings.__wbgtest_console_debug(args);
    }

    let wbgPassed = true;
    if (cfg.run_wbg) {
        const selectedFns = [];
        for (const exportName of cfg.selected_wbgt_exports) {
            const fn = wasm[exportName];
            if (typeof fn !== "function") {
                throw new Error("Missing exported wasm-bindgen test function: " + exportName);
            }
            selectedFns.push(fn);
        }
        const cx = new bindings.WasmBindgenTestContext(false);
        if (cfg.filtered_out_wbgt > 0 && typeof cx.filtered_count === "function") {
            cx.filtered_count(cfg.filtered_out_wbgt);
        }
        if (cfg.include_ignored && typeof cx.include_ignored === "function") {
            cx.include_ignored(true);
        }
        const res = await cx.run(selectedFns);
        const outText = outputEl ? outputEl.textContent || "" : "";
        wbgPassed = res === true || (res !== false && outText.includes("test result: ok."));
    }

    let unitPassed = true;
    if (cfg.run_unit) {
        if (typeof wasm.main !== "function") {
            throw new Error("Expected exported main(argc, argv) function in unit test target");
        }
        const rc = wasm.main(0, 0);
        unitPassed = rc === 0;
        appendLine(
            `running ${cfg.unit_test_count} unit tests in ${cfg.binary_label}\\n` +
            `test result: ${unitPassed ? "ok" : "FAILED"}. ` +
            `${unitPassed ? cfg.unit_test_count : 0} passed; ${unitPassed ? 0 : 1} failed`
        );
    }

    return wbgPassed && unitPassed;
}

async function runRawUnit(cfg) {
    const resp = await fetch("./raw_unit_test.wasm");
    if (!resp.ok) {
        throw new Error("Failed to fetch raw_unit_test.wasm: HTTP " + resp.status);
    }
    const bytes = await resp.arrayBuffer();
    const mod = await WebAssembly.compile(bytes);
    const importObj = {};
    for (const imp of WebAssembly.Module.imports(mod)) {
        if (!importObj[imp.module]) {
            importObj[imp.module] = {};
        }
        if (imp.kind === "function") {
            importObj[imp.module][imp.name] = () => 0;
        }
    }
    const instance = await WebAssembly.instantiate(mod, importObj);
    if (typeof instance.exports.main !== "function") {
        throw new Error("Raw WASM unit binary does not export main(argc, argv)");
    }
    const rc = instance.exports.main(0, 0);
    const passed = rc === 0;
    appendLine(
        `running ${cfg.unit_test_count} unit tests in ${cfg.binary_label}\\n` +
        `test result: ${passed ? "ok" : "FAILED"}. ` +
        `${passed ? cfg.unit_test_count : 0} passed; ${passed ? 0 : 1} failed`
    );
    return passed;
}

async function runSuite() {
    try {
        const cfgResp = await fetch("./runner_config.json");
        if (!cfgResp.ok) {
            throw new Error("Failed to load runner_config.json: HTTP " + cfgResp.status);
        }
        const cfg = await cfgResp.json();
        const passed = cfg.mode === "raw_unit"
            ? await runRawUnit(cfg)
            : await runWbgAndOptionalUnit(cfg);
        outputEl.setAttribute("data-test-status", passed ? "ok" : "failed");
    } catch (err) {
        const detail = err && err.stack ? err.stack : String(err);
        appendLine("\\nRunner fatal error: " + detail);
        outputEl.setAttribute("data-test-status", "failed");
    }
}

runSuite();
"""


class WasmTestRequestHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        try:
            if parsed.path == "/__test_vfs_fixture.txt":
                body = b"oxidize-wasm-vfs-ok\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/__missing_vfs_fixture_404.txt":
                body = b"not found"
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()
        except OSError:
            self.close_connection = True

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", PRODUCTION_CSP)
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        return


def _run_single_attempt(
    sync_playwright: object,
    url: str,
    timeout_ms: int,
) -> tuple[str | None, str, list[str], list[str]]:
    csp_errors: list[str] = []
    page_errors: list[str] = []
    with sync_playwright() as playwright:  # type: ignore[operator]
        browser = playwright.chromium.launch(headless=True, args=WEBGL_SWIFTSHADER_ARGS)
        try:
            context = browser.new_context(accept_downloads=True)
            page = context.new_page()
            page.on(
                "console",
                lambda msg: csp_errors.append(msg.text)
                if msg.type == "error" and "Content Security Policy" in msg.text
                else None,
            )
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
            page.goto(url, wait_until="domcontentloaded")
            page.locator("#output[data-test-status]").wait_for(
                state="attached",
                timeout=timeout_ms,
            )
            status = page.locator("#output").get_attribute("data-test-status")
            rendered_output = page.locator("#output").inner_text()
        finally:
            browser.close()
    return status, rendered_output, csp_errors, page_errors


def _launch_chromium_suite(out_dir: Path) -> tuple[str | None, str, list[str], list[str]]:
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(
            "Error: Python 'playwright' package is not installed. "
            "Install with: python3 -m pip install --user playwright && "
            "python3 -m playwright install --with-deps chromium",
            file=sys.stderr,
        )
        return None, "", [], []

    handler = functools.partial(WasmTestRequestHandler, directory=str(out_dir))
    server = ReusableThreadingTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    status: str | None = None
    rendered_output = ""
    csp_errors: list[str] = []
    page_errors: list[str] = []
    try:
        url = f"http://127.0.0.1:{port}/index.html"
        for attempt in range(3):
            timeout_ms = 30_000 if attempt < 2 else 90_000
            try:
                status, rendered_output, csp_errors, page_errors = _run_single_attempt(
                    sync_playwright, url, timeout_ms
                )
                if (
                    attempt < 2
                    and status == "failed"
                    and "Runner fatal error: TypeError: Failed to fetch" in rendered_output
                    and not csp_errors
                ):
                    continue
                break
            except PlaywrightError as exc:
                if attempt < 2 and any(
                    t in str(exc)
                    for t in ("Page crashed", "Target crashed", "net::ERR_ABORTED", "Timeout")
                ):
                    continue
                raise
    finally:
        server.shutdown()
        server.server_close()

    return status, rendered_output, csp_errors, page_errors
