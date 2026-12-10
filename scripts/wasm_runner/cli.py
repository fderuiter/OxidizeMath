"""Cargo libtest CLI argument parsing, test filtering, and runner entrypoint."""

from __future__ import annotations

import json
import mimetypes
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from web_test_common import raise_nofile_limit

from .harness import INDEX_HTML, RUNNER_JS, _launch_chromium_suite
from .wasm_inspect import DiscoveredTest, WasmBinarySummary, inspect_wasm_binary

_NOOP_FLAGS = frozenset({"--test", "--bench", "--report-time", "--ensure-time", "--shuffle"})
_VALUE_SKIP_FLAGS = frozenset({"--color", "--logfile", "--shuffle-seed", "-Z"})
_VALUE_SKIP_PREFIXES = ("--color=", "--logfile=", "--shuffle-seed=")


@dataclass
class TestRunnerOptions:
    filters: list[str] = field(default_factory=list)
    skips: list[str] = field(default_factory=list)
    exact: bool = False
    list_only: bool = False
    include_ignored: bool = False
    only_ignored: bool = False
    test_threads: int | None = None
    quiet: bool = False
    nocapture: bool = False
    output_format: str = "pretty"
    show_help: bool = False


def _parse_positive_int(flag: str, raw: str) -> int:
    try:
        value = int(raw, 10)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for '{flag}': {raw!r}") from exc
    if value < 1:
        raise ValueError(f"Value for '{flag}' must be >= 1, got {value}")
    return value


def _require_next_arg(extra_args: list[str], idx: int, flag: str) -> tuple[str, int]:
    if idx + 1 >= len(extra_args):
        raise ValueError(f"Argument to option '{flag}' missing")
    return extra_args[idx + 1], idx + 1


def _handle_boolean_flag(arg: str, opts: TestRunnerOptions) -> bool:
    if arg in ("-h", "--help"):
        opts.show_help = True
    elif arg == "--list":
        opts.list_only = True
    elif arg == "--exact":
        opts.exact = True
    elif arg == "--ignored":
        opts.only_ignored = True
        opts.include_ignored = True
    elif arg == "--include-ignored":
        opts.include_ignored = True
    elif arg in ("-q", "--quiet"):
        opts.quiet = True
    elif arg in ("--nocapture", "--no-capture", "--show-output"):
        opts.nocapture = True
    elif arg in _NOOP_FLAGS:
        pass
    else:
        return False
    return True


def _handle_value_flag(
    arg: str,
    extra_args: list[str],
    idx: int,
    opts: TestRunnerOptions,
) -> tuple[bool, int]:
    if arg == "--skip":
        val, idx = _require_next_arg(extra_args, idx, "--skip")
        opts.skips.append(val)
    elif arg.startswith("--skip="):
        opts.skips.append(arg.split("=", 1)[1])
    elif arg in ("--test-threads", "-t"):
        val, idx = _require_next_arg(extra_args, idx, arg)
        opts.test_threads = _parse_positive_int(arg, val)
    elif arg.startswith("--test-threads="):
        opts.test_threads = _parse_positive_int("--test-threads", arg.split("=", 1)[1])
    elif arg == "--format":
        val, idx = _require_next_arg(extra_args, idx, "--format")
        opts.output_format = val
    elif arg.startswith("--format="):
        opts.output_format = arg.split("=", 1)[1]
    elif arg in _VALUE_SKIP_FLAGS:
        _, idx = _require_next_arg(extra_args, idx, arg)
    elif arg.startswith(_VALUE_SKIP_PREFIXES) or (arg.startswith("-Z") and len(arg) > 2):
        pass
    else:
        return False, idx
    return True, idx


def parse_cargo_test_args(extra_args: list[str]) -> TestRunnerOptions:
    opts = TestRunnerOptions()
    idx = 0
    positional_only = False
    while idx < len(extra_args):
        arg = extra_args[idx]
        if positional_only:
            opts.filters.append(arg)
        elif arg == "--":
            positional_only = True
        elif _handle_boolean_flag(arg, opts):
            pass
        else:
            handled, idx = _handle_value_flag(arg, extra_args, idx, opts)
            if not handled:
                if arg.startswith("-"):
                    raise ValueError(f"Unrecognized option: '{arg}'")
                opts.filters.append(arg)
        idx += 1
    return opts


def _pattern_matches(test: DiscoveredTest, pattern: str, exact: bool) -> bool:
    if exact:
        return pattern == test.canonical_name or pattern == test.crate_qualified_name
    return pattern in test.canonical_name or pattern in test.crate_qualified_name


def filter_tests(tests: list[DiscoveredTest], opts: TestRunnerOptions) -> list[DiscoveredTest]:
    selected: list[DiscoveredTest] = []
    for test in tests:
        if opts.only_ignored and test.export_name is None and not test.ignored:
            continue
        if any(_pattern_matches(test, skip, opts.exact) for skip in opts.skips):
            continue
        if opts.filters and not any(_pattern_matches(test, flt, opts.exact) for flt in opts.filters):
            continue
        selected.append(test)
    return selected


def print_runner_help() -> None:
    print(
        "Usage: wasm_test_runner.py <path-to-test.wasm> [OPTIONS] [FILTER...]\n\n"
        "Options:\n"
        "  --list                 List all discovered tests in libtest format\n"
        "  --exact                Exactly match filter and skip names\n"
        "  --skip <PATTERN>       Skip tests whose names match PATTERN (repeatable)\n"
        "  --test-threads <N>     Compatibility flag for Cargo test thread count\n"
        "  --ignored              Run only ignored tests\n"
        "  --include-ignored      Run both ignored and non-ignored tests\n"
        "  --format <FMT>         Configure output format (pretty|terse|json)\n"
        "  -q, --quiet            Display minimal output\n"
        "  --nocapture            Compatibility flag for uncaptured console output"
    )


def _active_test_pools(
    summary: WasmBinarySummary,
    opts: TestRunnerOptions,
) -> tuple[list[DiscoveredTest], list[DiscoveredTest]]:
    """Selects which test pools apply for the binary (`wbgt_tests` and/or `unit_tests`)."""
    _ = opts
    if summary.wbgt_tests:
        # GUI crates' #[test] pools contain desktop host-filesystem/thread kittest suites,
        # whereas library crates (oxidize_core, egui_plot) run both browser and #[test] suites.
        is_gui_crate = (
            summary.crate_name in {"math_explorer_gui", "gui_framework"}
            or summary.crate_name.startswith("gui_workbench_")
        )
        include_unit_pool = not is_gui_crate
        unit_pool = summary.unit_tests if include_unit_pool else []
        return summary.wbgt_tests, unit_pool
    return [], summary.unit_tests


def _prepare_wbindgen_bundle(wasm_path: Path, out_dir: Path) -> int:
    wasm_bindgen_bin = shutil.which("wasm-bindgen")
    if not wasm_bindgen_bin:
        print(
            "Error: 'wasm-bindgen' CLI not found on PATH. Install wasm-bindgen-cli.",
            file=sys.stderr,
        )
        return 2
    proc = subprocess.run(
        [
            wasm_bindgen_bin,
            str(wasm_path),
            "--out-dir",
            str(out_dir),
            "--out-name",
            "wasm_test_bin",
            "--target",
            "web",
            "--no-typescript",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode

    js_wrapper = out_dir / "wasm_test_bin.js"
    js_text = js_wrapper.read_text(encoding="utf-8")
    js_text = js_text.replace(
        "wasm.__wbindgen_start();",
        'if (typeof wasm.__wbindgen_init_externref_table === "function") { wasm.__wbindgen_init_externref_table(); }',
    )
    js_wrapper.write_text(js_text, encoding="utf-8")
    return 0


def _execute_browser_tests(
    wasm_path: Path,
    summary: WasmBinarySummary,
    wbgt_pool: list[DiscoveredTest],
    selected_wbgt: list[DiscoveredTest],
    selected_unit: list[DiscoveredTest],
    opts: TestRunnerOptions,
) -> int:
    mimetypes.add_type("application/wasm", ".wasm")
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("application/json", ".json")

    with tempfile.TemporaryDirectory(prefix="oxidize_wasm_tests_") as tmp_dir:
        out_dir = Path(tmp_dir)
        use_wbindgen = bool(selected_wbgt) or summary.has_wbindgen_imports
        if use_wbindgen:
            rc = _prepare_wbindgen_bundle(wasm_path, out_dir)
            if rc != 0:
                return rc
            mode = "wbg_and_unit"
        else:
            shutil.copyfile(wasm_path, out_dir / "raw_unit_test.wasm")
            mode = "raw_unit"

        runner_cfg = {
            "mode": mode,
            "run_wbg": bool(selected_wbgt),
            "selected_wbgt_exports": [t.export_name for t in selected_wbgt if t.export_name],
            "filtered_out_wbgt": len(wbgt_pool) - len(selected_wbgt),
            "include_ignored": opts.include_ignored,
            "run_unit": bool(selected_unit),
            "unit_test_count": len(selected_unit),
            "binary_label": wasm_path.name,
        }
        (out_dir / "runner_config.json").write_text(json.dumps(runner_cfg), encoding="utf-8")
        (out_dir / "index.html").write_text(INDEX_HTML, encoding="utf-8")
        (out_dir / "runner.js").write_text(RUNNER_JS, encoding="utf-8")

        status, rendered_output, csp_errors, page_errors = _launch_chromium_suite(out_dir)

        if rendered_output.strip() and not opts.quiet:
            print(rendered_output)

        if csp_errors:
            for err in csp_errors:
                print(f"CSP violation during WASM unit tests: {err}", file=sys.stderr)
            return 1
        if page_errors:
            for err in page_errors:
                print(f"Uncaught page error during WASM unit tests: {err}", file=sys.stderr)
            return 1

        return 0 if status == "ok" else 1


def _print_test_list(all_selected: list[DiscoveredTest], output_format: str) -> None:
    for test in all_selected:
        print(f"{test.canonical_name}: test")
    if output_format != "terse":
        if all_selected:
            print()
        print(f"{len(all_selected)} tests, 0 benchmarks")


def main() -> int:
    raise_nofile_limit()
    if len(sys.argv) < 2:
        print("Usage: wasm_test_runner.py <path-to-test.wasm> [test-args...]", file=sys.stderr)
        return 2
    if sys.argv[1] in ("-h", "--help"):
        print_runner_help()
        return 0

    wasm_path = Path(sys.argv[1]).resolve()
    if not wasm_path.is_file():
        print(f"Error: WASM test binary not found: {wasm_path}", file=sys.stderr)
        return 2

    try:
        opts = parse_cargo_test_args(sys.argv[2:])
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if opts.show_help:
        print_runner_help()
        return 0

    summary = inspect_wasm_binary(wasm_path)
    wbgt_pool, unit_pool = _active_test_pools(summary, opts)
    selected_wbgt = filter_tests(wbgt_pool, opts)
    selected_unit = filter_tests(unit_pool, opts)
    all_selected = [*selected_wbgt, *selected_unit]
    total_pool_count = len(wbgt_pool) + len(unit_pool)

    if opts.list_only:
        _print_test_list(all_selected, opts.output_format)
        return 0

    if (opts.filters or opts.skips) and not all_selected:
        print(
            f"error: 0 tests matched filter {opts.filters!r} (skip={opts.skips!r}, exact={opts.exact}) "
            f"in {wasm_path.name} ({total_pool_count} available tests)",
            file=sys.stderr,
        )
        return 1

    if not all_selected:
        if not opts.quiet:
            print(f"\nrunning 0 tests in {wasm_path.name}\ntest result: ok. 0 passed; 0 failed\n")
        return 0

    return _execute_browser_tests(wasm_path, summary, wbgt_pool, selected_wbgt, selected_unit, opts)
