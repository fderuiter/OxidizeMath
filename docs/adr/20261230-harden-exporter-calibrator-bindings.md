# ADR 20261230: Harden Promoted Exporter and Calibrator Bindings and Enforce FFI Security Boundary Gate

## Status

Accepted (2026-12-30). Builds on ADR 20261220 (Promote Remaining Empirical CSV/JSON Calibrators and Expose Polyglot SDK Export/Calibration Bindings).

## Context

Newly promoted exporter and calibrator bindings in `oxidize_ffi`, `oxidize_wasm`, and `oxidize_py` lacked the safety guards already applied to core solver bindings:
- `oxidize_ffi::export_calibrators` omitted `catch_ffi_panic` unwind guards, `check_spans_disjoint` overlap validation, bounded `input_len` in `oxidize_export_escape_csv_field`, and pre-synthesis size computation in `oxidize_audio_synthesize_sine_wav`, while still referencing legacy `validate_const_slice` and `validate_out_ptr` helpers and marking `security_required = false`.
- `oxidize_wasm::export` used unbounded infallible `collect()` allocations under `panic = "abort"`, called `error_to_js_value` directly (causing native host panics on error paths), and skipped `freq_hz` validation.
- `oxidize_py::export_calibrators` and `domain_engineering::DepthOfDischarge::new_clamped` allowed `NaN` propagation, omitted `freq_hz` validation in `synthesize_sine_wav`, discarded calibrated asset moments/correlations in `calibrate_portfolio_returns`, and omitted per-arm subject counts in `parse_survival_cohorts`.

## Decision

1. **C ABI (`oxidize_ffi`)**:
   - Wrap all four `extern "C"` entrypoints in `export_calibrators.rs` with `catch_ffi_panic` and validate every input, output, `out_written`, and `diag_out` span with `check_spans_disjoint` (`FFI-006`) before constructing Rust slices or references.
   - Enforce `input_len <= DEFAULT_MAX_BYTES` in `oxidize_export_escape_csv_field` and compute required WAV byte length (`WAV_HEADER_BYTES + 4 * duration_samples.clamp(64, 480_000)`) before synthesis in `oxidize_audio_synthesize_sine_wav`.
   - Remove legacy `validate_const_slice` and `validate_out_ptr` helpers from `ffi_safety.rs`, set `security_required = true` in `oxidize_ffi/Cargo.toml`, and add `tests/security_ffi_boundary.rs`.
2. **WebAssembly (`oxidize_wasm`)**:
   - Define and re-export `MAX_EXPORT_CELLS`, enforce bounded fallible `try_reserve_exact` allocation in `build_numeric_table`, change fallible export functions and `wasm_synthesize_sine_wav_pcm16` to return `WasmSdkResult<_>`, and validate finite positive `freq_hz`.
3. **Python (`oxidize_py`) & `domain_engineering`**:
   - Harden `DepthOfDischarge::new_clamped` against `NaN`, reject non-finite `dod_percent` and invalid `freq_hz` via `validation_py_err`, expose `mu`/`sigma`/`marginal_u`/`corr_upper`/`mean_rho` in `calibrate_portfolio_returns`, expose per-arm counts (`arms`) in `parse_survival_cohorts`, and update `__init__.pyi`.
4. **CI Security Gate (`ci_verification`)**:
   - Wire an automated FFI invariant gate into `check-security` (`apps/ci_verification/src/security_gate/ffi_boundary.rs`) ensuring all `extern "C"` entrypoints returning `OxidizeStatus` in `oxidize_ffi` enforce `catch_ffi_panic` and span disjointness validation and disallow legacy unguarded helpers.

## Consequences

- All promoted exporter and calibrator bindings across C, WebAssembly, and Python now enforce unwind safety, aliasing/overlap rejection, bounded fallible allocation, finite input validation, and complete structured outputs.
- `oxidize_wasm` public Rust signatures for the five fallible export/audio functions now return `WasmSdkResult<_>` (preserving JS method names and exception conversion via `From<WasmSdkError> for JsValue`), and `api_baseline` is updated accordingly.
- Future `extern "C"` entrypoints in `oxidize_ffi` cannot bypass `catch_ffi_panic` or span disjointness validation without failing `check-security`.
