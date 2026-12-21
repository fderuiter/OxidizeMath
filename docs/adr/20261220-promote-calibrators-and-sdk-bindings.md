# ADR 20261220: Promote Remaining Empirical CSV/JSON Calibrators and Expose Polyglot SDK Export/Calibration Bindings

## Status

Accepted (2026-12-20). Builds on Part 1/2 (PR #2169) and ADR 20261216 (Domain-Free `gui_framework`).

## Context

Part 1/2 promoted foundational headless export primitives (CSV/JSON escaping, bounded delimited parsing, typed tables, stereo PCM16 WAV synthesis, WebGPU `@compute` WGSL kernels, and fragment/compute shader foundries) into `oxidize_core` and `math_commons`, and promoted Markov and TDA point-cloud parsers into `pure_math`.

Eight domain-specific empirical CSV/JSON calibrators and actuarial formatters still lived inside `apps/gui_workbench_applied` and `apps/gui_workbench_pure_math`, preventing headless CLI, Python, WASM, and C/Julia consumers from invoking them without depending on the `egui` desktop workbenches.

## Decision

1. **Promote all remaining empirical CSV/JSON calibrators and actuarial formatters into their owning Tier 3 `domain_*` crates** without adding any `domain_* -> domain_*` peer edges or upward tier edges:
   - `domain_engineering::engineering::battery_degradation::io`: `parse_calibration_csv`, `calibrate_from_csv`.
   - `domain_medicine::medicine::clinical_trials::survival_io`: `parse_survival_cohorts`.
   - `domain_medicine::medicine::win_ratio::{cohort_io, waterfall_io, composite_io}`: `parse_cohort_csv`, `parse_cohort_json`, `load_and_analyze_cohort`, `evaluate_loaded_cohort`, `parse_win_ratio_cohort`, `evaluate_cohort`, `format_waterfall_csv`, `format_waterfall_json`, `parse_composite_cohort`.
   - `domain_finance::finance::portfolio_io`: `parse_return_series_payload`, `calibrate_ou_from_returns`, `AssetConfig`, `ImportedDatasetSummary`, `CalibratedReturnsData`, `PortfolioIoError`.
   - `domain_economics::economics::game_theory::glicko2_io`: `parse_glicko2_csv_periods`, `parse_glicko2_json_match_array`, `import_match_log_str`, `parse_match_log_str`, `MatchLogIoError`.
   - `domain_actuarial::actuarial::io` (strictly `#[cfg(feature = "std")]` to preserve `#![no_std]` compatibility): `parse_loss_triangle_payload`, `ActuarialAuditSummary`, `format_actuarial_csv`, `format_actuarial_json`.
2. **Replace GUI copies with thin delegating shims** in `apps/gui_workbench_applied` and `apps/gui_workbench_pure_math`, keeping `apps/gui_framework` strictly domain-free.
3. **Wire headless calibration and artifact export into `apps/oxidize-cli`**:
   - Add `oxidize-cli calibrate` (feature-gated per domain for strict single-domain isolation) and `oxidize-cli export`.
   - Update `apps/oxidize-cli/examples/battery_degradation_demo.rs` to parse empirical CSV input through `domain_engineering::engineering::battery_degradation::io`.
4. **Expose promoted exporters and calibrators across polyglot SDK bindings**:
   - `oxidize_wasm`: lean `oxidize_core`-backed CSV/JSON table serialization, CWE-1236 escaping, bounded CSV parsing, 2D Gray-Scott `@compute` WGSL emission, and stereo PCM16 WAV synthesis.
   - `oxidize_py`: PyO3 bindings and `.pyi` stubs for CSV/JSON/WGSL/WAV exporters and all promoted empirical domain calibrators.
   - `oxidize_ffi`: C99 `extern "C"` bindings, `cbindgen`-generated `oxidizemath.h`, and `abi_generated.jl` for battery CSV calibration, Mack Chain-Ladder loss-triangle reserving, CSV field escaping, and stereo PCM16 WAV synthesis.

## Consequences

- Every empirical CSV/JSON calibrator and headless exporter is now reusable from Rust (`oxidizemath`), CLI (`oxidize-cli`), WebAssembly (`oxidize_wasm`), Python (`oxidize_py`), and C/C++/Julia (`oxidize_ffi`).
- `domain_actuarial` and `oxidizemath` preserve `#![no_std]` and `alloc`-only compilation guarantees.
- `apps/gui_framework` remains domain-free and `oxidize_core` remains free of UI frameworks and `serde_json`.
- CLI, Python, and C FFI entrypoints enforce boundary validation (positive finite frequencies and `periods_per_year`, structured `DomainValidationError` metadata via `validation_py_err`, single-pass battery CSV calibration, `None` default Win Ratio censoring horizon, `dt = 1.0 / periods_per_year`, empty CSV field escaping, and diagnostic buffer clearing on `OxidizeStatus::Ok`).
