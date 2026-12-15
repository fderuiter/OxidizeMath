# ADR 20261215: Consolidate Headless CSV and Export Utilities into `oxidize_core`

## Status

Accepted (2026-12-15)

## Context

Headless CSV escaping, JSON string escaping, UTF-8 BOM stripping, bounded delimited text parsing, and typed table serialization were previously split across `eframe`-coupled `gui_framework` (`apps/gui_framework/src/csv_reader.rs`, `apps/gui_framework/src/framework/export_tables.rs`) and `egui`-coupled `egui_plot` (`crates/04_bindings/egui_plot/src/export.rs`, `file_io.rs`). Because `oxidize-cli` and `pure_math` cannot depend on GUI crates, nine separate CSV escaping helpers diverged on CWE-1236 formula-injection protection and RFC 4180 quoting, `oxidize-cli` parsed CSV with naive comma splitting and wrote unescaped CSV output, and three `graph_theory` workbench tabs duplicated DOT, GraphML, CSV, and handoff export scaffolding with diverging `Result<String, String>` vs `Result<String, GuiError>` contracts.

## Decision

1. **Add `oxidize_core::export` (Tier `01_pure`, subrank 0)**:
   - Introduce a strictly headless, GUI-free and `serde_json`-free `export` module in `crates/01_pure/oxidize_core/src/export/` providing `escape_csv_field`, `escape_json_string`, `strip_utf8_bom`, `TabularError`, `BoundedDelimitedReader`, `DelimitedRow`, `split_delimited_line`, `ExportCell`, `ExportTable`, `compute_grid_2d_stride`, `format_tables_csv`, and `format_tables_json`.
   - Keep `crates/01_pure/oxidize_core/Cargo.toml` free of `egui`, `eframe`, `rfd`, `arboard`, `web-sys`, and `serde_json` runtime dependencies, preserving native and `wasm32-unknown-unknown` compatibility.
2. **Expose `oxidize_core::export` unconditionally through `oxidizemath`**:
   - Promote `oxidize_core` from an optional `pure_math`-gated dependency to an unconditional dependency of `crates/04_bindings/oxidizemath/Cargo.toml` and re-export `oxidize_core::export` unconditionally from `oxidizemath`, preserving single-domain feature isolation.
3. **Wire `egui_plot`, `gui_framework`, `oxidize-cli`, `gui_workbench_applied`, and `pure_math`**:
   - Add `oxidize_core` to `crates/04_bindings/egui_plot/Cargo.toml`, re-export `escape_csv_field`, `escape_json_string`, and `strip_utf8_bom` to preserve public paths, and replace private `quote_csv_cell` in `data_table_format.rs`.
   - Implement `From<TabularError> for GuiError` in `gui_framework` and replace `csv_reader.rs` and `framework/export_tables.rs` with thin `pub use` re-exports.
   - Update `apps/oxidize-cli/src/io.rs` to parse CSV via `BoundedDelimitedReader` and sanitize CSV output via `escape_csv_field` with zero GUI dependencies.
   - Replace the five divergent CSV helpers in `gui_workbench_applied` (`actuarial`, `battery_degradation`, `clinical_trials/survival`, `game_theory/glicko2`, `game_theory/markov`) and `escape_csv_label` in `pure_math::graph_theory::interchange::csv` with `oxidize_core::export::escape_csv_field`.
4. **Consolidate `graph_theory` export scaffolding**:
   - Unify DOT, GraphML, CSV, and handoff/download panel scaffolding from `algorithm_visualizer/io_export.rs`, `graph_editor/io_export.rs`, and `network_metrics/io_export.rs` into `apps/gui_workbench_pure_math/src/tabs/graph_theory/io_helpers.rs` using `crate::GuiError`.

## Consequences

- All workspace CSV writers share one canonical CWE-1236 + RFC 4180 sanitizer in Tier `01_pure` `oxidize_core`.
- `oxidize-cli` parses quoted CSV inputs with bounded byte/row/column caps and emits formula-safe CSV output under default features without pulling in any GUI crates.
- Public APIs in `egui_plot::export` and `gui_framework` remain backward-compatible via `pub use` re-exports, and `oxidize_core` / `oxidizemath` API baselines are updated purely additively.
