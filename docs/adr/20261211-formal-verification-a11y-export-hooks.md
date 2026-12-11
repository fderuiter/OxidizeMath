# ADR 20261211: Register Accessible Canvas and Cold-Path Export Hooks on FormalVerificationTool

## Status

Accepted (2026-12-11)

## Context

`FormalVerificationTool` in `apps/gui_workbench_ai/src/tabs/computer_science/formal_verification.rs` renders a custom implication graph canvas in `formal_verification/canvas.rs` and exposes `ExportCapabilities::plot()` by default. Prior to this change:

- The implication graph canvas did not request keyboard focus on click and omitted `outcome.meta_badge` from its live AccessKit summary.
- `FormalVerificationTool::capabilities` omitted `exporter: Some(self)` and did not implement `ToolExporter`, relying on frame-path `egui_plot::append_last_plot_*` calls rather than cold-path `&self` export hooks (`export_plot_primitives`, `export_tables`, `export_datasets`). As a result, cold-path exports invoked before `show_inside` or immediately after `try_load_state` could not reflect current solver state or emit structured `ExportTable` rows for CSV/JSON.

## Decision

1. **Accessible Implication Graph Canvas (`formal_verification/canvas.rs`)**:
   - Allocate the implication graph with `egui::Sense::click().union(egui::Sense::focusable_noninteractive())` and call `response.request_focus()` on click, keeping `Tab` and `Escape` unlocked.
   - Register `CanvasSemanticRole::GraphicsDocument` with label `"Formal Verification Implication Graph"` and a live summary combining `outcome.status_banner` and `outcome.meta_badge`, and paint the focus ring via `paint_canvas_focus_ring`.
   - Remove per-frame `egui_plot::append_last_plot_*` allocations from `paint_implication_nodes`.
2. **Read-Only Evaluation and `ToolExporter` (`formal_verification.rs`, `formal_verification_impls.rs`)**:
   - Factor SAT, SMT, and temporal evaluators into scratch-parameterized helpers so `show_inside` continues reusing `self.scratch` while `evaluate_readonly(&self)` supports cold-path `&self` exports across all four `VerificationMode` variants.
   - Expose `exporter: Some(self)` in `InteractiveTool::capabilities` and implement `ToolExporter::export_plot_primitives` (finite `Polyline` edges and `Points` nodes), `export_tables` (structured assignment rows with an empty-CNF fallback), and `export_datasets` (finite 2D node coordinates).
3. **Regression Tests (`tabs/computer_science/tests.rs`)**:
   - Add tests verifying AccessKit `GraphicsDocument` registration, `Key::Tab` reachability, and cold-path plus deferred-modal PNG, SVG, CSV, and JSON exports across all four `VerificationMode` values and unparseable/empty CNF input.

## Consequences

- `FormalVerificationTool` remains within the 500-line per-file ceiling and existing `gui_tool` opt-out function cap without raising any verification caps.
- Existing solver logic, two-column visual layout, state serialization (`save_state` / `try_load_state`), and all other registered tools remain unchanged.
