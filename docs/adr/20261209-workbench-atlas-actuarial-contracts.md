# Complete Workbench Atlas, Actuarial I/O, and Inventory Regression Contracts

## Status

Accepted

## Context

Three registered GUI workbenches had incomplete `InteractiveTool` contract implementations:

1. `DerivativesRoughVolTool` and `YieldMicrostructureTool` omitted `active_atlas_coords` and `atlas_context_signature`. Because `InteractiveTool` defaults those hooks to `(0.0, 0.0)` and `state_revision()`, their 2D parameter atlas crosshairs remained pinned to the origin and every click teleport invalidated and recomputed the cached heatmap.
2. `ActuarialWorkbenchTool` gated `parse_loss_triangle_payload` and `MAX_IMPORT_BYTES` behind `#[cfg(test)]`, omitted a UI import button in `Audit Export & Triangle I/O`, skipped `state_bounds().validate_json` in `try_load_state`, omitted `observables()` and `StarterPresetMetadata`, and left its four `egui_plot::Plot` canvases without AccessKit semantic labels.
3. No `inventory`-driven contract tests guarded atlas coordinate updates, context-signature invariance across axis teleports, or pre-deserialization JSON byte-size bounds across all registered tools.

## Decision

1. **Finance 2D atlas hooks**:
   - Implemented `active_atlas_coords` and `atlas_context_signature` on `DerivativesRoughVolTool` returning `(self.hurst, self.vol_of_vol)` and hashing only `RoughVolSkewCartographer`'s non-axis context (`spot`, `rate`, `expiry`, `base_vol`, `rho`, `seed`).
   - Implemented `active_atlas_coords` and `atlas_context_signature` on `YieldMicrostructureTool` returning `(self.hawkes_alpha, self.risk_aversion)` and hashing only `YieldMicrostructureCartographer`'s non-axis context (`hawkes_mu`, `hawkes_beta`, `mid_vol`, `arrival_kappa`, `horizon.min(10.0)`, `seed`).
2. **Actuarial workbench completion**:
   - Ungated `MAX_IMPORT_BYTES` and `parse_loss_triangle_payload` for production builds and wired a non-blocking `Import Triangle` button in `show_io_controls` via `web_io::spawn_open_file_dialog` and per-frame channel polling.
   - Enforced `self.state_bounds().validate_json(state_json)?;` at the start of `ActuarialWorkbenchTool::try_load_state` while preserving `ActuarialState`'s `#[serde(deny_unknown_fields)]` schema.
   - Implemented `ActuarialWorkbenchTool::observables`, registered a `StarterPresetMetadata` entry (`actuarial_sult_solvency_starter`), and attached `register_canvas_accessibility` (`CanvasSemanticRole::GraphicsDocument`) + focus rings to all four actuarial plots (`act_life_plot`, `act_ruin_plot`, `act_reserving_plot`, `act_evt_plot`).
3. **Inventory-driven regression tests**:
   - Added `apps/math_explorer_gui/src/framework/workbench_contract_tests.rs` verifying across all `inventory::iter::<ToolMetadata>` entries that atlas tools update `active_atlas_coords` and preserve `atlas_context_signature` on teleport, and that all stateful tools reject oversized JSON in `try_load_state`.

## Consequences

- Both finance 2D atlases render live crosshairs, preserve cached heatmaps across axis teleports, and invalidate automatically when non-axis context parameters change.
- Actuarial users can import CSV/JSON loss triangles up to 2 MiB non-blockingly on native and WebAssembly builds, launch from the Starter Gallery, read scalar observables, and navigate all four plots with screen readers.
- CI contract tests now catch missing atlas hooks or missing JSON state bounds on any newly registered tool.
