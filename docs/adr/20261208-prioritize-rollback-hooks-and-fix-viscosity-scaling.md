# ADR 20261208: Prioritize Domain Rollback Hooks and Fix Viscosity Scaling

## Status

Accepted

## Context

Clicking **Auto-scale Step Size (dt)** in the `SimulationFramework` divergence banner exhibited four defects across `math_explorer_gui`:

1. **Domain Hook Bypass**: `rollback_auto_scale_step_size` in `apps/math_explorer_gui/src/framework/state_guard/rollback.rs` executed generic JSON mutation (`auto_scale_state_json`) before `InteractiveTool::apply_runtime_recovery(RecoveryAction::AutoScaleStepSize)`, bypassing domain invariants such as `OdeSolverTool` clamping `total_time` to `MAX_ODE_STEPS`, `CeraTool` clearing persisted model state, and `MorphogenesisTool` preserving `viscosity`.
2. **Unsafe Viscosity & Level Scaling**: `auto_scale_state_json` in `apps/math_explorer_gui/src/framework/recovery.rs` included `"viscosity"` and `"num_levels"` (diverging from `STEP_KEYS` in `apps/math_explorer_gui/src/framework/clamp.rs`), inspected only top-level JSON keys, and lacked a positive numeric floor.
3. **LBM Singularity Hazard**: `UnifiedSimTool::handle_recovery_action` in `apps/math_explorer_gui/src/async_sim/unified/controls.rs` halved `"viscosity"` down to `0.00333` when `"dt"` was absent, driving Lattice Boltzmann BGK relaxation time $\tau = 3\nu + 0.5$ toward the $\tau = 0.5$ numerical singularity, and `UnifiedSimTool::apply_runtime_recovery` unconditionally returned `true` even when no parameter was adjusted.
4. **Misleading Fallback Telemetry**: `rollback_auto_scale_step_size` unconditionally logged step-size halving even when falling back to an unscaled snapshot or baseline restoration.

## Decision

1. **Restore Snapshot and Run Domain Hooks First (`apps/math_explorer_gui/src/framework/state_guard/rollback.rs`)**:
   - In `rollback_auto_scale_step_size`, restore the pre-divergence snapshot state when present and invoke `tool.apply_runtime_recovery(RecoveryAction::AutoScaleStepSize)` before attempting generic JSON step-size scaling.
   - Emit outcome-specific telemetry details distinguishing domain-hook recovery, JSON step-size halving, unscaled snapshot restoration, and baseline fallback restoration.
2. **Align Generic JSON Step Scaling with `clamp.rs` (`apps/math_explorer_gui/src/framework/clamp.rs`, `recovery.rs`)**:
   - Share `STEP_KEYS` and `UI_ONLY_KEYS` from `framework::clamp` with `auto_scale_state_json`, removing `"viscosity"`, `"num_levels"`, and `"h"`.
   - Traverse nested JSON objects and arrays iteratively with a bounded visit limit (`MAX_VISITS = 4096`), skip `UI_ONLY_KEYS` subtrees, and enforce a positive numeric floor (`1e-6`).
3. **Stabilize Fluid Solvers Without Halving Viscosity (`apps/math_explorer_gui/src/async_sim/unified/recovery.rs`, `controls.rs`, `tool.rs`)**:
   - Remove the viscosity-halving branch from `UnifiedSimTool::handle_recovery_action`.
   - When a `UnifiedModel` lacks `"dt"`, stabilize by raising `"viscosity"` within its `ParameterConstraint` range or reducing `"inlet_velocity"` within its `ParameterConstraint` range, and return `false` from `UnifiedSimTool::apply_runtime_recovery` when no parameter was adjusted.
   - Preserve existing `InteractiveTool` and `UnifiedModel` trait signatures, divergence banner layout/labels, and `Step Back` / `Clamp Instability Parameters` / `Reset All Parameters` semantics.

## Consequences

- **Positive**: Fluid solvers (`LbmUnified`, `MorphogenesisTool`) never halve kinematic viscosity during divergence recovery; `LbmUnified` moves $\tau$ away from $0.5$.
- **Positive**: Domain tools with custom `apply_runtime_recovery` hooks (`MorphogenesisTool`, `OdeSolverTool`, `CeraTool`, etc.) consistently enforce their invariants during rollback, while tools without hooks safely halve nested step keys and log exact fallback telemetry.
- **Trade-offs**: Tools that previously relied on generic JSON halving of `"num_levels"` or `"viscosity"` must implement `apply_runtime_recovery` if they want custom parameter scaling.
