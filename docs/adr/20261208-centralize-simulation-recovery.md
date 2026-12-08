# ADR 20261208: Centralize Simulation Recovery in SimulationFramework and SimulationController

## Status

Accepted

## Context

Following [ADR 0008](0008-finite-state-guard-solver-divergence.md) and [ADR 0012](0012-background-simulation-worker-offload.md), solver divergence detection, recovery banners, and worker recovery logic had been implemented inconsistently across individual interactive GUI tools in `apps/math_explorer_gui`:

- Twenty `InteractiveTool` implementations coupled runtime solver or worker fault flags into `has_finite_parameters()`, conflating invalid user parameter bounds with runtime numerical divergence.
- Multiple tools rendered their own in-tool fault or recovery banners alongside `SimulationFramework`'s top `StateGuard` banner, causing stacked duplicate banners during divergence.
- `SimulationFramework::show_inside` did not re-inspect runtime state on diverged frames, leaving `is_diverged` and `diagnostic_report` latched even after valid in-tool edits, stale `last_valid_snapshot` entries on subsequent `Step Back` rollbacks, and paused `GoalChallengeMetadata` predicates, audio sonification, and `.wav` export.
- Background worker tools dispatched parameter and sync commands directly to `SimWorkerState::Faulted` or `Terminated` workers without resetting or respawning them first.
- `VolumetricFieldStudioTool` retained stale `engine.diverged` state across non-playback formula edits and lacked a `Reset Field` control in `CustomImplicit` and `CustomImplicitAst` modes, while `LeniaTool::reseed_current_genome` did not clear `self.diagnostic`.

## Decision

1. **Framework Recovery Hooks & Frame-Loop Re-Inspection**:
   - Add `runtime_divergence_status(&self) -> Option<DiagnosticReport>` and `apply_runtime_recovery(&mut self, _action: RecoveryAction) -> bool` default methods on `InteractiveTool` in `apps/math_explorer_gui/src/framework/mod.rs`.
   - Update `SimulationFramework::inspect_runtime_state` (`framework/state_guard.rs`) to check `runtime_divergence_status()` without JSON serialization, clear `is_diverged` and `diagnostic_report` when parameters, runtime state, and plot datasets become finite, and immediately refresh `last_valid_snapshot` upon recovery.
   - Update `SimulationFramework::show_inside` (`framework/ui.rs`) to re-run `inspect_runtime_state()` during diverged frames so challenge predicate evaluation, audio sonification (`framework/audio_sync.rs`), and `.wav` export resume immediately upon recovery.
   - Wire `apply_runtime_recovery` and `runtime_divergence_status` verification into `StateGuard` rollback actions (`framework/state_guard/rollback.rs`).
2. **Decouple `has_finite_parameters` & Single Banner Ownership**:
   - Restrict `has_finite_parameters()` strictly to input parameter bounds across all 20 previously coupled tools and move runtime fault reporting/recovery into `runtime_divergence_status()` and `apply_runtime_recovery()`.
   - Remove duplicate in-tool recovery/fault banners across all banner-stacking tools so `SimulationFramework` owns the single top recovery banner (preserving public banner utilities and WCAG 2.2 AA contrast tests).
3. **`SimulationController::sync_or_recover` & Worker Tool Routing**:
   - Add `SimulationController::sync_or_recover` (`async_sim/mod.rs`) to reset or respawn `Faulted` or `Terminated` workers before dispatching parameter/sync commands, and route edits through it in `UnifiedSimTool`, `MorphogenesisTool`, `OpticsWaveTool`, `MriKSpaceTool`, `QTableInspectorTool`, and `RewardPlotsTool`.
4. **`VolumetricFieldStudioTool` & `LeniaTool` Recovery**:
   - Clear `engine.diverged` and `diagnostic_report` before non-playback edits/resets in `VolumetricEngine::step_and_extract_zero_alloc` (preserving zero heap allocations) and `VolumetricFieldStudioTool::run_step_internal`, and expose a `Reset Field` button in `CustomImplicit` and `CustomImplicitAst` modes.
   - Clear `self.diagnostic = None` inside `LeniaTool::reseed_current_genome`.

## Consequences

- **Positive**: Users experience a single consistent top recovery banner across all interactive tools, immediate same-frame recovery after valid in-tool edits, fresh `Step Back` snapshots after recovery, automatic worker recovery on edits, and immediate resumption of challenge evaluation and sonification.
- **Neutral**: Public mathematical solver APIs and `Verification_Certificate.json` schemas remain unchanged; existing public banner helpers and their WCAG 2.2 AA contrast tests are preserved.
