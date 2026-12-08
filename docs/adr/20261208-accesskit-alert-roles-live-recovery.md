# ADR 20261208: AccessKit Alert Roles and Edge-Triggered Live Recovery Announcements

## Status

Accepted

## Context

Following [ADR 20261208 (Centralize Simulation Recovery)](20261208-centralize-simulation-recovery.md), runtime solver divergence and background worker fault banners in `apps/math_explorer_gui` rendered plain `egui::Ui::label` widgets without AccessKit `Role::Alert` or `Live::Assertive` semantics. When a solver diverged in `SimulationFramework::show_inside`, only `audio::notify_solver_diverged()` fired a polite audio-suspension status notice (even when audio was already muted), and recovery transitions stayed silent to screen readers.

## Decision

1. **Shared AccessKit Alert Helper**:
   - Add `attach_accessible_alert` in `apps/math_explorer_gui/src/accessibility/labeled_controls.rs` (re-exported via `crate::accessibility`) to tag banner alert widgets with `Role::Alert`, `Live::Assertive`, `set_live_atomic()`, `set_label`, and `set_value`.
   - Apply `attach_accessible_alert` in `render_state_guard_banner` (`framework/recovery.rs`) and `render_fault_frame` (`async_sim/ui.rs`) so all centralized and standalone recovery/fault banners expose complete alert semantics while preserving visual layout and WCAG 2.2 AA contrast.
2. **Edge-Triggered Assertive Fault & Polite Recovery Announcements**:
   - Add `framework/recovery_alerts.rs` and `FrameworkRecoveryState::last_announced_fault` (`framework/substates.rs`) to dispatch deduplicated assertive announcements via `announce_live_assertive_status` when `is_diverged` transitions from `false` to `true` or the active `DiagnosticReport` changes, distinguishing background worker faults from numerical divergence.
   - Dispatch polite recovery confirmations via `announce_live_status` after manual `StateGuardAction` button clicks, passive recovery when `is_diverged` clears, and `Reset` / `Reset Parameters` clicks in `async_sim/ui.rs`.
   - Deduplicate standalone `render_fault_frame` assertive alerts in `egui::Context` temp storage keyed by widget ID.
3. **Audio Divergence Coordination**:
   - Update `audio::notify_solver_diverged()` (`audio/mod.rs`) to pass `always_announce = false` to `suspend_with_reason` so polite audio-suspension notices are emitted only when audio was actively playing, avoiding duplication over assertive divergence alerts when audio is already muted.

## Consequences

- **Positive**: Achieves WCAG 2.2 SC 4.1.3 compliance for runtime solver divergence, background worker faults, and recovery transitions across native AccessKit and WebAssembly ARIA live regions without frame spam or hot-path JSON serialization.
- **Neutral**: Public signatures of `render_state_guard_banner`, `render_recovery_banner`, `render_worker_fault_banner`, `render_custom_fault_banner`, and `InteractiveTool` remain backwards-compatible, and existing WCAG 2.2 AA contrast tests remain intact.
