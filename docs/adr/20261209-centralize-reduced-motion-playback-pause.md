# Centralize Edge-Triggered Reduced-Motion Pause in PlaybackTransport

## Status

Accepted

## Context

`math_explorer_gui` publishes the effective reduced-motion flag (`REDUCED_MOTION_ACTIVE_KEY`) into `egui::Context` temporary storage every frame via `publish_input_and_motion_preferences`. However, `PlaybackTransport::show` (`apps/math_explorer_gui/src/framework/playback.rs`) did not observe `is_reduced_motion_active`, leaving 39 of 40 transport-backed simulation tools running continuously when users enabled `MotionPreference::Reduced` or OS `prefers-reduced-motion`. In addition, `MorphogenesisTool` and `OpticsWaveTool` unconditionally sent `SimCommand::Start` on first render via `pending_initial_start`, ignoring the active reduced-motion preference.

## Decision

1. **Centralized rising-edge pause in `PlaybackTransport`**:
   - Added `detect_reduced_motion_edge(ctx, base_id)` in `apps/math_explorer_gui/src/framework/playback_helpers.rs` to compare `is_reduced_motion_active(ctx)` against a per-transport temporary boolean stored under `base_id.with("last_reduced_motion")` and update it every frame.
   - Updated `PlaybackTransport::show` to emit a single `Some(PlaybackAction::Pause)` when reduced motion transitions from `false` to `true` and `self.is_playing && self.can_toggle` holds with no explicit user action.
   - Bypassed `compare_sync::emit_playback_broadcast` for reduced-motion auto-pause actions because every rendered `PlaybackTransport` pane independently observes the shared `egui::Context` flag, while keeping audio pause notifications and polite ARIA announcements intact.
   - Removed the now-redundant per-tool `last_reduced_motion` field and check from `TurbulenceTool`, while preserving existing local guards in non-transport tools (`ChladniWaveTankTool` and `AbelianSandpileStudio`).
2. **Auto-start guards for background worker tools**:
   - Gated `pending_initial_start` in `MorphogenesisTool::show_inside` and `OpticsWaveTool::show_inside` so `pending_initial_start` is consumed on first render while `SimCommand::Start` is only sent when `self.worker.state().is_ready() && !is_reduced_motion_active(&ctx)`.

## Consequences

- All 40 `PlaybackTransport`-backed tools pause automatically on reduced-motion activation without per-tool boilerplate or cross-pane broadcast duplication.
- `MorphogenesisTool` and `OpticsWaveTool` open in `SimWorkerState::Ready` under reduced motion without altering serialized state schemas.
- Explicit user `Play`, `Step`, `StepBack`, and `ScrubTo` actions remain unblocked while reduced motion stays active, satisfying WCAG 2.2 SC 2.2.2.
