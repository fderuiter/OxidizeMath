# ADR 20261216: Decouple Headless `PlaybackTransport` Polling via `PaneSidePanel` Collapsed Hook

## Status

Accepted (2026-12-16)

## Context

`PaneSidePanel::show_inside` previously skipped its `add_contents` closure whenever the side panel was collapsed to its 28.0 px rail. Because 36 of 40 GUI workbenches (37 call sites across `gui_framework`, `gui_workbench_ai`, `gui_workbench_pure_math`, `gui_workbench_biology`, and `gui_workbench_physics`) invoked `PlaybackTransport::show` inside `PaneSidePanel::show_inside`, collapsing a side panel silently disabled keyboard shortcuts (`Space`, `,`, `.`, `[`), Command Palette playback dispatches, Compare-Sync broadcasts, and frame-1 `MotionPreference::Reduced` auto-pause. In addition, `PlaybackTransport` derived its persistent state key from `ui.make_persistent_id(self.id_salt)`, which could change across expanded and collapsed UI subtrees and cause spurious reduced-motion re-pauses when toggling panel state.

## Decision

1. **Add `PaneSidePanel::show_inside_with_collapsed` (`apps/gui_framework/src/framework/side_panel.rs`)**:
   - Introduce `show_inside_with_collapsed` accepting both an expanded `add_contents` closure and a collapsed `on_collapsed` closure, while keeping `show_inside` as a backward-compatible wrapper passing a no-op collapsed closure.
   - Preserve `COLLAPSED_RAIL_WIDTH = 28.0` and `PaneSidePanelRecord` metrics (`scroll_viewport_height == 0.0` when collapsed) without rendering visible transport controls in the collapsed rail.
   - Scope `CURRENT_PANE_SIDE_PANEL_ID` around both expanded and collapsed closures via `with_current_side_panel_id` so nested `PlaybackTransport` instances derive a bit-identical `base_id` across expand/collapse transitions.
2. **Add `PlaybackTransport::poll_headless` (`apps/gui_framework/src/framework/playback.rs`, `playback_helpers.rs`)**:
   - Extract the shared non-rendering frame tail (`finish_frame`) covering reduced-motion edge detection, shortcut metadata registration, keyboard/Command Palette/Compare-Sync resolution, reduced-motion auto-pause, audio pause notification, ARIA announcements, and repaint scheduling.
   - Anchor `PlaybackTransport::stable_base_id` to `panel_id.with(self.id_salt)` whenever inside a `PaneSidePanel`, falling back to `ui.make_persistent_id(self.id_salt)` outside `PaneSidePanel` for backward compatibility.
   - Expose `poll_headless(self, ui: &mut egui::Ui) -> Option<PlaybackAction>` so collapsed panels execute identical transport polling without allocating buttons or timeline scrubbers.
3. **Roll out headless collapsed polling across all 36 affected workbenches (37 call sites)**:
   - Wire `UnifiedSimTool::draw_left_panel` (`apps/gui_framework/src/async_sim/unified/controls.rs`) covering `LbmUnified` and `HodgkinHuxleyUnified`.
   - Wire all 34 standalone workbenches across `gui_workbench_ai` (5), `gui_workbench_pure_math` (7), `gui_workbench_biology` (6), and `gui_workbench_physics` (16, including dual-mode MRI and Ising where only the active mode polls once per frame).
   - Leave the 4 workbenches whose `PlaybackTransport` lives outside `PaneSidePanel` (`replicator`, `fractran_machine`, `sir/counterfactual`, `network_propagation`) unchanged and source-compatible.
4. **Add regression coverage**:
   - Add `apps/gui_framework/src/framework/playback_collapsed_tests.rs` verifying collapsed `Space`, `.`, `,`, `[`, Command Palette dispatches, Compare-Sync broadcasts, 28.0 px rail width preservation, and expand/collapse toggling under reduced motion without spurious re-pauses.
   - Add `apps/gui_workbench_physics/src/tabs/fluid_dynamics/turbulence_tests.rs` verifying `TurbulenceTool::default()` auto-pauses on frame 1 when reduced motion is active and its side panel starts collapsed.

## Consequences

- Collapsing any workbench `PaneSidePanel` preserves keyboard transport shortcuts, Command Palette dispatches, Compare-Sync broadcasts, and frame-1 reduced-motion auto-pause without altering collapsed rail geometry or `PaneSidePanelRecord` telemetry.
- Expanded and collapsed `PlaybackTransport` calls share one stable `egui::Id` anchored to the enclosing `PaneSidePanel`, preventing duplicate reduced-motion pause triggers on panel toggle.
- Existing `PaneSidePanel::show_inside` and standalone `PlaybackTransport::show` call sites remain source- and behavior-compatible.
