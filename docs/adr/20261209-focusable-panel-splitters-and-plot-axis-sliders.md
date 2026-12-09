# ADR 20261209: Direct Focusable Panel Splitters and 2D Plot Axis Sliders

- **Status**: Accepted
- **Date**: 2026-12-09

## Context

Keyboard and assistive-technology users could not resize side panels, bottom panels, or individual 2D plot axes without holding and dragging a pointer:
- `PaneSidePanel`, `Issues & Diagnostics`, the parameter atlas bottom panel, the twin divergence bottom panel, and six tab-specific resizable panels delegated resizing to drag-only `egui` handles (`Sense::drag()`), calling `register_panel_resize_splitter` only to attach static AccessKit metadata.
- `egui_plot` allocated interactive X and Y axis strips with `Sense::drag()`, exposing `Role::Slider` without keyboard focus, focus indicators, numeric bounds, AccessKit value actions, or single-pointer zoom controls.

## Decision

1. **Shared Focusable Panel Splitter (`apps/math_explorer_gui/src/framework/panel_splitter.rs`)**:
   - Modeled on `app/viewport/sash.rs`, provides a single focusable `Role::Splitter` (`Sense::click_and_drag()`) with high-contrast focus ring, Arrow (24 px coarse) / Shift+Arrow (4 px fine) / Home / Enter resize & reset, AccessKit `Increment`/`Decrement`/`SetValue`, live-region pixel announcements, modal-open keyboard guards, `FocusDirection::None` clearing on arrows, and `24x24` px single-pointer decrease/increase nudge buttons when focused or hovered.
   - Persists resized dimensions into `egui::containers::panel::PanelState` while disabling internal `egui` `.resizable(true)` handles to prevent duplicate `Role::Splitter` nodes.
2. **Shared `PaneBottomPanel` Wrapper (`apps/math_explorer_gui/src/framework/bottom_panel.rs`) & Panel Migrations**:
   - Integrated the shared splitter into `PaneSidePanel` (preserving the 35% `MAX_PANE_SIDE_PANEL_WIDTH_RATIO` cap) and `PaneBottomPanel`, migrating `Issues & Diagnostics`, `atlas_host`, `divergence_plot`, and all six tab-specific resizable panels.
   - Kept `tabs/morphogenesis/minimap.rs` out of scope because keyboard-accessible parameter sliders already exist directly above it.
3. **Focusable 2D Plot Axis Sliders (`crates/04_bindings/egui_plot/src/a11y_controls.rs` & `lib.rs`)**:
   - Upgraded `allocate_plot_axis_response` to `Sense::click_and_drag()` with a high-contrast focus ring.
   - Published bounded log2 zoom index metadata (`numeric_value`, `min_numeric_value`, `max_numeric_value`, `numeric_value_step`) and `Increment`/`Decrement`/`SetValue` actions on interactive X and Y axis `Role::Slider` nodes.
   - Added keyboard zoom (`+`, `=`, `-`, Arrow keys, `Home`), AccessKit action handling, and `24x24` px single-pointer axis zoom buttons while respecting `data_aspect`, `linked_axes` (via `apply_aspect_and_sync_linked`), modal guards, and existing pointer-drag axis zooming.

## Consequences

- Every resizable workbench panel and interactive 2D plot axis is operable by keyboard, single-pointer click, pointer drag, and AccessKit assistive technology with zero duplicate `Role::Splitter` nodes.
- Headless accessibility tests in `egui_plot` and `math_explorer_gui` verify keyboard resizing, AccessKit actions, single-pointer controls, modal guards, `data_aspect` locking, and `linked_axes` synchronization.
