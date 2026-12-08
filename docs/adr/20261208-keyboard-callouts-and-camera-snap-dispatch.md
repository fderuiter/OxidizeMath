# Keyboard Callout Operability and Unified 3D Camera Snap Dispatch

## Status

Accepted

## Context

Two keyboard accessibility and command-dispatch gaps remained across `egui_plot` and `math_explorer_gui`:

1. **Pointer-only 2D plot callouts**: Pinning critical points (`poi_interaction::try_pin_clicked_poi`), editing saved callouts (`Plot::show` click handler), and adding, deleting, or clearing callouts (`response.context_menu`) all required pointer interaction. In addition, `render_active_poi` hid the pin hint whenever a critical point was keyboard-focused.
2. **Dropped 3D camera snap commands**: `Camera3D::register_camera_commands` registered `"Snap to X-Axis View"`, `"Snap to Y-Axis View"`, `"Snap to Z-Axis View"`, and `"Snap to Isometric View"` in `CMD_REGISTRY`, but `Camera3D::apply_dispatched_camera_commands` maintained a separate `if/else if` chain that never consumed those four commands.

## Decision

1. **Pointer-independent POI pinning and keyboard pin hints**:
   - Extracted `poi_interaction::pin_poi_by_index` in `crates/04_bindings/egui_plot/src/poi_interaction.rs` to pin a critical point by index into `PlotMemory::callouts` without duplicating existing callouts and emit a polite live announcement (`"Pinned callout: ..."`). `try_pin_clicked_poi` now delegates to `pin_poi_by_index`.
   - Updated `a11y::show_critical_point_tooltip` and `poi_interaction::render_active_poi` to display `"Press Enter to pin callout"` during keyboard focus while retaining `"Click marker to pin callout"` for pointer hover.
2. **Keyboard and Command Palette 2D callout workflows**:
   - Added `CommandRegistryData::register_callout_commands` and modifier-safe checking helpers in `crates/04_bindings/egui_plot/src/commands.rs` under `"Plot Accessibility"`, gated on `allow_2d_analysis`.
   - Added `crates/04_bindings/egui_plot/src/callout_interaction.rs` to handle `Pin Critical Point` (`Enter`), `Add Callout` (`C`), `Next Callout` / `Previous Callout` (`Alt+ArrowDown` / `Alt+ArrowUp`), `Edit Callout` (`E`), `Delete Callout` (`Delete`), and `Clear All Callouts` (`Shift+Delete`).
   - Added `AccessState::focused_callout` to track the keyboard-selected callout, paint a WCAG focus ring around its badge, and default `Add Callout` target coordinates in priority order: focused critical point, focused dataset point, last context click position, then viewport center.
   - Emitted polite screen-reader status messages via `emit_plot_live_message` for all callout additions, updates, deletions, clears, and cycling transitions while preserving `ModalLifecycle` focus restoration.
3. **Single-table 3D camera command registration and dispatch**:
   - Replaced the duplicated command lists in `apps/math_explorer_gui/src/camera/commands.rs` with a single `CAMERA_COMMANDS` table driving both `register_camera_commands` and `apply_dispatched_camera_commands`, wiring all four `"Snap to ..."` commands directly to `Camera3D::snap_to_yz`, `snap_to_xz`, `snap_to_xy`, and `snap_to_iso`.

## Consequences

- Keyboard users can complete critical point pinning and full 2D callout lifecycle workflows (add, cycle, edit, delete, clear) from focused-plot shortcuts or the Command Palette with live screen-reader feedback.
- Registration and dispatch for `"Camera 3D"` commands share one source of truth, eliminating future command drift; unit tests verify that every registered `"Camera 3D"` command is consumed by `apply_dispatched_camera_commands`.
- Direct `Num1` through `Num4` camera keys, 3D plot `allow_2d_analysis` opt-out behavior, and callout visual styling remain unchanged.
