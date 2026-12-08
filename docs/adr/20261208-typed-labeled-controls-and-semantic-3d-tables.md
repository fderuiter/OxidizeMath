# Typed Labeled Controls, Semantic 3D Tables, and Modal AccessKit Isolation

## Status

Accepted

## Context

Assistive technologies and automated AccessKit audits across `egui_plot` and `math_explorer_gui` surfaced four systemic accessibility gaps:

1. Interactive inputs (`DragValue`, `ComboBox`, `Slider`, `TextEdit`, color pickers, and brush canvases) were frequently rendered without programmatic labels (`.labelled_by` or explicit AccessKit names), leaving focusable controls unnamed.
2. Non-semantic interactive hitboxes—fixed 2D plot axes, panel resize handles, `ScrollArea` bars, and movable HUD overlays—emitted focusable `Role::Unknown` nodes in AccessKit trees.
3. The 3D data table modal (`egui_plot/src/data_table_3d.rs`) rendered tabular cells and series selectors without semantic table/header/row/cell or roving tablist roles, unlike the 2D data table.
4. Opening modal dialogs (`ModalLifecycle`, `ExportModal`, `CommandPalette`, `StarterGallery`) left background AccessKit nodes visible and focusable, and keyboard navigation in `CommandPalette` and `StarterGallery` lacked live announcements or roving tablist focus.

## Decision

1. **Shared typed labeled control builders**:
   - Added `crates/04_bindings/egui_plot/src/a11y_controls.rs` (`labeled_drag_value`, `labeled_combo_box`, `labeled_checkbox`, `labeled_slider`) and `apps/math_explorer_gui/src/accessibility/labeled_controls.rs` (`labeled_bounded_drag_value`, `labeled_combo_box`, `labeled_drag_value`, `labeled_text_edit`, `labeled_color_edit`, `label_focusable_control`, `register_splitter_a11y`, `register_scroll_area_a11y`) that render visible labels and link `.labelled_by` (or set explicit AccessKit labels) in one call.
   - Migrated unnamed controls across `reflective_ui`, `camera`, `framework`, `audio`, `app`, `egui_plot`, and all registered simulation tabs so every focusable control has a non-empty accessible name.
2. **Semantic roles for axes, splitters, scrollbars, and overlays**:
   - 2D plot axes in `egui_plot/src/lib.rs` use `Sense::hover()` when fixed and labeled `Role::Slider` when draggable.
   - Panel resize handles expose `Role::Splitter`; `ScrollArea` containers register `Role::ScrollBar` metadata; volumetric studio HUD overlays set `.movable(false)`.
3. **Semantic 3D data tables**:
   - `egui_plot/src/data_table_3d.rs` reuses the shared table, row, column/row header, cell, roving tablist, and high-contrast (≥ 3.0:1) focus-ring helpers from `egui_plot/src/a11y.rs` and `data_table_a11y.rs`.
4. **Modal AccessKit isolation & keyboard announcements**:
   - `egui_plot/src/modal_lifecycle.rs` and `modal_a11y.rs` track the active modal area and mark background AccessKit nodes hidden (`set_hidden()`) while removing `Action::Focus` whenever any modal is open.
   - `CommandPalette` updates `active_descendant` and emits live status announcements on `ArrowUp`/`ArrowDown` steps; `StarterGallery` exposes a `Role::TabList` with `ArrowLeft`/`ArrowRight` roving selection.

## Consequences

- Every registered tool in `math_explorer_gui` (120/120) now passes an automated AccessKit audit asserting zero unnamed focusable controls and zero focusable `Role::Unknown` nodes.
- Unit tests in `egui_plot` and `math_explorer_gui` guard 3D table roles, focus ring contrast, axis roles, splitter roles, modal background isolation, `CommandPalette` announcements, and `StarterGallery` roving tabs against regressions.
- Solver kernels, preset JSON schemas, and URL encodings remain completely unchanged.
