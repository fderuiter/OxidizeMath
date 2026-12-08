# ADR 20261208: Enforce 24x24px Desktop Pointer Targets (WCAG 2.2 SC 2.5.8)

## Status

Accepted

## Context

Desktop interactive controls across `apps/math_explorer_gui` and `crates/04_bindings/egui_plot` previously rendered between 6px and 22px in `InputMode::Mouse`, violating WCAG 2.2 SC 2.5.8 (Target Size — Minimum: 24x24 CSS pixels). Specifically:

1. `ThemeMode::apply_to_context` did not set root `Style::spacing` floors for `interact_size`, `button_padding`, or `menu_spacing`.
2. `InputMode::Mouse` helpers in `playback_helpers.rs`, `history_ui.rs`, and `counterfactual/ui.rs` fell back to `Vec2::ZERO` or sub-24px widths while only enforcing 44x44px in `InputMode::Touch`.
3. Interactive `.small()` and `.small_button(...)` controls across framework chrome, `AnimatedSlider` popovers, `PaneSidePanel` toggles, multi-pane headers, and `egui_plot` overlays/export controls rendered at 14–18px height.
4. Multi-pane split sashes allocated 6.0px divider bars without a 24x24px interactive grip target, and `egui_plot` `DataTable` rows and virtualized series selector rows rendered at 22px and 18px respectively.

## Decision

1. **Root Theme Spacing (`apps/math_explorer_gui/src/app/theme.rs`)**:
   - Configure `Style::spacing` inside `ThemeMode::apply_to_context` across all themes (`Dark`, `Light`, `HighContrast`) with `interact_size >= 40.0x24.0`, `button_padding = 6.0x4.0`, and `menu_spacing = 4.0`.
   - Enforce `24.0x24.0` minimum size on domain bar buttons (`domain_bar.rs`) so short labels like `"AI"` meet width bounds.

2. **InputMode Floors & Small-Button Upgrades**:
   - Update `playback_helpers.rs`, `history_ui.rs`, and `counterfactual/ui.rs` to enforce a `24.0x24.0` floor in `InputMode::Mouse` while preserving `44.0x44.0` in `InputMode::Touch`.
   - Replace all interactive `.small()` and `.small_button(...)` controls across `apps/math_explorer_gui` and `crates/04_bindings/egui_plot` with `24.0x24.0` minimum hit bounds.
   - Adjust narrow-pane width guards in `reflective_ui/slider/mod.rs` and `framework/side_panel.rs` so wider 24px icon buttons never clip slider tracks.

3. **Multi-Pane Headers & Dual/Quad Split Sashes**:
   - Raise multi-pane `HEADER_HEIGHT` from `28.0` to `32.0` in `viewport.rs` and enforce `24.0x24.0` action targets in `pane_chrome.rs`.
   - Keep visual divider tracks at `6.0px` outside non-overlapping `24.0x24.0px` rounded pill grip handles in `sash.rs` and `quad_sash.rs`, exposing `24.0x24.0px` `AccessKit` `Role::Splitter` bounds while preserving pointer dragging along the full divider tracks.

4. **`egui_plot` Table, Series Selector & Overlays**:
   - Raise `data_table::ROW_H` to `24.0`, virtualized series combo rows and arrows to `24.0x24.0`, and overlay menu buttons/checkboxes to `24.0x24.0` without changing public `egui_plot` signatures.

5. **Automated AccessKit Regression Tests**:
   - Add headless `ctx.enable_accesskit()` bounding-box and zero-overlap tests in `apps/math_explorer_gui/src/app/tests_pointer_targets.rs` and `crates/04_bindings/egui_plot/src/pointer_target_tests.rs` across `Dark`, `Light`, and `HighContrast` themes.

## Consequences

- Interactive pointer controls across native desktop and WebAssembly builds meet WCAG 2.2 SC 2.5.8 (`>= 24.0x24.0px`) in `InputMode::Mouse` while retaining `44.0x44.0px` touch targets in `InputMode::Touch`.
- Existing public API signatures in `egui_plot` and zero-allocation invariants inside `#[verified]` solver loops remain unchanged.
