# ADR: Handle `Role::DisclosureTriangle` in Focus Guard and Web Accessibility Mappers

## Status

Accepted (2026-12-31)

## Context

Upgrading `egui` to `0.38.1` migrated `is_button_activation_focused` in `apps/gui_framework/src/framework/pane_scope.rs` from `egui::WidgetType` to `egui::Role` and dropped `WidgetType::CollapsingHeader` without adding `egui::Role::DisclosureTriangle`. Because `egui::CollapsingHeader` emits `Role::DisclosureTriangle` with expanded state, three regressions occurred:

1. **Global `Space` playback shortcuts hijacked focused collapsing headers**: `is_button_activation_focused` returned `false` before reaching the click-sense fallback, so `PlaybackTransport::check_keyboard_shortcuts` (`apps/gui_framework/src/framework/playback.rs`) and multi-pane `compare_sync` (`apps/gui_framework/src/app/viewport.rs`) consumed `Space` for Play/Pause while a collapsing header held focus.
2. **Shadow DOM bridge mapped collapsing headers to roleless `<div>` elements**: `map_role_to_dom` in `apps/gui_framework/src/accessibility/tree_adapter.rs` fell through to `dom_map("div", None, None)` for `Role::DisclosureTriangle`, preventing the WASM Shadow DOM bridge (`apps/math_explorer_gui/src/web_runner/a11y_dom_attrs.rs`) from syncing button text content and native `disabled` state.
3. **DOM overlay dropped collapsing headers and lacked `aria-expanded` synchronization**: `map_role_to_html` in `apps/gui_framework/src/accessibility/dom_overlay.rs` returned `None` for `Role::DisclosureTriangle`, and `MirroredControlSpec` did not carry `expanded: Option<bool>`.

## Decision

1. **Guard `Role::DisclosureTriangle` in `is_button_activation_focused`**:
   - Add `egui::Role::DisclosureTriangle` to the `matches!` arm in `apps/gui_framework/src/framework/pane_scope.rs` so `is_pane_activation_shortcut_allowed` blocks global `Space` shortcuts while a collapsing header is focused.

2. **Map `Role::DisclosureTriangle` to `<button>` in `tree_adapter.rs`**:
   - Add `Role::DisclosureTriangle` to the `Role::Button | Role::DefaultButton` arm in `map_role_to_dom` (`apps/gui_framework/src/accessibility/tree_adapter.rs`), enabling automatic `aria-expanded`, `disabled`, and button text synchronization in the WASM Shadow DOM bridge.

3. **Project `Role::DisclosureTriangle` and sync `aria-expanded` in `dom_overlay.rs` and `dom_overlay_wasm.rs`**:
   - Map `Role::DisclosureTriangle` to `("button", None, None)` in `map_role_to_html`.
   - Add `expanded: Option<bool>` to `MirroredControlSpec`, populated from `node.is_expanded()` in `project_node`.
   - Hash `spec.expanded` in `compute_specs_signature` and synchronize `aria-expanded` in `apply_spec_attributes` (`"true"` / `"false"` when `Some`, removing `aria-expanded` when `None`).

4. **Add headless regression tests**:
   - Add regression tests in `apps/gui_framework/src/framework/playback_tests.rs`, `apps/gui_framework/src/accessibility/adapter_tests.rs`, and `apps/gui_framework/src/accessibility_live_and_overlay_tests.rs`.

## Consequences

- Focused collapsing headers block global `Space` playback shortcuts across all workbenches.
- Both web accessibility projections render collapsing headers as accessible `<button>` elements with `aria-expanded` and `disabled` synchronization while omitting `aria-expanded` on regular buttons where `expanded` is `None`.
