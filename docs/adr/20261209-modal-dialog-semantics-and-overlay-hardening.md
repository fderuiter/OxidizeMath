# Modal Dialog AccessKit Semantics and Overlay Host Hardening

## Status

Accepted

## Context

Although `egui_plot::ModalLifecycle` and `ModalAccessKitIsolationPlugin` already isolated background AccessKit nodes and enforced `Tab` focus containment, several dialog and overlay accessibility gaps remained across desktop and WebAssembly targets:

1. `ModalLifecycle` did not emit `egui::accesskit::Role::Dialog`, `set_modal()`, or a non-empty dialog label on the modal container node, and custom-header modals (`CommandPalette`, `StarterGallery`, and `Keyboard Shortcuts`) had no builder API to provide an explicit accessible name.
2. `SimulationFramework::show_starter_gallery_if_open` returned early when `show_starter_gallery` was `false`, skipping the closed-frame `ModalLifecycle::show` pass needed to clear stale `top_modal_layer()` state and restore keyboard focus to the trigger control.
3. The floating `Accessibility & Speech` popover rendered a raw `egui::Area` without a keyboard-focusable Close button, trigger focus restoration, or non-modal `Role::Dialog` metadata, checked unguarded `key_pressed(Key::Escape)`, and executed before global modal overlays in `MathExplorerApp::update`.
4. `show_theory_portal` checked raw `ctx.memory(|m| m.top_modal_layer().is_none())` instead of `egui_plot::active_top_modal_layer(&ctx).is_none()`, exposing it to stale modal layer state on the pass after a `ModalLifecycle` closed.
5. The WebAssembly DOM overlay (`accessibility/dom_overlay.rs`) omitted `Role::Dialog` and `Role::AlertDialog` projection in `map_role_to_html`, diverging from `accessibility/tree_adapter.rs`.

## Decision

1. **ModalLifecycle dialog semantics**:
   - Extended `egui_plot::ModalLifecycle` with `.accessible_name(...)`, resolving the dialog label from `.accessible_name(...)`, then `.title(...)`, then `"Dialog"`, and emitting `Role::Dialog`, `set_modal()`, and `set_label(...)` on the modal container node.
   - Supplied explicit accessible names on the three custom-header modal hosts (`Command Palette`, `Starter Template Gallery`, and `Keyboard Shortcuts`).
2. **Closed-frame starter gallery focus restoration**:
   - Updated `SimulationFramework::show_starter_gallery_if_open` to run closed-frame `ModalLifecycle` cleanup and clear gallery filter state for its `modal_source` ID when closed, matching `render_global_starter_gallery`.
3. **Overlay Escape priority and non-modal popover hardening**:
   - Added a keyboard-focusable `Close` button, trigger focus capture/restoration, non-modal `Role::Dialog` metadata, and guarded `consume_key(Modifiers::NONE, Key::Escape)` dismissal (checking `egui_plot::active_top_modal_layer(ctx).is_none()` and `!egui::Popup::is_any_open(ctx)`) to `render_accessibility_popover`.
   - Moved `render_accessibility_popover` after `render_global_starter_gallery` and `apply_command_palette_selection` in `MathExplorerApp::update`.
   - Updated `show_theory_portal` to check `egui_plot::active_top_modal_layer(&ctx).is_none()`.
4. **WASM DOM overlay dialog parity**:
   - Projected `Role::Dialog | Role::AlertDialog` to `("div", None, Some("dialog"))` in `accessibility/dom_overlay.rs`.

## Consequences

- All ten production modals emit `Role::Dialog`, `is_modal() == true`, and non-empty accessible names in desktop AccessKit and WASM DOM projections.
- Dismissing the pane starter gallery restores keyboard focus to its trigger widget on the next frame.
- Stacked overlays dismiss strictly one layer per Escape press without leaking across modals, popovers, or the Theory Context Portal.
