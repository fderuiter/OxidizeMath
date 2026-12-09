# Unified Host Default-Forward Keyboard Router and ARIA Projection

## Status

Accepted

## Context

In the WebAssembly `math_explorer_gui` runner (`apps/math_explorer_gui/src/web_runner/`), `ShadowDomA11yAdapter::sync_dom_focus` moves browser focus into projected controls under `#a11y_tree_root` inside `#canvas_host`'s open Shadow DOM. Because `#the_canvas_id` owned the main `keydown`/`keyup` listeners (`events.rs`) while `#a11y_tree_root` owned a narrow allowlist (`handle_shadow_keydown` in `a11y_dom_events.rs`), any keyboard user who focused a Shadow DOM widget lost global shortcuts (`Ctrl+K`, `Ctrl+Shift+G`, `Ctrl+/`, `?`, `Ctrl+Shift+D`, `F6`, `Ctrl+Z`), split-pane sash keys (`Arrow*`, `Home`), tablist arrows (`ArrowLeft`/`ArrowRight`), 2D callout keys (`C`, `E`, `Delete`), 3D camera keys (`W`/`A`/`S`/`D`/`Q`/`E`/`R`/`P`, `1`–`4`), and brush keys (`[`, `]`). Additionally, `AccessKitTreeAdapter` did not map `Role::Application` or project `selected` (`aria-selected`) and `orientation` (`aria-orientation`) onto Shadow DOM elements.

## Decision

1. **Unified `#canvas_host` keyboard router**:
   - Removed the split `#the_canvas_id` (`events.rs`) and `#a11y_tree_root` (`a11y_dom_events.rs`) `keydown`/`keyup` listeners and attached a single `keydown`/`keyup` router on `#canvas_host` alongside `install_host_focus_listeners`.
   - Resolved the originating DOM element via `event.composed_path()` (with `event.target()` fallback) so events from `#the_canvas_id` and `#a11y_tree_root` share one classification path, while keeping `#canvas_host` modal `inert` isolation automatic.
   - Ignored `ev.is_composing()` events and events originating on `TextAgent`'s hidden IME `<input>` so IME composition and `TextAgent` remain untouched.
2. **Default-forward policy with native-control carve-outs**:
   - Preserved `AccessKitActionRequest` (`Increment`/`Decrement`) translation for unmodified `Arrow*`, `PageUp`, and `PageDown` on numeric step controls (`type="range"`, `role="slider"`, `role="spinbutton"`) without emitting duplicate `egui::Event::Key` events.
   - Preserved native browser editing and clipboard/selection shortcuts (`Ctrl/Cmd+C/V/X/A`) on text entry controls (`<textarea>` and text `<input>`), forwarding only `Escape`, plain/Shift `Tab`, `F6`, non-`<textarea>` `Enter`, and app-level `Command`/`Ctrl` shortcuts (`K`, `G`, `/`, `D`, `S`, `O`, `Z`).
   - Forwarded all translated `egui::Key` events by default for `#the_canvas_id` and all non-text Shadow DOM roles, calling `prevent_default()` on conflicting browser defaults (plain/Shift `Tab`, `Space`, non-`<textarea>` `Enter`, non-text `Backspace`, `Arrow*`, `Home`, `End`, `PageUp`, `PageDown`, `F6`, and reserved `Command`/`Ctrl` shortcuts `K`, `S`, `O`, `/`, `Shift+G`, `Shift+D`).
   - Emitted `egui::Event::Text` only for printable keys originating on `#the_canvas_id`.
3. **ARIA role and attribute projection**:
   - Mapped `Role::Application` to `role="application"` in `map_role_to_dom`, projected `selected` and `orientation` into `ProjectedNode`, and wrote `aria-selected` and `aria-orientation` in `sync_element_attributes`.

## Consequences

- Global shortcuts, sash resizing, tablist roving focus, 2D callouts, 3D camera controls, and spatial brush keys work identically regardless of whether focus is on `#the_canvas_id` or a Shadow DOM control.
- Native text entry, IME composition, clipboard shortcuts, and range slider stepping remain free of duplicate text or key events.
- Keyboard-pad (`Role::Application`), tab (`aria-selected`), and splitter/tablist (`aria-orientation`) semantics are exposed accurately in the Shadow DOM.
