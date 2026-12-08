# Harden Shadow DOM Focus, State Synchronization, and Modal Inertness

## Status

Accepted

## Context

Keyboard and assistive technology users of the WebAssembly `math_explorer_gui` application encountered five defects in the open Shadow DOM `AccessKit` mirror (`apps/math_explorer_gui/src/web_runner/a11y_dom.rs`, `events.rs`, `text_agent.rs`, and the modal recovery/error overlay bridges):

1. `ShadowDomA11yAdapter::has_focus` only checked `shadow_root.active_element()`, deadlocking `DomPatch::SetFocus` when browser focus started on `#the_canvas_id`, `#canvas_host`, or the hidden IME `<input>`. Meanwhile, host focus listeners only observed `focus` on `#the_canvas_id` instead of `focusin`/`focusout` on `#canvas_host`, and `TextAgent::update_ime` could steal focus away from a focused Shadow DOM `<input>` or `<textarea>`.
2. `upsert_node` unconditionally called `el.append_child(child_el)` on every parent update, blurring focused descendants on `egui` repaints, and did not recreate elements when a node's HTML tag or `input_type` changed.
3. The delegated Shadow DOM `keydown` listener intercepted `Arrow*` and `Page*` on all controls (breaking native text caret movement in `<input type="text">` and `<textarea>`), failed to forward `Enter`, `Space`, `Escape`, `Tab`, and `graphics-document` arrow keys to `egui`, and the `input` listener only handled `HtmlInputElement` (ignoring `HtmlTextAreaElement`).
4. `sync_element_attributes` and `sync_numeric_and_text_value` omitted `.checked`/`.indeterminate` synchronization for checkboxes/radios, `.value` synchronization for text inputs and textareas, and positioned CSS geometry from `ProjectedNode::bounds`.
5. Modal WebGL recovery and fatal error overlays toggled `inert` and `aria-hidden` on `#the_canvas_id` and legacy `#accesskit_dom_overlay`, leaving `#canvas_host` and its shadow `#a11y_tree_root` reachable.

## Decision

1. **Unified focus tracking & IME coordination**:
   - Expanded `ShadowDomA11yAdapter::has_focus` to recognize focus inside `#canvas_host`'s shadow root, on `#the_canvas_id`, on `#canvas_host`, and on the active IME `<input>`.
   - Tracked host focus transitions via `focusin`/`focusout` on `#canvas_host` (ignoring internal transitions within the host, its shadow root, or the IME input), coordinated `Tab` handling with `sync_dom_focus`, and guarded `TextAgent::update_ime` against stealing focus from focused Shadow DOM `<input>`/`<textarea>` controls.
2. **Order-preserving DOM reconciliation**:
   - Replaced unconditional `append_child` with `reconcile_children` using `first_element_child`/`next_element_sibling` and `insert_before` only when a child's parent or sibling index differs, and recreated elements in place only when `tag` or `input_type` changes.
3. **Role-scoped keyboard routing & textarea support**:
   - Extracted delegated Shadow DOM event routing into `apps/math_explorer_gui/src/web_runner/a11y_dom_events.rs`, enabling `"HtmlTextAreaElement"` in `apps/math_explorer_gui/Cargo.toml`.
   - Scoped `Arrow*`/`Page*` Increment/Decrement interception to range/slider/spinbutton controls, forwarded `Enter`, `Space`, `Escape`, `Tab`, and `graphics-document` arrows to `egui`, preserved native caret/text editing in text inputs and textareas, and emitted `ShadowDomEvent::SetTextValue` for both `HtmlInputElement` and `HtmlTextAreaElement`.
4. **Full state, geometry, and modal inertness sync**:
   - Synced `.checked`/`.indeterminate` on checkboxes and radios, guarded `.value` writes to avoid resetting text selection, and projected `ProjectedNode::bounds` as `position: fixed` CSS geometry relative to `#the_canvas_id`.
   - Updated `set_overlay_inert`, `set_canvas_inert`, `wasm_startup.rs`, and `webgl_recovery_ui.js::setCanvasInertForRecovery` to toggle `inert` and `aria-hidden="true"` on `#canvas_host` and shadow `#a11y_tree_root` alongside `#the_canvas_id`.

## Consequences

- Keyboard users can `Tab` seamlessly between `#the_canvas_id` and projected Shadow DOM controls without focus deadlocks or repaint blurs.
- Screen readers receive live `.checked`/`.indeterminate`/`.value` states and matching CSS bounding boxes, while modal WebGL recovery and error overlays reliably isolate `#canvas_host` and `#a11y_tree_root`.
- Existing `#canvas_host` open Shadow DOM encapsulation, `:focus-visible` contrast tokens, and `screen_reader = false` cold-boot behavior remain unchanged.
