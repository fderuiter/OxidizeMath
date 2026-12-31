# ADR: Harden WASM Runner Pointer Release and Clipboard Handling

## Status

Accepted (2026-12-31)

## Context

Two runtime reliability defects affected `apps/math_explorer_gui/src/web_runner/`:

1. **Stuck pointer drags after off-canvas release or focus loss**:
   `install_pointer_and_wheel_listeners` in `apps/math_explorer_gui/src/web_runner/events.rs` attached `mouseup` and `mousemove` exclusively to the `<canvas>` element. Releasing a drag outside the canvas dropped `mouseup`, and `mouseleave` emitted only `egui::Event::PointerGone`. On `window` `blur` and `#canvas_host` `focusout`, `WebInputState::set_focus(false)` cleared modifiers without releasing held pointer buttons. Because `egui 0.38.1` preserves `PointerState::down` across `PointerGone` and `WindowFocused(false)`, sliders, plots, 3D cameras, and pane splitters remained stuck dragging.

2. **Uncaught clipboard errors and unhandled Promise rejections**:
   `copy_text_to_clipboard` in `apps/math_explorer_gui/src/web_runner/mod.rs` invoked `win.navigator().clipboard().write_text(text)` without checking secure-context or null/undefined availability, and discarded the returned `Promise`. When clipboard access failed inside `requestAnimationFrame`, `reload.js` escalated the thrown error or `unhandledrejection` event into a fatal runtime crash and called `runner.destroy()`.

## Decision

1. **Track pressed mouse buttons and attach global move/release listeners**:
   - Track `pressed_mouse_buttons: [bool; 5]` and `last_pointer_pos: Option<egui::Pos2>` on `WebInputState` in `apps/math_explorer_gui/src/web_runner/input.rs`.
   - Add `any_mouse_button_down`, `record_mouse_button`, `reconcile_mouse_buttons`, and `release_all_mouse_buttons` helpers on `WebInputState`, and invoke `release_all_mouse_buttons()` from `set_focus(false)` using `last_pointer_pos.unwrap_or(egui::Pos2::ZERO)` and `egui::Modifiers::NONE`.
   - Pass `window: &Window` into `install_pointer_and_wheel_listeners` in `apps/math_explorer_gui/src/web_runner/events.rs` and register `mouseup` and `mousemove` on `window` via `ListenerHandle` so `WebRunner::destroy` unsubscribes them cleanly.
   - Ignore `window` `mouseup` events for buttons not tracked as pressed on the canvas; forward `window` `mousemove` when targeting the canvas or while any mouse button is tracked as pressed, reconciling `MouseEvent::buttons()` while keeping active touch drags (`primary_touch_id`) isolated.

2. **Delegate clipboard writes to `plot_workbench::export::copy_text_to_clipboard`**:
   - Replace `copy_text_to_clipboard` in `apps/math_explorer_gui/src/web_runner/mod.rs` with `let _ = plot_workbench::export::copy_text_to_clipboard(text);`, reusing its existing `is_secure_context()`, null/undefined checks, and `spawn_local` `JsFuture` rejection capture without manifest or caller changes.

3. **Add WebAssembly regression tests**:
   - Add `apps/math_explorer_gui/src/web_runner/pointer_clipboard_wasm_tests.rs` with `#[wasm_bindgen_test]` coverage for off-canvas `window` `mouseup`, `window` `blur` mid-drag, `mousemove` `buttons == 0` reconciliation, unpressed `window` `mouseup` ignoring, and null/rejected/resolved `navigator.clipboard.writeText` flows.

## Consequences

- Off-canvas drags, off-window releases, and window focus loss cleanly emit `egui::Event::PointerButton { pressed: false }` without affecting touch drags or normal in-canvas interaction.
- Insecure contexts, missing `navigator.clipboard`, and rejected `writeText` Promises degrade safely with zero `unhandledrejection` escalations to `reload.js`.
- All new `window` listeners are tracked in `ListenerHandle` and removed on `WebRunner::destroy()`.
