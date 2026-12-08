# WebRunner TextAgent Text Deduplication and Finite Repaint Timers

## Status

Accepted

## Context

The custom WebAssembly runner in `apps/math_explorer_gui/src/web_runner/` exhibited two input and scheduling defects:

1. **Duplicate character delivery in WASM text fields**: `TextAgent` attached both `keydown` (forwarding to `events::handle_key_event`) and `input` listeners on its hidden `<input>` element. Because `handle_key_event` emitted `egui::Event::Text` for printable keys without calling `ev.prevent_default()`, the browser also fired `input` and emitted a second `egui::Event::Text`. Conversely, `handle_key_event` called `ev.prevent_default()` on `Space` even for `TextAgent`, preventing the browser from firing `input` for spaces, while the `window` `paste` listener did not prevent default insertion into the hidden `<input>`.
2. **Dropped finite repaint delays**: `RunnerCore::run_frame` only scheduled immediate `requestAnimationFrame` repaints when `viewport_output` contained a zero `repaint_delay`, and `egui_ctx.set_request_repaint_callback` discarded `RequestRepaintInfo.delay`. Features relying on `ctx.request_repaint_after(...)` while idle—such as 300 ms debounced URL synchronization (`share_link.rs`) and 3.0 s export notice dismissal (`export_ui.rs`)—never woke up until the next user input event.

## Decision

1. **Single-source text emission for `TextAgent`**:
   - Added a `from_text_agent: bool` parameter to `events::handle_key_event` (`apps/math_explorer_gui/src/web_runner/events.rs`).
   - When `from_text_agent` is `true` (passed by `TextAgent::bind_ime_key_listeners`), `handle_key_event` skips emitting `egui::Event::Text` and skips `ev.prevent_default()` for `egui::Key::Space`, leaving `TextAgent`'s `input` listener as the sole text emitter while preserving `Tab`, `Backspace`, and `Cmd/Ctrl+K/S/O` prevention.
   - When `from_text_agent` is `false` (canvas listeners), existing `Space` scroll prevention and direct `egui::Event::Text` emission are preserved.
   - Added `ev.prevent_default()` to the `window` `paste` listener when `text/plain` data is handled and guarded `TextAgent`'s `input` listener against `insertFromPaste` events while keeping `compositionend` input clearing.
2. **Finite `request_repaint_after` timers in `RunnerCore`**:
   - Added `timeout_id: Option<i32>`, `timeout_deadline_sec: Option<f64>`, and `core_weak: Weak<RefCell<Option<RunnerCore>>>` to `RunnerCore` (`apps/math_explorer_gui/src/web_runner/mod.rs`).
   - Added `RunnerCore::request_repaint_after` to ignore `Duration::MAX`, delegate zero delays to immediate RAF, clamp large finite delays to `1..=i32::MAX` milliseconds, and replace an existing `window.setTimeout` handle only for a strictly earlier deadline.
   - Updated `RunnerCore::run_frame` to schedule the minimum `repaint_delay` across viewports and updated `REPAINT_HOOK` / `set_request_repaint_callback` to forward `RequestRepaintInfo.delay`.
   - Ensured active timeouts are cancelled via `window.clear_timeout_with_handle` when a frame runs, when an immediate RAF starts, and inside `WebRunner::destroy`.
3. **Browser WASM regression coverage**:
   - Added out-of-line `wasm_bindgen_test` cases in `apps/math_explorer_gui/src/web_runner/tests.rs` covering single printable character delivery, `Space` delivery vs. canvas scroll prevention, IME composition and paste deduplication, and finite `request_repaint_after` scheduling, wakeup, and teardown cleanup.

## Consequences

- Typing printable keys and spaces in WASM text fields emits each character once while preserving IME composition, paste handling, and canvas keyboard shortcuts.
- Idle debounced URL updates and export notice auto-dismissal wake up on schedule in WebAssembly without polling or leaking timers after `WebRunner::destroy`.
- All modified and added source files remain within the 500-line file ceiling and 60-line function ceiling.
