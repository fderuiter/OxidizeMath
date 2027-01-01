# ADR: Add RAII Drop Guards, Transactional Startup Rollback, and Zoomed IME Placement in `web_runner`

## Status

Accepted (2027-01-01)

## Context

Two reliability and UX defects affected `apps/math_explorer_gui/src/web_runner/`:

1. **Resource and closure leaks on partial startup or WebGL recovery failure**:
   - `ListenerHandle` and `ResizeHandle` in `apps/math_explorer_gui/src/web_runner/events.rs` exposed only consuming `unsubscribe(self)` and `disconnect(self)` methods without `Drop`. Dropping them on early `?` returns freed the Rust `wasm_bindgen::Closure` while leaving DOM listeners and `ResizeObserver` callbacks active in JavaScript, causing closure traps on subsequent browser events.
   - `WebGlPainter` (`painter.rs`), `TextAgent` (`text_agent.rs`), and `ShadowDomA11yAdapter` (`a11y_dom.rs`) lacked `Drop` implementations, and `TextAgent::attach` mounted the hidden `<input>` before fallible `bind_ime_listeners`.
   - `WebRunner::start` (`mod.rs`) committed `REPAINT_HOOK`, `self.core`, and `self.resize` before fallible `install_dom_listeners`, leaving partial runner state and leaked local handles when initialization failed.

2. **Unscaled hidden IME `<input>` coordinates under UI zoom**:
   - `TextAgent::update_ime` (`text_agent.rs`) added raw `egui` logical `cursor_rect` coordinates directly to `canvas.get_bounding_client_rect()` CSS pixels without applying `egui_ctx.zoom_factor()`, diverging from `ShadowDomA11yAdapter::upsert_node` scaling.

## Decision

1. **Implement panic-free, idempotent RAII `Drop` guards**:
   - Implement `Drop` for `ListenerHandle` and `ResizeHandle` in `events.rs`, keeping `unsubscribe` and `disconnect` as thin wrappers around `drop`.
   - Add an idempotent `destroyed: bool` guard and `Drop` implementation to `WebGlPainter` in `painter.rs`.
   - Implement `Drop` for `TextAgent` (`text_agent.rs`) and `ShadowDomA11yAdapter` (`a11y_dom.rs`) delegating to their idempotent `destroy(&mut self)` methods.
   - Reorder `TextAgent::attach` to bind IME listeners before mounting the hidden `<input>` so failed listener registration never leaks DOM nodes and mount failure unsubscribes all listeners automatically.

2. **Make `WebRunner::start` transactional**:
   - Build `WebGlPainter`, `TextAgent`, `ShadowDomA11yAdapter`, `RunnerCore`, `ResizeHandle`, and `dom_handles` locally before committing `REPAINT_HOOK`, `self.core`, `self.resize`, and `self.listeners` together, preserving `WebRunner` struct layout and `Rc<RefCell<...>>` borrow granularity.

3. **Apply validated `zoom_factor` in `TextAgent::update_ime`**:
   - Pass `self.egui_ctx.zoom_factor()` from `RunnerCore::handle_platform_output` into `TextAgent::update_ime`, defaulting non-finite or non-positive values to `1.0`, scaling `cursor_rect` logical coordinates before adding canvas bounding-rect offsets, and tracking `prev_zoom` so zoom changes reposition the hidden `<input>`.

4. **Add WebAssembly regression tests**:
   - Add `apps/math_explorer_gui/src/web_runner/rollback_ime_zoom_wasm_tests.rs` covering partial `install_dom_listeners` and `ShadowDomA11yAdapter::attach` rollback, `TextAgent::attach` failure, idempotent double `WebRunner::destroy()`, and zoomed IME positioning with invalid zoom fallback.

## Consequences

- Any partial failure during `WebRunner::start` or WebGL recovery automatically rolls back WebGL, DOM, Shadow DOM, observer, and event listener resources with zero dangling closures or browser traps.
- Double `WebRunner::destroy()` calls are safe and idempotent.
- IME candidate windows align with the active text caret across all valid `egui_ctx.zoom_factor()` values.
