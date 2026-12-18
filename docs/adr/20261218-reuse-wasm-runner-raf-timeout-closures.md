# ADR: Reuse RAF and Timeout Closures on `RunnerCore`

## Status

Accepted (2026-12-18)

## Context

In `apps/math_explorer_gui/src/web_runner/mod.rs`, `schedule_raf` and `schedule_timeout` previously constructed a new `wasm_bindgen::closure::Closure::once` and called `cb.forget()` on every animation frame and timer repaint. Cancelling pending timers or animation frames in `RunnerCore::cancel_timeout`, `RunnerCore::request_repaint`, `RunnerCore::request_repaint_after`, and `WebRunner::destroy` cleared browser handle IDs, but never freed the forgotten Rust `Box` allocations or JavaScript wrapper table entries.

Meanwhile, `apps/gui_framework/src/async_sim/wasm_scheduler.rs` already established the workspace pattern of storing reusable `Closure<dyn FnMut()>` handles created via `Closure::wrap` on the session struct.

## Decision

1. **Store reusable closures on `RunnerCore`**:
   - Replace `core_weak: Weak<RefCell<Option<RunnerCore>>>` on `RunnerCore` with `raf_closure: Closure<dyn FnMut()>` and `timeout_closure: Closure<dyn FnMut()>`.
   - Construct both closures once per session in `WebRunner::start` via `make_raf_closure` and `make_timeout_closure` using `Closure::wrap`, each capturing a `Weak<RefCell<Option<RunnerCore>>>` from `Rc::downgrade(&self.core)` to avoid reference cycles.
   - Update `schedule_raf` and `schedule_timeout` to accept `&Closure<dyn FnMut()>` and remove `Closure::once` and `cb.forget()`.
   - Set `self.raf_pending = true` in `RunnerCore::request_repaint` only when `schedule_raf` returns `Some(id)` so a failed browser scheduling call cannot stall future repaints.

2. **Guarantee cancellation before drop**:
   - Preserve explicit cancellation of `timeout_id` and `raf_id` in `WebRunner::destroy` before dropping `RunnerCore`.
   - Implement `Drop` for `RunnerCore` to cancel any remaining `timeout_id` and `raf_id` before Rust drops the `raf_closure` and `timeout_closure` struct fields.

3. **WASM test coverage**:
   - Add `wasm_runner_reuses_closures_across_repaints_and_restarts_cleanly` in `apps/math_explorer_gui/src/web_runner/tests.rs` to verify that repeated RAF and timeout repaints pass the exact same JS function objects and that `destroy()` followed by `start()` completes cleanly without JS errors.

## Consequences

- Per-frame and per-timer WASM closure leaks are eliminated; only two closures are allocated per `RunnerCore` session and both are reclaimed when the session ends.
- Dropping `WebRunner` or `RunnerCore` without calling `destroy()` still cancels pending browser callbacks before freeing closures, preventing dangling JS callback invocations.
- Repaint coalescing, timer deadline replacement, WebGL context recovery, and DOM event handling keep their existing behavior.
