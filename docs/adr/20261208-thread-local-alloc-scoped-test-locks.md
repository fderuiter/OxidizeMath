# ADR 20261208: Thread-Local Test Allocator Tracking and Scoped Test Locks

## Status

Accepted

## Context

Unit tests across `apps/math_explorer_gui/src` previously serialized behind two process-global locks (`VERIFIED_ALLOC_TEST_MUTEX` in `main.rs` and `TEST_MUTEX` / `lock_test_mutex()` in `reflective_ui/tests.rs`) because:

1. `apps/math_explorer_gui/src/test_alloc.rs` tracked peak live heap allocations in process-global atomics (`PEAK_TRACKING_ACTIVE`, `LIVE_HEAP_BYTES`, `PEAK_LIVE_HEAP_BYTES`), forcing all zero-allocation tests to acquire `VERIFIED_ALLOC_TEST_MUTEX`.
2. `url_state::browser::SELF_SYNC_REVISION` was shared across test threads as a process-global `AtomicU64`.
3. Thread-local GUI mocks (`TEST_ANNOUNCEMENTS`, `LIVE_REGION`, `TEST_FORCE_MUTE_EPOCH`, `AUDIO_CONTROLLER`, and browser URL/history mocks) lacked a unified reset helper, and several tests wrote to hardcoded `/tmp/...` paths.
4. Catch-all `TEST_MUTEX` serialized 80+ unrelated GUI test files even though only a small subset mutated process-global resources (`federated_registry::global_registry()`, `egui_plot::PLOT_LIVE_ANNOUNCER`, or process CWD in `tabs/traceability/tests/`).

## Decision

1. **Thread-Local Peak Heap Tracking (`apps/math_explorer_gui/src/test_alloc.rs`)**:
   - Move `PEAK_TRACKING_ACTIVE`, `LIVE_HEAP_BYTES`, and `PEAK_LIVE_HEAP_BYTES` into `thread_local!` `Cell` storage alongside `ON_MEASURED_THREAD`.
   - Use `try_with` in `CountingVerifiedAllocator::record_live_delta` and `TrackingResetGuard::drop` so `GlobalAlloc` hooks remain allocation-free and teardown-safe.
   - Delete `VERIFIED_ALLOC_TEST_MUTEX` and remove all lock acquisitions across GUI zero-allocation tests.

2. **Test-Only `SELF_SYNC_REVISION` Isolation (`apps/math_explorer_gui/src/url_state/browser.rs`)**:
   - Keep production `#[cfg(not(test))]` `AtomicU64` `SELF_SYNC_REVISION` unchanged while isolating `#[cfg(test)]` runs via `thread_local!` `Cell<u64>`.
   - Add `reset_browser_mocks_for_test()` to clear all thread-local browser mock slots and `history_bridge`.

3. **Scoped Test Isolation Helpers (`apps/math_explorer_gui/src/test_isolation.rs`)**:
   - Provide `reset_thread_local_gui_mocks()` to clear thread-local accessibility, audio, and browser mocks at test entry.
   - Provide `lock_telemetry_registry_test()` (backed by an `RwLock` with shared read synchronization in `#[cfg(test)] poll_app_telemetry`) and `lock_plot_live_announcer_test()` strictly for process-global resource tests.
   - Provide `unique_temp_artifact_path()` / `write_temp_artifact()` to eliminate shared `/tmp/...` collisions.

4. **Retire `TEST_MUTEX`**:
   - Delete `TEST_MUTEX` and `lock_test_mutex()` from `reflective_ui/tests.rs`.
   - Restrict global test locks to 14 test files (`< 15`) across `global_registry()`, `PLOT_LIVE_ANNOUNCER`, and `tabs/traceability/tests/` CWD mutations, with zero test functions acquiring more than one global lock.

## Consequences

- Zero-allocation tests, `MathExplorerApp` UI tests, URL state tests, accessibility tests, and pointer-target tests execute concurrently without artificial global serialization.
- Production `GlobalAlloc` and `SELF_SYNC_REVISION` behavior remains unchanged, and no new public API surface is introduced.
