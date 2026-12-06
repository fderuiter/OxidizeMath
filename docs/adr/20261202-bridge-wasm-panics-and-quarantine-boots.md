# ADR 20261202: Synchronous WASM Panic Bridging, Failed-Boot Quarantine, and Replicator Step Guards

## Status

Accepted (extends [ADR 0033](0033-wasm32-browser-tests-and-playwright-ci-smoke-gate.md), [ADR 20261124](20261124-stack-core-errors-and-fallible-companion-apis.md), and [ADR 20261201](20261201-add-wasm-release-profile.md); ADR/certificate merge governance superseded by [ADR 20261204](20261204-eliminate-adr-and-certificate-merge-conflicts.md))

## Context

1. **Unbridged Post-Boot WASM Traps Under `panic = "abort"`**:
   - Workspace release profiles (`[profile.release]` and `[profile.wasm-release]` in [`Cargo.toml`](../../Cargo.toml)) enforce `overflow-checks = true` and `panic = "abort"`, compiling fatal Rust panics into immediate WebAssembly `unreachable` instructions (`WebAssembly.RuntimeError: unreachable`).
   - Previously, [`crates/01_pure/diagnostics/src/lib.rs`](../../crates/01_pure/diagnostics/src/lib.rs) emitted `Severity::Fatal` events only to the in-process `DiagnosticBus` before WASM halted, while [`apps/math_explorer_gui/reload.js`](../../apps/math_explorer_gui/reload.js) ignored `error`, `unhandledrejection`, and non-WebGL `showError` events after boot (`isBootPending() === false`) and misclassified `WebAssembly.RuntimeError` traps as `'compile'` or `'network'`.

2. **Startup Crash Loops From Poisoned `localStorage["app"]` State**:
   - [`apps/math_explorer_gui/src/app/mod.rs`](../../apps/math_explorer_gui/src/app/mod.rs), [`apps/math_explorer_gui/src/app/theme.rs`](../../apps/math_explorer_gui/src/app/theme.rs), and [`apps/math_explorer_gui/src/app/share_link.rs`](../../apps/math_explorer_gui/src/app/share_link.rs) restored `localStorage["app"]` and URL hashes synchronously before the first interactive frame rendered, without a boot-in-progress sentinel or workspace reset action on `#error_container`.

3. **Fallible Replicator Step Validation & Deferred Shell Script Size Ceiling**:
   - Evolutionary game solvers in [`crates/01_pure/pure_math/src/pure_math/analysis/evolutionary/replicator.rs`](../../crates/01_pure/pure_math/src/pure_math/analysis/evolutionary/replicator.rs), [`crates/03_domains/domain_applied/src/applied/game_theory/evolutionary/graph_replicator_system.rs`](../../crates/03_domains/domain_applied/src/applied/game_theory/evolutionary/graph_replicator_system.rs), and [`apps/math_explorer_gui/src/tabs/game_theory/replicator.rs`](../../apps/math_explorer_gui/src/tabs/game_theory/replicator.rs) needed fallible validation rejecting `dt <= 0.0`, non-finite horizons, and excessive step counts before allocating trajectories or overflowing `steps + 1`.
   - First-party shell scripts `reload.js` and `bootstrap.js` exceeded the 500-line ceiling and needed modularization into external `defer` scripts under strict `'self'` CSP (`script-src 'self' 'wasm-unsafe-eval' blob:`, zero inline scripts).

## Decision

1. **Synchronous Panic Bridge & Persistent `WebRunner` Runtime Boundary**:
   - Introduce `PanicReport`, `register_panic_bridge`, and synchronous `wasm32` forwarding to `window.__mathExplorerBoot.recordFatalPanic(message, location, summary)` in [`crates/01_pure/diagnostics/src/panic_bridge.rs`](../../crates/01_pure/diagnostics/src/panic_bridge.rs) inside an idempotent `Once`-guarded `init_panic_hook()`.
   - Retain `eframe::WebRunner` across the full browser session in [`apps/math_explorer_gui/src/webgl_recovery.rs`](../../apps/math_explorer_gui/src/webgl_recovery.rs), exposing an `onRuntimeFailure` callback that queries `runner.has_panicked()` / `runner.panic_summary()` via `try_borrow_mut()` and invokes `runner.destroy()` on fatal runtime traps.
   - Attach an `onerror` fallback handler on `WasmVolumetricWorker` ([`apps/math_explorer_gui/src/async_sim/web_worker_wasm.rs`](../../apps/math_explorer_gui/src/async_sim/web_worker_wasm.rs)) to degrade cleanly to `WorkerTransportMode::CooperativeMainThread`.

2. **Dedicated `'runtime'` Error Category, Boot Sentinel, Safe Mode Quarantine, and Workspace Reset**:
   - Keep `window` `error` and `unhandledrejection` listeners active across the entire session, routing `WebAssembly.RuntimeError`, `unreachable` traps, fatal Rust panics, post-boot rejections, and HTTP-200 startup execution traps to `data-error-category="runtime"` with `#error_details`, assertive `#aria-live-assertive` announcements, and `#webgl_reload_button` focus.
   - Arm `localStorage["math_explorer_boot_sentinel"]` immediately before WASM instantiation in [`apps/math_explorer_gui/bootstrap.js`](../../apps/math_explorer_gui/bootstrap.js) and clear it only after the first interactive `egui` frame completes (`markFirstFrameRendered()`).
   - On reload after an aborted startup, automatically move `localStorage["app"]` to `localStorage["math_explorer_quarantined_app"]`, preserve validated theme (`dark`, `light`, `high-contrast`) across `html[data-theme]` and `MathExplorerApp::theme`, skip crash-inducing URL hydration for that recovery boot, and surface `#safe_mode_banner` alongside `#reset_workspace_button` and `#download_workspace_button` in [`apps/math_explorer_gui/index.html`](../../apps/math_explorer_gui/index.html).

3. **Modular External Deferred Shell Scripts, File-Length Gate, and Merge-Hotspot Governance**:
   - Split shell recovery and streaming bootstrap logic into external `defer` scripts (`shell_storage.js`, `error_catalog.js`, `webgl_recovery_ui.js`, `reload.js`, `bootstrap_fallback.js`, `bootstrap_stream.js`, `bootstrap.js`) registered in [`apps/math_explorer_gui/index.html`](../../apps/math_explorer_gui/index.html) and [`apps/math_explorer_gui/sw.js`](../../apps/math_explorer_gui/sw.js), and enforce `<= 500` lines across both `.rs` and `.js` files in [`apps/unified_verification/src/utils.rs`](../../apps/unified_verification/src/utils.rs) and staged pre-commit checks in [`apps/unified_verification/src/batch.rs`](../../apps/unified_verification/src/batch.rs).
   - Configure `docs/README.md merge=union` in [`.gitattributes`](../../.gitattributes) so concurrent pull requests appending dated ADR links to `docs/README.md` merge cleanly without conflict markers, and harden `resolve_static_cert_coverage` (`apps/unified_verification/src/report/cert_merge.rs`) so running `check-certificate --write` on a conflict-marked `Verification_Certificate.json` preserves recorded `native_execution_coverage_pct` and `README.md` badge parity instead of falling back to `100.0%` (while `check-certificate --check` continues to fail closed on conflict markers or AST drift).

4. **Fallible Replicator Step & `dt` Validation**:
   - Add `checked_step_count`, `try_simulate`, and `try_simulate_with_strategy` on `ReplicatorDynamics` (plus `try_step` and `try_evolve` on `GraphReplicatorSystem` and `try_recompute_trajectory` / `try_run_simulation` on `ReplicatorDynamicsTool`) to reject `dt <= 0.0`, non-finite inputs, and excessive step counts before allocating trajectories.

## Verification Commands

```bash
cargo run -p unified_verification -- check-file-lengths
cargo run -p unified_verification -- batch-static
cargo run -p unified_verification -- batch-ast
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy --workspace --lib --bins --tests --target wasm32-unknown-unknown --all-features -- -D warnings
cargo test -p diagnostics -p pure_math -p domain_applied -p math_explorer_gui -p unified_verification
bash scripts/verify_wasm_budget.sh apps/math_explorer_gui/dist 3145728
/opt/jules/playwright/bin/python scripts/playwright_smoke.py --dist apps/math_explorer_gui/dist --verify-regression-detection
```

## Consequences

- **Positive**: Post-boot WebAssembly panics and unhandled rejections never strand users on a frozen `#the_canvas_id`, and poisoned `localStorage["app"]` payloads automatically self-heal on reload while preserving theme preferences and offering `.mws` workspace recovery.
- **Positive**: Every Rust and JavaScript file remains `<= 500` lines under strict `'self'` CSP with zero inline scripts, zero backend services, and `panic = "abort"` preserved.
- **Neutral**: Additive fallible methods (`checked_step_count`, `try_simulate`, `try_simulate_with_strategy`, `try_step`, `try_evolve`) are recorded in `apps/unified_verification/api_baseline.json` while keeping existing certified signatures backward-compatible.
