# ADR 20261208: Retire Faulted WebGPU Sessions to Clamped CPU Fallback

## Status

Accepted

## Context

Under [ADR 20261127](20261127-oxidize-wasm-sdk-worker-and-webgpu-compute.md), `VolumetricFieldStudioTool` dispatches `128^3` volumetric workloads through a thin `web-sys` WebGPU `@compute` dispatcher (`apps/math_explorer_gui/src/async_sim/webgpu/`) while keeping `eframe::WebRunner` on WebGL2 and avoiding `wgpu`/`naga` dependencies. However, four reliability gaps remained in browser sessions:

1. **Silent Async GPU Faults**: `WasmWebGpuDispatcher` did not attach `device.lost` or `uncapturederror` listeners before entering `WebGpuDispatcherState::Ready`, nor did it retire on failed pass encoding or rejected `mapAsync` promises.
2. **Pre-Submit State Mutation & Eager Grid Zero-Fill**: `ResidentGpuWorkspace` mutated `seed_revision`, `parity`, and `basis_key` before `queue.submit` succeeded, and `WebGpuVolumetricRunner::evaluate_and_sync` eagerly zero-filled `engine.voxel_grid` before readback or fallback scalars arrived while skipping CPU/worker fallback whenever `state() == Ready`.
3. **Unclamped Adapter Failure & False Green Badge**: When `navigator.gpu` existed but `requestAdapter` / `requestDevice` returned null or a device retired, `enforce_navigator_gpu_fallback`, `draw_compute_backend_toggle`, and `draw_bottom_right_telemetry_pill` did not inspect `gpu_dispatcher.state()`, leaving `128^3` presets unclamped and displaying a green `WebGPU` badge.
4. **WGSL Reserved Parameter Rejections**: `emit_wgsl_3d_compute_kernel` in `crates/01_pure/math_commons/src/ast/compute_shader.rs` rejected user parameter names colliding with `COMPUTE_RESERVED_IDENTS` or `c_*`/`om_*`/`gl_*` prefixes even though `CompiledExpr::eval_3d` accepted them on CPU.

## Decision

1. **One-Way WebGPU Session Retirement (`apps/math_explorer_gui/src/async_sim/webgpu/`)**:
   - Attach `device.lost` and `uncapturederror` listeners before entering `WebGpuDispatcherState::Ready`.
   - On device loss, uncaptured errors, failed pass encoding, or rejected `mapAsync` promises, unregister listeners, call `.destroy()` on all cached `GpuBuffer` allocations, transition one-way to `WebGpuDispatcherState::Unavailable`, and store the fault reason.
   - On `Ready -> Unavailable` retirement, emit one `diagnostics::Severity::Warning` event on `diagnostics::global_bus` and queue one polite `announce_live_status` announcement into `TwinSlotLiveRegion`.
   - Commit `turing.seed_revision`, `turing.parity`, and `quantum.basis_key` only after `finish_extract_and_submit` succeeds.
2. **Immediate CPU/Worker Fallback, Deferred Grid Resize & Honest Status UI (`apps/math_explorer_gui/src/tabs/quantum/volumetric_studio/`)**:
   - Run CPU or `VolumetricWorkerBridge` fallback immediately whenever any `try_dispatch_*_gpu` helper returns `false`, and defer `engine.voxel_grid.reconfigure_in_place` until valid fallback or readback scalars are ready.
   - Check `gpu_dispatcher.state()` and retirement state in `enforce_navigator_gpu_fallback` and `draw_compute_backend_toggle` to clamp configs to `<= 48^3` `CpuZeroAlloc`, render an inline `SemanticPalette.warning` caption, and display an amber `palette.warning` dot with `CPU Fallback` in the bottom-right telemetry pill while keeping `Export Compute WGSL` and `GPU Shader Preview` active.
3. **Collision-Free WGSL Parameter Lowering (`crates/01_pure/math_commons/src/ast/compute_shader.rs`)**:
   - Lower user parameter names that collide with `COMPUTE_RESERVED_IDENTS`, WGSL reserved words, or `c_*`/`om_*`/`gl_*` prefixes to collision-free internal WGSL constants (`user_param_<idx>`) via an iterative, `#![no_std]` AST rewriter bounded by `MAX_EVAL_DEPTH` and `MAX_AST_NODES`.

## Consequences

- **Positive**: Browser volumetric sessions recover within one frame from WebGPU device loss, adapter unavailability, or readback rejection without frozen viewports, `128^3` main-thread stalls, or misleading status badges.
- **Positive**: Custom 3D formulas using parameter names such as `c_1`, `om_scale`, `gl_offset`, or `pos` compile cleanly to `@compute` WGSL with `1e-5` parity against `CompiledExpr::eval_3d`.
- **Trade-offs**: Automatic background re-acquisition of a new `GpuDevice` within the same tab session is intentionally out of scope; users reload the tab to re-attempt WebGPU initialization.
