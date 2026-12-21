# ADR 20261221: Guard WasmAstKernel Axes and Reserve WASM SDK Buffers Fallibly

## Status

Accepted (2026-12-21).

## Context

`crates/04_bindings/oxidize_wasm` exhibited five reliability and packaging defects under workspace release builds (`panic = "abort"` and `overflow-checks = true`):

1. `WasmAstKernel` exposed 1D and 3D evaluation and compute-shader methods (`eval1dBatch`, `eval3dPoint`, `eval3dGrid`, `toComputeWgsl`) without validating `compiled.axis_count()`, silently reading or overwriting parameter slots on mismatched dimensionality. `toWgslExpr` also emitted unbound parameter identifiers without exporting `wgslRealPrelude` for lowered `om_safe_div`, `om_safe_pow`, `om_ln`, and `om_log10` helpers.
2. `WasmLinalgWorkspace`, `WasmPdeWorkspace`, `WasmSdeWorkspace`, `WasmOdeWorkspace`, `WasmStiffOdeWorkspace`, `WasmMultigridWorkspace`, `WasmSpectralWorkspace`, and `WasmGraphWorkspace` performed infallible `vec!` / `OwnedByteArena::with_capacity` allocations and derived infallible `Clone` on types wrapping `OwnedByteArena`. At `max_dim = 2048`, `WasmLinalgWorkspace::try_new` eagerly allocated 96 MiB for `mat_buf`, `u_buf`, and `vt_buf`, and `WasmPdeWorkspace::fft2dInterleaved` resized `col_scratch` before validating radix-2 dimensions or slice bounds.
3. `wasmLinearMemory()` returned untyped `any` in generated `.d.ts`, `LinearMemoryF32View`, `LinearMemoryF64View`, and `OxidizeDiagnosticError` had no exported guards or accessors referencing them, and host (`not(wasm32)`) `WasmSdkError -> JsValue` conversions silently returned `JsValue::UNDEFINED`.
4. `crates/04_bindings/oxidize_wasm/package.json` omitted `LICENSE` from `"files"`, `crates/04_bindings/oxidize_wasm/README.md` linked to `../../../README.md`, and `scripts/ci/package_wasm_sdk.sh` archived root `./` entries instead of a standard npm `package/` directory prefix.

## Decision

1. **Enforce `compiled.axis_count()` across `WasmAstKernel`**, returning structured `WasmSdkError` (`E_AST_AXIS_MISMATCH`), making `eval3dPoint` fallible (`Result<f64, WasmSdkError>`), exposing `axisCount`, iteratively binding finite `f32` parameter literals in `toWgslExpr`, and exporting `wgslRealPrelude`.
2. **Standardize fallible buffer reservations (`try_alloc_vec` / `try_resize_vec` via `Vec::try_reserve_exact`)** across all `oxidize_wasm` workspaces, drop infallible `Clone` derives on workspaces wrapping `OwnedByteArena`, defer `mat_buf` / `u_buf` / `vt_buf` in `WasmLinalgWorkspace` until `matrixPtr` / `matrix_slice_mut` / `solveLuInPlace` / `singularValuesJacobi` run, and validate radix-2 dimensions and slice bounds before growing `col_scratch` in `WasmPdeWorkspace::fft2dInterleaved`.
3. **Strengthen TypeScript and host error contracts** by typing `wasmLinearMemory` as `WebAssembly.Memory`, exposing `memoryView()` on `WasmF32Buffer`/`WasmF64Buffer` and runtime type guards (`isOxidizeDiagnosticError`, `isLinearMemoryF32View`, `isLinearMemoryF64View`), and preserving structured diagnostic summaries via `WasmSdkError::to_diagnostic_summary()` on non-wasm32 error conversions instead of returning `JsValue::UNDEFINED`.
4. **Harden npm SDK packaging and verification** by adding `LICENSE` to `package.json` `"files"`, fixing the standalone README root link, packing `oxidize-wasm-npm-sdk.tar.gz` via `npm pack` under `package/` with archive entry assertions in `scripts/ci/package_wasm_sdk.sh`, and adding `apps/unified_verification/src/profile/npm_package.rs` to enforce `package.json` version parity and required `"files"` entries.

## Consequences

- Mismatched 1D/3D `WasmAstKernel` calls fail deterministically with `E_AST_AXIS_MISMATCH`, and `toWgslExpr` outputs valid `f32` WGSL compatible with `wgslRealPrelude`.
- `WasmLinalgWorkspace::try_new(2048)` skips 96 MiB of unused matrix/SVD storage, and OOM or invalid FFT inputs return recoverable `WasmSdkError` diagnostics instead of aborting the WebAssembly instance.
- `api_baseline/oxidize_wasm/*.json` reflects the updated `Validated` SDK signatures (`eval_3d_point`, `axis_count`, `wgsl_real_prelude`, `matrix_ptr`, `matrix_slice_mut`, `memory_view`, type guards, `to_diagnostic_summary`).
- Standalone `@oxidizemath/wasm` tarballs unpack cleanly under `package/` with `LICENSE` and synced version metadata while remaining within the 256,000-byte compressed WASM budget.
