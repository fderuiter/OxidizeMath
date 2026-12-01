# ADR 20261130: `#![no_std]` Root-Preserving Visitors, Causal `ArenaError` Variants, and Unified Wrapper Diagnostics

## Status

Accepted

## Context

Following the `math_memory` `ByteArena` ([ADR 20261126](20261126-bytemuck-byte-arena-and-solver-workspaces.md)), root metadata preservation ([ADR 20261126](20261126-preserve-root-metadata-and-decouple-diagnostics.md)), Tier 0 kernel promotion ([ADR 20261127](20261127-enforce-tier-dag-and-kernel-promotion.md)), and standalone `@oxidizemath/wasm` SDK ([ADR 20261127](20261127-oxidize-wasm-sdk-worker-and-webgpu-compute.md)) milestones, four diagnostic and error-recovery gaps remained across Tiers 0 through 4:

1. **`#![no_std]` vs `std` Visitor Inversion and 3-Layer Chain Erasure**: [`math_diagnostics`](../../crates/00_foundation/math_diagnostics/README.md) gated `HashMapVisitor` behind `feature = "std"` without a zero-allocation `#![no_std]` equivalent, causing bare-metal visitors to overwrite root codes with outer wrapper codes, while 3-layer causal chains overwrote a single `wrapper_code` slot and dropped intermediate codes.
2. **Lossy `ArenaError` Erasure and Byte-as-Scalar Misreporting**: Converting [`ArenaError`](../../crates/00_foundation/math_memory/src/error.rs) (`MEM-001` through `MEM-007`) into `ScalarError`, `LinalgError`, `MathError`, `DiffeqError`, or `PdeError` dropped `Error::source()`, copied byte counts into scalar element fields (`WorkspaceTooSmall`), and mapped non-capacity variants to `usize::MAX` sentinels. Eighteen `ByteCursor::alloc_slice` call sites in `engine_linalg::nalgebra_ops` and `oxidize_wasm` plus workspace helpers in `pure_math::statistics::copula`, `domain_applied::applied::freesurfer::glm`, and `domain_engineering::engineering::radar::surface` similarly erased causal `ArenaError` details.
3. **Wrapper `visit_fields` and `severity` Gaps**: Three `pure_math` causal wrappers (`MarketPricingError`, `OptimizationError`, `KnotError`) omitted inner `visit_fields` and `severity` delegation, while 12 causal engine and domain wrappers hardcoded `Severity::Error` instead of forwarding inner `severity()`.
4. **`WasmSdkError` Root Code and `error_type` Drift**: [`WasmSdkError`](../../crates/04_bindings/oxidize_wasm/src/error.rs) selected `error_type` on a first-wins basis (returning the innermost type instead of the outermost domain), allowed duplicate `"code"` keys in `fields` to overwrite root codes in JavaScript `Reflect::set`, and stripped inner `"code"` entries in `Diagnostic::visit_fields`.

## Decision

1. **Zero-Allocation `#![no_std]` Stack Visitors and Indexed Multi-Layer Chains ([`math_diagnostics`](../../crates/00_foundation/math_diagnostics/src/lib.rs), [`diagnostics`](../../crates/01_core/diagnostics/src/lib.rs))**:
   - Introduce `Copy`, zero-`unsafe`, stack-resident `StackDiagnosticSummary`, `RootPreservingVisitor`, `MAX_DIAGNOSTIC_CHAIN_DEPTH`, and `summarize_diagnostic` in `#![no_std]` `math_diagnostics` (re-exported by `diagnostics`).
   - Extend `std` `HashMapVisitor` to emit indexed `chain_code_0`, `chain_code_1`, ... entries alongside root `code` and outermost `wrapper_code` on multi-layer chains so `#![no_std]` stack summaries, `Diagnostic::metadata()`, and `DiagnosticBus` report identical root, middle, and outer codes.
   - Update [`zero_alloc_arena.rs`](../../crates/00_foundation/math_memory/tests/zero_alloc_arena.rs) to verify `MEM-001` through `MEM-007` via `RootPreservingVisitor` with zero heap allocations.

2. **Causal `Arena(ArenaError)` Variants and Byte-Accurate Workspace Routing**:
   - Add `Copy` causal `Arena(ArenaError)` variants with `Error::source()`, `From<ArenaError>`, diagnostic codes (`SCALAR-003`, `LINALG-007`, `MATH-008`, `DIFFEQ-006`, `PDE-008`), and allocator-free `serde::Deserialize` support (`math_serde`, `diffeq_serde`, `pde_serde`) to `ScalarError`, `LinalgError`, `MathError`, `DiffeqError`, and `PdeError`, plus `From<ArenaError>` on `LinearAlgebraError`.
   - Route non-capacity `ArenaError` branches in `carve_scalars` (`engine_linalg`, `engine_diffeq`) and `carve_f64` (`engine_pde`) into `Self::Arena(err)` while keeping scalar element counts on `InsufficientBytes`.
   - Replace lossy `.map_err(LinalgError::from)` calls on byte-level `ByteCursor::alloc_slice` across `numerical_workspace.rs`, `decomposition.rs`, and `oxidize_wasm/src/linalg.rs`; map workspace allocation errors to `CopulaError::Math` in `copula` and `EngineeringError::Math` in `freesurfer::glm`; and add fallible `BiQuadraticSurface::try_fit_with_workspace` alongside `fit_with_workspace` surfacing `RadarError::Arena` and `RadarError::Linalg`.

3. **Complete Causal Wrapper Delegation and `WasmSdkError` Parity**:
   - Forward inner `visit_fields` and `severity` on `MarketPricingError`, `OptimizationError`, and `KnotError`, and delegate inner `severity()` across all causal engine and domain wrappers (`LinearAlgebraError`, `DiffeqError`, `KalmanError`, `OptError`, `FitError`, `PdeError`, `ParseError`, `PharmacokineticsError`, `ReactionDiffusionError`, `MarkovError`, `CopulaError`, `TensorError`).
   - Normalize `WasmSdkError` `FieldCollector` and `Diagnostic::visit_fields` in [`oxidize_wasm`](../../crates/04_bindings/oxidize_wasm/src/error.rs) so outer `E_*` SDK codes, outermost `error_type` (`errorType`), root engine `code`, indexed `chain_code_*`, and inner `severity` remain consistent across Rust, `DiagnosticBus`, and JavaScript `Error` objects.

## Consequences

- **Positive**: Firmware (`#![no_std]`), native (`std`), and WebAssembly (`@oxidizemath/wasm`) callers observe identical root diagnostic codes, ordered intermediate wrapper chains, outermost `error_type` attribution, and preserved severities with zero heap allocations on hot paths.
- **Positive**: Every `From<ArenaError>` conversion retains `Error::source()` and `MEM-001` through `MEM-007` with exact byte vs scalar semantics and zero `usize::MAX` sentinels.
- **Trade-offs**: Additive public items (`RootPreservingVisitor`, `StackDiagnosticSummary`, `MAX_DIAGNOSTIC_CHAIN_DEPTH`, `summarize_diagnostic`, `BiQuadraticSurface::try_fit_with_workspace`) and enum variants are recorded in [`api_baseline.json`](../../apps/unified_verification/api_baseline.json) while keeping workspace SemVer at `0.4.0`.
