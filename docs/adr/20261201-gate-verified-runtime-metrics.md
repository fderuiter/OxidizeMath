# ADR 20261201: Gate `#[verified]` Runtime Counter Injection Behind Opt-In `runtime-metrics` Feature

## Status
Accepted (2026-12-01)

## Context

`#[verified]` in [`crates/00_foundation/verified_engine_macros/src/verified.rs`](../../crates/00_foundation/verified_engine_macros/src/verified.rs) enforces NASA Power of 10 compile-time invariants across more than 6,700 workspace functions and methods:

1. **Rule 1 (No Direct Recursion)**: Static AST traversal (`DeepAstVisitor`) rejects direct self-calls unless `allow_recursion = "reason"` or `opt_out = "reason"` is explicitly provided.
2. **Rule 4 (Bounded Function Size)**: Static AST statement counting rejects function bodies exceeding 60 statements unless `opt_out = "reason"` is explicitly provided.

Previously, `#[verified]` also unconditionally mutated every non-`const` function body during macro expansion—wrapping function entry in `is_verification_enabled()` / `increment_calls()` and inserting `if __ve_active { increment_arithmetic(...); increment_memory_loads(...); }` conditional branches before every statement containing arithmetic or indexing expressions. Even with the atomic fast path in [`crates/00_foundation/verified_engine/src/metrics.rs`](../../crates/00_foundation/verified_engine/src/metrics.rs), injecting thousands of atomic-load conditional branches and thread-local `Cell` updates inside tight numerical inner loops (`domain_biology` morphogenesis reaction kernels, `engine_pde` Cooley-Tukey FFT butterflies, and `domain_applied` LoRAHub parameter combination) prevented LLVM loop unrolling, FMA contraction, and SIMD auto-vectorization in production builds while inflating `wasm32-unknown-unknown` code size.

Per [ADR 20261123](20261123-xtask-smoke-gates-and-zero-allocation-bench-checks.md), `ComplexityMetrics` assertions (`function_calls`, `arithmetic_ops`, `memory_loads`) are strictly a verification and test-time concern exercised inside deterministic `VerifiedEngine::run_verified` suites and `scientific_verification`, whereas NASA Power of 10 static AST checks and `VerifiedAllocator` post-initialization heap locks ([Zero-Allocation Runtime Guide](../architecture/zero_allocation_runtime.md)) must remain active independently of counter instrumentation.

## Decision

1. **Opt-In `runtime-metrics` Feature in `verified_engine_macros`**:
   - Define `[features] default = []` and `runtime-metrics = []` in [`crates/00_foundation/verified_engine_macros/Cargo.toml`](../../crates/00_foundation/verified_engine_macros/Cargo.toml).
   - Gate `ExprCounter`, `InjectorVisitor`, `instrument_block`, and `verified_engine` crate-path resolution behind `#[cfg(any(test, feature = "runtime-metrics"))]`.
   - When `runtime-metrics` is disabled (the default), `#[verified]` runs `DeepAstVisitor` unconditionally to enforce Rule 1 (no direct recursion) and Rule 4 (`<= 60` statements), and emits the original function block verbatim with zero `is_verification_enabled` or `increment_*` branches.

2. **Feature Forwarding in `verified_engine` and `oxidizemath` Without Breaking `#![no_std]`**:
   - Expose `runtime-metrics = ["verified_engine_macros/runtime-metrics"]` in [`crates/00_foundation/verified_engine/Cargo.toml`](../../crates/00_foundation/verified_engine/Cargo.toml) without implying `std`, keeping bare-metal `#![no_std]` legs (`thumbv7em-none-eabihf`) free of `std` or `alloc` leaks.
   - Forward `runtime-metrics = ["verified_engine/runtime-metrics"]` in [`crates/04_bindings/oxidizemath/Cargo.toml`](../../crates/04_bindings/oxidizemath/Cargo.toml).

3. **Unconditional `VerifiedAllocator` Heap Trapping Under `std`**:
   - Keep [`crates/00_foundation/verified_engine/src/allocator.rs`](../../crates/00_foundation/verified_engine/src/allocator.rs) and [`crates/00_foundation/verified_engine/src/engine.rs`](../../crates/00_foundation/verified_engine/src/engine.rs) independent of `runtime-metrics`. `VerifiedEngine::run_verified` continues to engage `enable_verification()` and `lock_allocations()` so `VerifiedAllocator` aborts on any post-initialization dynamic heap allocation even when `runtime-metrics` is disabled.

4. **Test, Certification, and `xtask` Feature Activation**:
   - Enable `verified_engine` `runtime-metrics` in [`crates/04_bindings/scientific_verification/Cargo.toml`](../../crates/04_bindings/scientific_verification/Cargo.toml), in `[dev-dependencies]` of metric-asserting crates (`verified_engine`, `engine_diffeq` and `engine_pde` with `default-features = false`, `pure_math`, `domain_ai`, `domain_applied`, `domain_biology`, `domain_engineering`, `domain_physics`, `oxidizemath`, and `math_explorer_gui`), and in [`apps/xtask/src/features.rs`](../../apps/xtask/src/features.rs) for `oxidizemath` feature-matrix test runs.
   - Preserve all public helper signatures—including `(u64, u64)` return types on `GalacticDiskSystem::step_n_verified` and `SchwarzschildGeodesicBundle::step_n_verified`—for zero SemVer or `api_baseline.json` drift.

## Consequences

- **Positive:** Default release builds of `oxidize-cli`, `math_explorer_gui`, and `oxidize_wasm` expand all `#[verified]` functions with zero counter branches or `increment_*` calls, restoring native LLVM SIMD auto-vectorization and compact WebAssembly codegen while retaining 100% of compile-time NASA Power of 10 checks and `VerifiedAllocator` zero-allocation enforcement.
- **Neutral:** Outside test and certification builds that enable `runtime-metrics`, `VerifiedEngine::run_verified` enforces zero-allocation locks while returning zeroed `ComplexityMetrics` (`0` calls, arithmetic ops, and memory loads).
