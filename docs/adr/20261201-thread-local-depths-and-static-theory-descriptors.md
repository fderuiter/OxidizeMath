# ADR 20261201: Fail-Closed Allocator Verification, Thread-Local Depths, `#![no_std]` Atomic Metrics, and Static Theory Descriptors

## Status

Accepted (extends [ADR 0034](0034-harden-verification-macros-and-facade-reexports.md), [ADR 20261123](20261123-maturity-tiers-and-qualification-gates.md), and [ADR 20261123](20261123-tune-dev-profiles-and-inline-atomic-metrics.md))

## Context

1. **Silent Unhooked `run_verified` Binaries and Flat Global Lock Races**:
   - [`VerifiedEngine::run_verified`](../../crates/00_foundation/verified_engine/src/engine.rs) previously toggled a flat process-wide `MEMORY_LOCK: AtomicBool` and thread-local `VERIFICATION_MODE: Cell<bool>` without verifying that [`VerifiedAllocator`](../../crates/00_foundation/verified_engine/src/allocator.rs) was actually installed via `#[global_allocator]`. Test binaries omitting `#[global_allocator]` could allocate on the heap inside `run_verified` without tripping Rule 3, and [`FileEvidenceScanner`](../../crates/01_pure/oxidize_traceability/src/ast_visitor/maturity.rs) accepted bare `run_verified` calls without a `#[global_allocator]` registration.
   - Because `MEMORY_LOCK` and `VERIFICATION_MODE` were flat booleans, nested `run_verified` scopes zeroed outer counters and unlocked `MEMORY_LOCK` prematurely on inner return, while concurrent sibling threads calling `enable_verification()` without `lock_allocations()` were erroneously aborted whenever another thread held `MEMORY_LOCK`.
2. **Incomplete `#[verified]` AST Instrumentation and `#![no_std]` Metric Stubs**:
   - [`verified_engine_macros/src/verified.rs`](../../crates/00_foundation/verified_engine_macros/src/verified.rs) previously missed all 10 compound-assignment operators (`+=` through `>>=`), unbraced closures, `match` arms/guards, `else if` heads, and short-circuit `&&`/`||` right-hand operands, and conflated pure left-hand indexed writes with `memory_loads`.
   - Under `#[cfg(not(feature = "std"))]`, [`verified_engine/src/metrics.rs`](../../crates/00_foundation/verified_engine/src/metrics.rs) discarded all metric increments as no-ops, forcing 64 functions across [`math_commons`](../../crates/01_pure/math_commons/Cargo.toml) and [`engine_opt`](../../crates/02_engines/engine_opt/Cargo.toml) to wrap `#[verified]` behind `#[cfg_attr(feature = "std", verified_engine::verified)]`.
3. **Heap-Bound `scientific_metadata` Preventing `#![no_std]` Theory Introspection**:
   - [`scientific_metadata`](../../crates/00_foundation/scientific_metadata/src/lib.rs) unconditionally depended on `std` (`String`, `HashMap`, `OnceLock<RwLock<...>>`), preventing `#![no_std]` kernels and locked `run_verified` regions from querying model citations, maturity tiers, and parameter constraints without heap allocation.

## Decision

1. **Fail-Closed `ALLOCATOR_HOOKED` Probe, R2 Allocator Wiring, and `Certified` Gate (`verified_engine` & `oxidize_core`)**:
   - Record `ALLOCATOR_HOOKED` inside [`VerifiedAllocator`](../../crates/00_foundation/verified_engine/src/allocator.rs) (`GlobalAlloc::{alloc, alloc_zeroed, realloc}`, covering delegating wrappers such as [`CountingVerifiedAllocator`](../../apps/math_explorer_gui/src/test_alloc.rs)) and probe a 1-byte global allocation before locking in [`VerifiedEngine::run_verified`](../../crates/00_foundation/verified_engine/src/engine.rs), panicking immediately before invoking the user closure if unhooked.
   - Install `#[global_allocator]` across all integration and unit-test binaries invoking `run_verified`, separate heap-allocating [`LatticeBoltzmannD2Q9::new`](../../crates/04_bindings/oxidizemath/tests/facade_macros.rs) initialization (`enable_verification`) from zero-allocation `step` verification (`run_verified`), and require `#[global_allocator]` alongside `run_verified` / `lock_allocations` in [`FileEvidenceScanner`](../../crates/01_pure/oxidize_traceability/src/ast_visitor/maturity.rs) and [`qualification.rs`](../../crates/01_pure/oxidize_traceability/src/traceability/qualification.rs).
2. **Thread-Local Re-Entrant Depths and Unwind-Safe Delta Scopes (`verified_engine`)**:
   - Replace flat flags with thread-local `THREAD_LOCK_DEPTH: Cell<u32>` and `VERIFICATION_DEPTH: Cell<u32>`, trapping heap allocations only when `THREAD_LOCK_DEPTH > 0` on the calling thread (`allocator::is_allocation_locked()`) while mirroring process-wide `ACTIVE_LOCKED_THREADS > 0` into `MEMORY_LOCK`.
   - Compute per-scope [`ComplexityMetrics`](../../crates/00_foundation/verified_engine/src/metrics.rs) deltas via `delta_since` from entry snapshots and restore thread-local depths through an unwind-safe `Drop` guard in [`engine.rs`](../../crates/00_foundation/verified_engine/src/engine.rs).
3. **Expanded `#[verified]` AST Visitor and `#![no_std]` Atomic Counters (`verified_engine_macros`, `verified_engine`, `math_commons`, `engine_opt`)**:
   - Extend [`verified_instrument.rs`](../../crates/00_foundation/verified_engine_macros/src/verified_instrument.rs) to count all 10 `*Assign` operators, wrap unbraced closures, `match` arms/guards, `else if` conditions, and short-circuit `&&`/`||` branches into instrumented blocks, record pure LHS indexed writes in `ComplexityMetrics.memory_stores`, and record compound indexed updates in both `memory_loads` and `memory_stores`.
   - Implement `#![no_std]` atomic counters in [`metrics.rs`](../../crates/00_foundation/verified_engine/src/metrics.rs) (`AtomicU64` on 64-bit targets with 64-bit atomics, `AtomicUsize` on 32-bit targets) and remove `cfg_attr(feature = "std", ...)` wrappers around `#[verified_engine::verified]` across `math_commons` and `engine_opt`.
4. **`#![no_std]` `StaticTheoryDescriptor` and Dual-Mode `#[derive(Theory)]` (`scientific_metadata`, `verified_engine_macros`, `engine_opt`)**:
   - Add `#![cfg_attr(not(feature = "std"), no_std)]` to [`scientific_metadata/src/lib.rs`](../../crates/00_foundation/scientific_metadata/src/lib.rs), gate [`citation_registry`](../../crates/00_foundation/scientific_metadata/src/citation_registry.rs) and `TheoryDescribable` on `feature = "std"`, and introduce zero-allocation [`StaticTheoryDescriptor`](../../crates/00_foundation/scientific_metadata/src/theory.rs) and [`StaticTheoryDescribable`](../../crates/00_foundation/scientific_metadata/src/theory.rs) with `const` `&'static [(&'static str, ParameterConstraint)]` slices.
   - Update [`verified_engine_macros/src/theory.rs`](../../crates/00_foundation/verified_engine_macros/src/theory.rs) to emit `StaticTheoryDescribable` unconditionally alongside `std`-gated `TheoryDescribable`, and ungate `Theory` in [`verified_engine/src/lib.rs`](../../crates/00_foundation/verified_engine/src/lib.rs) and `StaticTheoryDescribable` on [`FitModel`](../../crates/02_engines/engine_opt/src/fit/mod.rs).

## Verification Commands

```bash
cargo run -p xtask -- check-no-std
cargo test --workspace --lib --tests --all-features
cargo test --doc --workspace --all-features
cargo run -p xtask -- lint-all
```

## Consequences

- **Positive**: Every `VerifiedEngine::run_verified` invocation is guaranteed to have an active global allocator hook, nested and multi-threaded verification scopes isolate locks and compute exact metric deltas without false aborts, and `#![no_std]` builds collect real complexity metrics and zero-allocation `StaticTheoryDescriptor` metadata.
- **Positive**: All existing `TheoryDescribable` signatures under `feature = "std"` and all `Certified` crate SemVer baselines remain intact without requiring a workspace version bump.
- **Neutral**: `ComplexityMetrics` gains an additive `#[serde(default)] pub memory_stores: u64` counter, and `api_baseline.json` is refreshed to record the additive `StaticTheoryDescriptor`, `StaticTheoryDescribable`, and `verified_engine` items.
