# Verified Engine

Zero-allocation runtime verification, NASA Power of 10 enforcement, and execution complexity tracking.

## 1. Overview & Architecture

The `verified_engine` crate provides runtime infrastructure for enforcing high-integrity scientific computation standards across the OxidizeMath ecosystem. It implements execution guards and complexity metric monitors that validate safety invariants during model evaluation.

In mission-critical mathematical modeling, computational kernels must avoid non-deterministic execution times and unbounded resource allocation. `verified_engine` implements NASA Power of 10 safety guidelines (specifically Rule 3: elimination of post-initialization dynamic heap allocations) by establishing allocation barriers around simulation loops.

### Module Structure

- **`allocator`**: Custom memory management hooks, `OnceLock` installation probes, and thread-local allocation counters.
  - `lock_allocations`: Engages post-initialization allocation lockouts and resets thread-local allocation counters to detect unintended heap allocations in critical calculation loops.
  - `unlock_allocations`: Disengages allocation lockouts upon exiting verified execution blocks.
- **`engine`**: The `VerifiedEngine` execution harness.
  - `run_verified`: Probes `VerifiedAllocator` installation in unit/integration test binaries, executes computational closures inside memory-locked contexts (enforcing `VerifiedAllocator` heap traps in all `std` builds), and returns the result alongside execution metrics.
  - `register_cpp_dependency`: Records external native dependencies for traceability compliance.
- **`metrics`**: Execution telemetry and opt-in complexity tracking counters (`runtime-metrics` feature).
  - `ComplexityMetrics`: Unconditionally records thread-local `heap_allocations` and `allocated_bytes` observed by `VerifiedAllocator` under `std`, and captures `function_calls`, `arithmetic_ops`, `memory_loads`, and `memory_stores` (in both `std` thread-local and `#![no_std]` atomic modes) when `verified_engine/runtime-metrics` is enabled during test and certification runs, while compiling out counter branches in default production builds.

---

## 2. Developer Instructions

### Executing Verified Invariant Checks

Install `VerifiedAllocator` via `#[global_allocator]`, wrap critical computation steps inside `VerifiedEngine::run_verified`, and instrument functions with `#[verified]`:

```rust
# #[cfg(feature = "std")]
use verified_engine::allocator::VerifiedAllocator;
# #[cfg(feature = "std")]
use verified_engine::engine::VerifiedEngine;
use verified_engine::verified;

# #[cfg(feature = "std")]
#[global_allocator]
static ALLOC: VerifiedAllocator = VerifiedAllocator;

/// Compute kinetic energy using verified runtime instrumentation.
#[verified]
fn compute_kinetic_energy(mass: f64, velocity: f64) -> f64 {
    0.5 * mass * velocity * velocity
}

# #[cfg(feature = "std")]
# {
// Run the calculation inside the verified execution harness
let (energy, metrics) = VerifiedEngine::run_verified(|| {
    compute_kinetic_energy(2.0, 3.0)
});

assert_eq!(energy, 9.0);
assert!(metrics.function_calls >= 1);
# }
# #[cfg(not(feature = "std"))]
# assert_eq!(compute_kinetic_energy(2.0, 3.0), 9.0);
```

---

## 3. Ecosystem Integration

All domain simulation crates (`domain_physics`, `domain_biology`, `domain_applied`) execute their core calculation routines under the supervision of `verified_engine`, ensuring consistent reliability and verifiable computational bounds throughout the workspace.
