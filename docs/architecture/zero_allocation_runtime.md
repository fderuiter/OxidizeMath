# Zero-Allocation Runtime Guide

This document describes the zero-allocation runtime verification architecture in OxidizeMath.

## Purpose

High-integrity numerical simulations require deterministic execution and bounded latency. Uncontrolled dynamic memory allocations inside inner simulation loops introduce non-deterministic execution times, heap fragmentation, and out-of-memory panics.

To eliminate these risks, OxidizeMath enforces the NASA Power of 10 Rule 3: **Do not allocate dynamic memory after initialization**.

## Architectural Model

The verified runtime architecture uses two components:

1. **`VerifiedAllocator`**: A custom global allocator wrapper around the system allocator that monitors heap requests.
2. **`VerifiedEngine`**: An execution harness that controls verification mode and records complexity metrics.

```mermaid
sequenceDiagram
    autonumber
    participant App as Application / Test
    participant Engine as VerifiedEngine
    participant Alloc as VerifiedAllocator
    participant Code as Simulation Closure

    App->>Engine: run_verified(closure)
    Engine->>Engine: enable_verification()
    Engine->>Engine: reset_metrics()
    Engine->>Alloc: lock_allocations()
    Note over Alloc: MEMORY_LOCK = true

    Engine->>Code: Execute simulation closure
    alt Closure requests heap allocation
        Code->>Alloc: alloc() / realloc()
        Alloc-->>Code: runtime_violation! panic
    else Closure uses pre-allocated buffers
        Code-->>Engine: Return simulation result
    end

    Engine->>Alloc: unlock_allocations()
    Note over Alloc: MEMORY_LOCK = false
    Engine->>Engine: get_metrics()
    Engine->>Engine: disable_verification()
    Engine-->>App: (Result, ComplexityMetrics)
```

## Verification Mechanism

### Memory Lock State Machine

The module [`crates/verified_engine/src/allocator.rs`](../../crates/00_foundation/verified_engine/src/allocator.rs) defines the `MEMORY_LOCK` atomic flag:

- **Initialization Phase**: `MEMORY_LOCK` is `false`. Simulation setups allocate needed memory buffers, look-up tables, and state matrices.
- **Allocator Probe**: On first entry in unit and integration test binaries, `VerifiedEngine::run_verified` executes a `OnceLock` 1-byte probe allocation before arming `MEMORY_LOCK` to verify that `VerifiedAllocator` is installed as `#[global_allocator]` (standalone `rustdoc` doctest binaries are exempted automatically so documentation snippets remain concise).
- **Verification Phase**: `lock_allocations()` sets `MEMORY_LOCK` to `true` and resets thread-local allocation counters. Any subsequent call to `alloc`, `alloc_zeroed`, or `realloc` immediately triggers a `runtime_violation!` panic when verification is enabled.
- **Teardown Phase**: `unlock_allocations()` resets `MEMORY_LOCK` to `false` to permit normal deallocation.
- **AST Gate (`alloc_ok`)**: Static verification (`unified_verification batch-ast`) rejects test files invoking `run_verified` or `lock_allocations` without `#[global_allocator]` and requires cold-path constructors, arena builders, or formatters marked `#[verified]` to declare an explicit `#[verified(alloc_ok = "<reason>")]` justification (see [ADR 20261201](../adr/20261201-allocator-probes-scratch-and-security-gates.md)).

### Complexity Metrics

When the opt-in `runtime-metrics` Cargo feature is enabled on `verified_engine` (or `oxidizemath`)—as in `scientific_verification` and crate `[dev-dependencies]`—`#[verified]` instruments non-`const` functions to record arithmetic and memory complexity during verified execution (see [ADR 20261201](../adr/20261201-gate-verified-runtime-metrics.md)). In default production builds, `#[verified]` still enforces NASA Power of 10 static checks and `VerifiedAllocator` still traps dynamic heap allocations inside `VerifiedEngine::run_verified`, while omitting counter branches so LLVM SIMD auto-vectorization operates unimpeded:

| Metric | Field | Description |
| :--- | :--- | :--- |
| Arithmetic Operations | `ComplexityMetrics.arithmetic_ops` | Counter of floating-point operations executed (`runtime-metrics` feature). |
| Memory Loads | `ComplexityMetrics.memory_loads` | Counter of memory reads recorded in critical paths (`runtime-metrics` feature). |
| Function Calls | `ComplexityMetrics.function_calls` | Counter of internal solver invocations (`runtime-metrics` feature). |
| Heap Allocations | `ComplexityMetrics.heap_allocations` | Thread-local count of heap allocations observed by `VerifiedAllocator` (all `std` builds). |
| Allocated Bytes | `ComplexityMetrics.allocated_bytes` | Thread-local byte total of heap requests observed by `VerifiedAllocator` (all `std` builds). |

## Code Example

The following code example shows how to run computation inside the verified runtime:

```rust
use verified_engine::engine::VerifiedEngine;

// 1. Pre-allocate all memory before entering verified execution
let mut preallocated_buffer = Vec::with_capacity(100);
for i in 0..100 {
    preallocated_buffer.push(i as f64);
}

// 2. Execute verified numerical computation without heap allocation
let (total, metrics) = VerifiedEngine::run_verified(|| {
    let mut sum = 0.0;
    for &val in &preallocated_buffer {
        sum += val;
    }
    sum
});

assert_eq!(total, 4950.0);
assert_eq!(metrics.arithmetic_ops, 0);
```

## Best Practices for Contributors

To comply with zero-allocation constraints in core simulation code:

1. **Pre-allocate Collections**: Always construct vectors with `Vec::with_capacity(n)`.
2. **Reuse Scratch Buffers**: Pass mutable references to existing storage buffers rather than returning newly allocated instances.
3. **Avoid Dynamic Formatting**: Avoid `format!` or string concatenations in inner loops.
4. **Use Fixed Arrays**: Use stack-allocated arrays (`[T; N]`) or static matrices (`SMatrix`) when array dimensions are fixed at compile time. For example, [`SonificationFrame`](../../apps/math_explorer_gui/src/audio/frame.rs) stores 8 polyphonic voice descriptors and 8-partial Fourier `HarmonicWeights` entirely on the stack (`Copy`), and [`OfflinePcmSynthesizer`](../../apps/math_explorer_gui/src/audio/synth.rs) pre-allocates its stereo PCM buffer once during initialization so 1,000-step acoustic extraction and synthesis loops execute with zero dynamic allocations under `VerifiedEngine::run_verified` (see [ADR 0040](../adr/0040-dual-backend-web-audio-sonification.md)).
5. **Share Heterogeneous Scratch via `math_memory`**: Use [`ByteArena`](../../crates/00_foundation/math_memory/src/arena.rs), [`OwnedByteArena`](../../crates/00_foundation/math_memory/src/owned.rs), and [`SolverWorkspace`](../../crates/00_foundation/math_memory/src/workspace.rs) to carve aligned `usize`, `u64`, `f32`, `f64`, `Complex<T>`, [`FlagSlice`](../../crates/00_foundation/math_memory/src/views.rs), and [`BitSlice`](../../crates/00_foundation/math_memory/src/views.rs) views from a single pre-allocated buffer via scoped `reborrow` frames without `unsafe` code (see [ADR 20261126](../adr/20261126-bytemuck-byte-arena-and-solver-workspaces.md)).

## Time-Travel Sub-Step Replay

Opt-in `SimulationRunner` and `UnifiedModel` implementations support deterministic timeline scrubbing via a bounded `2 MiB` (`MAX_CHECKPOINT_RING_BYTES`) periodic keyframe ring (`K = 1` for compact ODE runners, `K = 16` for 2D reaction-diffusion grids):

- **Keyframe Capture**: Periodic snapshots (`capture_checkpoint`) run only at keyframe boundaries (`step % K == 0`) outside inner sub-step replay loops, evicting the oldest keyframe whenever retained ring usage would exceed `2 MiB`.
- **Zero-Allocation Sub-Step Replay**: Seeking to `target_step` restores the nearest preceding keyframe (`step_kf <= target_step`) into pre-allocated runner buffers (`copy_from_slice` for 2D fields, pre-sized `VecDeque` ring histories for ODE traces) and executes `target_step - step_kf` deterministic `replay_step` advances using stack-resident parameter epochs (`CheckpointParams::Scalars`) and cloned `OxidizeRng` streams—producing zero heap allocations under `VerifiedEngine::run_verified`.

## Related References

- Verified engine entry point: [`crates/verified_engine/src/lib.rs`](../../crates/00_foundation/verified_engine/src/lib.rs)
- Verified allocator implementation: [`crates/verified_engine/src/allocator.rs`](../../crates/00_foundation/verified_engine/src/allocator.rs)
- Verified engine execution harness: [`crates/verified_engine/src/engine.rs`](../../crates/00_foundation/verified_engine/src/engine.rs)
- Metrics tracking implementation: [`crates/verified_engine/src/metrics.rs`](../../crates/00_foundation/verified_engine/src/metrics.rs)
- [System Overview](system_overview.md)
