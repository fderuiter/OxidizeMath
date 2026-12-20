# ADR: Vectorize Ising Red-Black Sweep with u32 LUT and Lazy Lemire Sampling

## Status

Accepted (2026-12-20)

## Context

In `domain_physics::physics::stat_mech::ising`, `SpinLattice::sweep_red_black_unpinned` invoked scalar `try_flip_site_4` with conditional `rng.next_u64()` draws that prevented SIMD auto-vectorization. Meanwhile, `SpinLattice::metropolis_step` and `evolve_random_sites` performed per-step 32-bit/64-bit hardware divisions to decode `(x, y)` coordinates, consumed 64-bit `ChaCha8Rng` draws for Metropolis acceptance, and called `math_rng::try_sample_bounded_u64` which unconditionally executed a 64-bit modulo (`upper.wrapping_neg() % upper`) before the Lemire multiplication. On `bench_ising_custom` (100x100 lattice, 10M `metropolis_step` calls + 10M batched `evolve` updates), these bottlenecks took ~558 ms total.

## Decision

1. **Lazy Lemire modulo in `crates/00_foundation/math_rng/src/scalar.rs`**:
   - Update `try_sample_bounded_u64` to compute `prod = (rng.next_u64() as u128) * (upper as u128)` first and compute `upper.wrapping_neg() % upper` only on the rare rejection branch when `(prod as u64) < upper`, preserving bit-identical output and draw counts.
2. **Precomputed `WidthDivisor` and `[[u32; 5]; 2]` Metropolis LUT in `crates/03_domains/domain_physics/src/physics/stat_mech/ising.rs`**:
   - Add crate-internal `WidthDivisor` storing a precomputed 64-bit reciprocal `(u64::MAX / width) + 1` for `2 <= width <= u32::MAX`, with safe handling for `width == 0`, `width == 1`, and `count > u32::MAX` fallback.
   - Replace the private `[[u64; 5]; 2]` Metropolis table with `metropolis_lut_u32: [[u32; 5]; 2]`, updating `metropolis_step` and `evolve_random_sites` to decode `(x, y)` via `WidthDivisor::decode_xy` and accept flips using `rng.next_u32()`.
3. **Chunked branchless red-black sweeps in `crates/03_domains/domain_physics/src/physics/stat_mech/ising/sweep.rs` and `evolution.rs`**:
   - Extract small `#[inline]` sweep helpers into private `ising/sweep.rs` (keeping `evolution.rs` under the 500-line ceiling).
   - Process interior stride-2 sites in chunks of up to 32 using stack-allocated `[u32; 32]` buffers filled via `rng.fill_bytes` (preserving `#![no_std]` and zero heap allocations under `VerifiedAllocator`) and branchless acceptance `((thresh == u32::MAX) | (r < thresh))` across each chunk.

## Consequences

- `bench_ising_custom` drops from ~558.3 ms median (`metropolis_step` 389.0 ms, `evolve` 169.8 ms) to ~364.6 ms median (`metropolis_step` 252.3 ms, `evolve` 112.6 ms), a ~1.53x end-to-end speedup.
- All public APIs in `math_rng` and `domain_physics`, `spins()` row-major layout, `OxidizeRng` streams, `#![no_std]` compatibility, and zero-allocation guarantees remain unchanged.
