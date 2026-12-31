# ADR: Single-Pass 4-Wide D2Q9 Clean-Row Kernel in `engine_pde` and `domain_physics`

## Status

Accepted (2026-12-31)

## Context

In `crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/algorithms_d2q9.rs`, `step_d2q9_clean_row_with` was marked `#[inline(never)]`, re-sliced all 9 source planes and called `chunks_exact_mut(cells)` on every interior row (emitting per-row prologue bounds/overflow checks and hardware integer divisions under `overflow-checks = true`), processed only 2 cells per iteration via `as_chunks::<2>()` (capping vectorization at 128-bit SSE2 with stack spills and a scalar plane-8 fallback), and ran a second zipped finiteness pass over each row. Meanwhile, `D2Q9BgkStepper::step_soa` in `crates/02_engines/engine_pde/src/lbm.rs` lacked an interior clean-row fast path and invoked `pull_cell` with `rem_euclid` per cell while sitting at 496 lines near the 500-line file-length ceiling.

## Decision

1. **Shared `#![no_std]` zero-allocation 4-wide (`[f64; 4]`) D2Q9 BGK clean-row kernel (`crates/02_engines/engine_pde/src/lbm_kernels.rs`)**:
   - Add `lbm_kernels.rs` wired into `crates/02_engines/engine_pde/src/lib.rs` and re-export `d2q9_bgk_step_clean_rows` from `engine_pde::lbm` and the crate root.
   - Validate buffer lengths once and split the 9 contiguous SoA source and destination planes once per contiguous row run (avoiding per-row `chunks_exact_mut(cells)` divisions).
   - Process interior cells in 4-wide `[f64; 4]` chunks with incremental symmetric pair stores `(0)`, `(1, 3)`, `(2, 4)`, `(5, 7)`, and `(6, 8)` plus a scalar tail for `inner % 4 != 0`, folding finiteness accumulation (`finite_acc += rho + ux + uy`) directly into the single collision pass.
   - Add an optional `#[cfg(all(feature = "std", target_arch = "x86_64"))]` runtime AVX2+FMA dispatch guarded by `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")` over the same safe 4-wide loop.
2. **Interior clean-row fast path in `D2Q9BgkStepper::step_soa` (`crates/02_engines/engine_pde/src/lbm.rs`)**:
   - Dispatch unforced, obstacle-free grids with `width > 2 && height > 2` to `d2q9_bgk_step_clean_rows` for interior rows `1..height - 1` (`x in 1..width - 1`) while retaining `pull_cell` for boundaries, forced flows, and obstacle grids.
   - Keep `lbm.rs` and `lbm_kernels.rs` below the 500-line file ceiling and all functions within the 60-line Clippy ceiling.
3. **Hoist checks and dispatch contiguous clean-row runs in `domain_physics` (`algorithms_d2q9.rs`)**:
   - Validate flat SoA and macroscopic slice lengths once in `step_d2q9_fused`, remove `#[inline(never)]` per-row reslicing and `chunks_exact_mut(cells)`, dispatch maximal contiguous BGK clean-row runs directly to `engine_pde::lbm::d2q9_bgk_step_clean_rows`, and fold finiteness checks inline in the generic `CollisionModel` clean-row path.

## Consequences

- `bench_lbm_custom` (100x100 D2Q9, 2,000 steps) improves from 511.32 ms median baseline to ~288 ms (~1.77x speedup) with identical density checksum (`10000.000000`).
- Preserves all existing public APIs, `#![no_std]`, `wasm32`, and `#[verified_engine::verified]` zero-allocation guarantees; additive `d2q9_bgk_step_clean_rows` is recorded in `apps/unified_verification/api_baseline/` shards.
- Regression tests cover `inner % 4` remainders `0..3`, `width <= 2` / `height <= 2` edge cases, `NaN`/`±Inf` propagation in both vector and tail lanes, mixed obstacle-adjacent and clean rows, and `LbmBoundaryY::Periodic` vs `BounceBack` parity.
