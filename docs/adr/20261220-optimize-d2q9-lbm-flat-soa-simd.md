# ADR: Optimize D2Q9 LBM Math and Flat SoA Kernel for SIMD Vectorization

## Status

Accepted (2026-12-20)

## Context

In `engine_pde::lbm`, D2Q9 macroscopic density division used a branching `if rho > 0.0` check, `d2q9_equilibrium` repeated quadratic terms across opposite velocity pairs, `d2q9_bgk_collide` recomputed `1.0 / tau` per cell, and `D2Q9BgkStepper::step_soa` evaluated `(rho + ux + uy).is_finite()` on every cell. In `domain_physics`, `LatticeState` stored `f` and `f_new` as `[Vec<f64>; Q]` (18 separate heap allocations for D2Q9 plus `rho`, `ux`, and `uy`), forcing `step_d2q9_clean_row` to track 21 independent slice pointers, spill registers, and check `is_finite()` per cell. This blocked LLVM auto-vectorization and made `bench_lbm_custom` account for ~20.9% of the domain benchmark suite.

## Decision

1. **Branchless macroscopic and precomputed-`omega` BGK collision helpers in `crates/02_engines/engine_pde/src/lbm.rs`**:
   - Add `pub fn d2q9_macroscopic_branchless(f: &[f64; 9]) -> (f64, f64, f64)` using a branchless positive-density mask and `safe_rho` clamped at `f64::MIN_POSITIVE` so `rho <= 0.0` returns `(0.0, 0.0, 0.0)` without `NaN` while `NaN` and `±inf` remain non-finite. Delegate `d2q9_macroscopic` to it.
   - Factor shared quadratic terms across opposite velocity pairs `(1, 3)`, `(2, 4)`, `(5, 7)`, and `(6, 8)` in `d2q9_equilibrium`.
   - Add `pub fn d2q9_bgk_collide_omega(f: &mut [f64; 9], omega: f64) -> (f64, f64, f64)` precomputing `1.0 - omega` and `omega`-scaled weights with opposite-pair factoring, and delegate `d2q9_bgk_collide` to it.
   - Update `D2Q9BgkStepper::step_soa` to hoist `omega = 1.0 / self.tau` outside the grid loop and replace per-cell `is_finite()` with a per-row finite accumulator.
   - Re-export `d2q9_bgk_collide_omega` and `d2q9_macroscopic_branchless` in `crates/02_engines/engine_pde/src/lib.rs`.
2. **Flat contiguous SoA distribution buffers in `crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/state.rs`**:
   - Convert crate-internal `LatticeState::f` and `LatticeState::f_new` from `[Vec<f64>; Q]` to flat `Vec<f64>` buffers of length `Q * cells`, updating plane indexing helpers and crate-internal consumers (`algorithms.rs`, `algorithms_generic.rs`, `forces.rs`, `aerodynamics.rs`, `tests.rs`).
3. **BGK-specialized SIMD clean-row kernel in `crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/algorithms_d2q9.rs`**:
   - Add a backwards-compatible default method `CollisionModel::bgk_tau(&self) -> Option<f64>` (returning `Some(self.tau)` on `BgkCollision` and `None` by default) so `step_d2q9_fused` computes `omega = 1.0 / tau` once per step while preserving dynamic `tau` mutation and custom `CollisionModel` fallbacks.
   - Index flat `f` and `f_new` with shared `cells` stride, process interior cells in contiguous 2-cell chunks via `as_chunks::<2>()` / `as_chunks_mut::<2>()` to trigger LLVM 128-bit SIMD SLP vectorization (`cmpltpd`, `maxpd`, `divpd`), and replace per-cell `is_finite()` with a row-level `finite_acc` sum checked once per row.

## Consequences

- `bench_lbm_custom` (100x100 D2Q9, 2,000 steps) drops from ~778.6 ms to ~440.8 ms median (~1.77x speedup) with 88 packed SIMD `f64x2` instructions in the clean-row hot loop.
- All existing public signatures on `LatticeBoltzmann`, `LatticeState`, `BgkCollision`, and `engine_pde::lbm` remain unchanged; additive `d2q9_macroscopic_branchless`, `d2q9_bgk_collide_omega`, and default `CollisionModel::bgk_tau` are recorded in `api_baseline/` shards.
- `#![no_std]` and zero-allocation guarantees in `engine_pde` and `domain_physics` remain intact.
