# 20261207: Stencil Sweeps, Incremental CSR Fields, and Log-Posterior Potts MRF

## Status

Accepted

## Context

Profiling of statistical mechanics and cortical MRI segmentation hot paths revealed four recurring bottlenecks across native and WebAssembly targets:

1. `SpinLattice` allocated a `Vec<[usize; 4]>` neighbor table (320 KiB on `100x100` lattices, overflowing the 32 KiB L1 data cache), omitted `#[inline]` on `metropolis_step`, recomputed Boltzmann `exp()` per trial, and rebuilt Fermi lookup tables on every call.
2. `GraphSpinSystem::evolve` and `evolve_fermi_game` rescanned CSR adjacency rows on every trial even when low-temperature flips were rejected.
3. `domain_medicine::medicine::freesurfer::segmentation` recomputed Gaussian and Potts `exp()` terms on every checkerboard ICM sweep and checked parity per voxel instead of stepping active parity by stride 2.
4. `IsingRunner::get_snapshot` and `IsingModelTool` scanned `100x100` spins across five separate passes per frame and sliced worker evolution into 512-trial chunks.

## Decision

1. Split `domain_physics::physics::stat_mech::ising` with standard `mod evolution` (`ising/evolution.rs`), drop the `neighbors` table, cache stack-resident `u64` threshold tables (`2x5` Metropolis and `2x5x5` Fermi) for `OxidizeRng::next_u64()`, run L1-resident red-black parity stencil sweeps on even 2D grids (with random-site fallback on odd/1D grids), and inline `SpinLattice::metropolis_step` with `bounded_usize` and `wrapping_neg()`.
2. Maintain `local_fields`, `coop_weight_sum`, and `pos_weight_sum` on `GraphSpinSystem`, reading them in $O(1)$ per trial and scattering CSR deltas only on accepted flips while preserving bit-exact trajectories for identical `OxidizeRng` seeds.
3. Precompute stack-resident `inv_two_var` and `log_norm_prior` arrays once per `mrf_segment_volume` call, evaluate ICM sweeps in log-posterior space with zero inner-loop `exp()` calls and stride-2 parity stepping, and compute `mrf_voxel_posteriors` via numerically stable log-sum-exp with uniform fallback on underflow.
4. Fuse spin encoding, theme pixel coloring, uniform/staggered magnetizations, and Hamiltonian energy into a single pass in `IsingRunner::get_snapshot`, raise `ISING_SLICE_TRIAL_CHUNK` to `4_096`, and read precomputed magnetizations and matching-theme pixels directly in `IsingModelTool`.

## Consequences

- Zero public API signatures change across `domain_physics` and `domain_medicine`; `api_baseline/*.json` remain untouched.
- Zero dynamic heap allocations occur inside `#[verified]` hot loops under `VerifiedEngine::run_verified`.
- All source files stay within the 500-line ceiling and all functions within the 60-line ceiling.
