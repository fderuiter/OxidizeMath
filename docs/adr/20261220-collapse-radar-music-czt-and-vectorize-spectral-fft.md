# ADR: Collapse Radar MUSIC CZTs and Vectorize Spectral Radix-2 FFTs

## Status

Accepted (2026-12-20)

## Context

In `domain_engineering`, `MusicEstimator::compute_spectrum` evaluated `CompactSubspace::evaluate_range_sweep_bluestein` by invoking `engine_spectral::try_czt` once per orthonormal basis vector ($r = \min(P, N - P)$ CZTs, i.e., $3r$ radix-2 FFTs per sweep), rebuilding the Bluestein convolution kernel and allocating ~746 KiB of scratch memory (`OwnedByteArena`, `proj_norm_sq`, and `col_czt`) on every call. In `engine_spectral`, `butterflies_complex` and `butterflies_interleaved` in `radix2.rs` used a loop-carried twiddle recurrence with conditional inner-loop `sin_cos` calls and unspecialized `len = 2` and `len = 4` stages, blocking LLVM auto-vectorization across radar MUSIC, MRI reconstruction (`domain_medical_physics`), and Lenia (`domain_biology`). As a result, `bench_music` took ~618 ms (100 sweeps of 10,001 bins).

## Decision

1. **Specialize and vectorize radix-2 FFT butterflies in `crates/02_engines/engine_spectral/src/radix2.rs`**:
   - Add multiplication-free `stage_len2_complex`, `stage_len4_complex`, `stage_len2_interleaved`, and `stage_len4_interleaved` stages with `inverse` branched outside the loop.
   - Replace the inner-loop serial twiddle recurrence and conditional `sin_cos` calls in `len >= 8` stages with stack-tiled twiddle arrays (`TWIDDLE_TILE = 16`) computed once per tile outside the chunk loop, iterating non-aliasing `split_at_mut` slices so LLVM auto-vectorizes in portable Rust without external FFT crates or `unsafe` SIMD intrinsics.
2. **Add a `#![no_std]`-compatible reusable CZT plan API in `crates/02_engines/engine_spectral/src/czt_plan.rs`** (re-exported from `engine_spectral::czt` and `engine_spectral`):
   - Provide `czt_plan_storage_len`, `czt_plan_workspace_bytes`, and `CztPlanRef<'a, T>` over caller-provided storage and `SolverWorkspace` buffers for `#![no_std]` zero-allocation execution.
   - Provide `#[cfg(feature = "alloc")] CztPlan<T>` owning a single contiguous backing `Vec<T>` and delegating `execute` to `CztPlanRef::execute`.
   - Precompute the forward-FFT Bluestein convolution kernel and pre/post chirp tables using Veltkamp-split quadratic angle reduction modulo $2\pi$ so repeated executions run only 2 radix-2 FFTs (1 forward + 1 inverse) with zero trigonometric evaluations and full machine precision.
3. **Collapse radar MUSIC sweeps to a single cached autocorrelation CZT in `crates/03_domains/domain_engineering/src/engineering/radar/super_resolution.rs`**:
   - Precompute the DC trace $c_0 = \sum_{j,p} |u_{j,p}|^2$ and length-$N$ Hermitian projection autocorrelation vector $\tilde{c}_d = 2 \sum_j \sum_{p=d}^{N-1} u_{j,p} \overline{u_{j,p-d}}$ inside `CompactSubspace` when `MusicEstimator::extract_compact_subspace` builds the basis.
   - Cache `CztPlan<f64>`, `OwnedByteArena`, and the complex output buffer behind `std::sync::Mutex<Option<CachedCztSweep>>` inside `MusicEstimator` (preserving `compute_spectrum(&self, ...)` and `MusicEstimator: Send + Sync`), invalidating and rebuilding only when `(n, num_bins, a_start, w_step)` changes.
   - Replace the per-basis-vector `try_czt` loop and `proj_norm_sq` allocation with one `plan.execute(&self.autocorr, ...)` call, reading `autocorr_dc + val.re` directly while retaining `evaluate_range_sweep_direct` for $\le 16$ bins and non-finite inputs.
   - Move `super_resolution` unit tests to sibling `super_resolution_tests.rs` to stay under the 500-line file ceiling.

## Consequences

- `bench_music` (100 sweeps of 10,001 range bins) drops from ~618.4 ms to ~116.5 ms median (~5.3x speedup), executing 1 CZT (2 radix-2 FFTs) per sweep with zero per-sweep scratch allocations after warmup.
- All existing public signatures in `engine_spectral` and `domain_engineering` remain unchanged; additive `CztPlanRef`, `CztPlan`, `czt_plan_storage_len`, and `czt_plan_workspace_bytes` are recorded in `apps/unified_verification/api_baseline/` shards.
- `#![no_std]` compilation, `VerifiedAllocator` zero-allocation proofs, and all radar MUSIC, CZT, MRI reconstruction (`domain_medical_physics`), and Lenia (`domain_biology`) tests pass without regression.
