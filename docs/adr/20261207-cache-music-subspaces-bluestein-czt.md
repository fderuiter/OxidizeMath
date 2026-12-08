# ADR 20261207: Cache MUSIC Subspaces and Accelerate Uniform Sweeps with Bluestein CZT

## Status

Accepted

## Context

`MusicEstimator::compute_spectrum` in `crates/03_domains/domain_engineering/src/engineering/radar/super_resolution.rs` previously re-accumulated $K$ outer-product matrices (`snap * snap.adjoint()`), re-ran `engine_linalg::hermitian_eigen_jacobi`, and evaluated uniform range sweeps with per-bin `sin_cos`, serial steering-vector recurrences, and `a_vec.norm_squared()` on every query. Under repeated static queries (`bench_music` with $N = 64, K = 20, P = 2, M = 10{,}001$), repeated eigensolves and $O(M \cdot N \cdot \min(P, N - P))$ sweep loops dominated runtime.

In parallel:
1. `engine_spectral::czt::try_czt` evaluated unit-circle Bluestein chirp factors via per-element `sin_cos` calls across kernel, input, and post-chirp loops.
2. `RadarPipeline` in `apps/math_explorer_gui/src/tabs/medical/radar_gating/` constructed a fresh `MusicEstimator` on every `refresh_spectra_only` / `rebuild_all` call.

## Decision

1. **`OnceLock<CompactSubspace>` Subspace Cache & In-Place Hermitian Sum**:
   - Store a running row-major Hermitian sum (`covariance_sum: Vec<Complex<f64>>`) and `cached_subspace: std::sync::OnceLock<CompactSubspace>` inside `MusicEstimator`, preserving `Send + Sync` and `&self` queries on `compute_spectrum`.
   - In `MusicEstimator::add_snapshot`, invalidate `cached_subspace` via `OnceLock::take()`, reuse evicted snapshot buffers, and update `covariance_sum` in place via upper-triangular + conjugate-mirrored outer-product accumulation (rebuilding in place if a non-finite snapshot is evicted).
2. **Bluestein CZT Uniform Range Sweeps & Analytical Steering Norm**:
   - In `CompactSubspace::evaluate_range_sweep`, evaluate uniform sweeps with `num_bins > 16` via `engine_spectral::try_czt` over a single reused `OwnedByteArena`, exploiting $|e_j^H a(r_m)|^2 = |\sum_k e_{j,k} e^{-i(\alpha_0 + m\Delta\alpha)k}|^2$ to reduce sweep complexity to $O(\min(P, N - P) (N + M) \log(N + M))$.
   - Retain direct phasor recurrence (`evaluate_range_sweep_direct`) for tiny sweeps ($\le 16$ bins) and non-finite fallbacks, replacing `a_vec.norm_squared()` with the exact analytical unit-circle norm $N$.
3. **Second-Difference Phasor Recurrence for Unit-Circle Bluestein Chirps**:
   - Add `UnitChirpRecurrence` and `UnitLinearRecurrence` (re-anchored every 16 steps to keep accumulated phase error near machine epsilon even at sharp MUSIC peaks) inside `crates/02_engines/engine_spectral/src/czt.rs`, accelerating both `chirp_z_transform` and MUSIC sweeps under `#![no_std]`.
4. **GUI `MusicEstimatorCache` Reuse**:
   - Store `MusicEstimatorCache` (keyed by bit-exact snapshot-determining parameters) on `RadarPipeline` so `RadarGatingTool` reuses the estimator across scatterer drags and skips snapshot re-ingestion and eigensolves when only sweep resolution changes.

## Consequences

- `bench_music` (100 iterations of 10,001-bin sweeps) drops from ~3,995 ms to ~620 ms while preserving `1e-9` parity with dense reference spectra, `NaN` detection, and exact peak clamping.
- All public signatures in `domain_engineering` and `engine_spectral` remain unchanged (zero `api_baseline` drift), `engine_spectral` preserves `#![no_std]` zero-heap-allocation execution, and all source files remain within 500 lines and 60 lines/function.
