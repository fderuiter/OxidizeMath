# ADR 20261207: Bluestein `#![no_std]` Spectral Engine, Complex Jacobi & Francis Schur Solvers, and Adaptive Quadrature

## Status

Accepted

## Context

Prior to this decision, OxidizeMath omitted a dedicated Tier 2 spectral engine (`crates/02_engines/engine_spectral`), causing multiple workspace crates (`pure_math`, `domain_physics`, `domain_biology`, `domain_engineering`, and `math_explorer_gui`) to depend directly on `std`-bound `rustfft` and `quadrature` while duplicating Fourier, windowing, and Chirp Z-Transform logic across tiers:

1. **Fragmented Spectral Kernels & Domain Bugs**:
   - `domain_physics::physics::medical::optical_motion::processing` evaluated unpadded `IFFT(S1 * conj(S2))` without sample-rate or finiteness guards, inverting positive propagation delays (`+0.12 s` reported as `-0.12 s`) and suffering circular wrap-around aliasing.
   - `domain_physics::physics::mri::reconstruction_kspace` mapped centered display k-space indices back to raw DFT indices via forward shift `(idx + dim / 2) % dim` instead of inverse shift `(idx + dim - dim / 2) % dim`, displacing the zero-frequency DC bin on odd MRI grids (`5x5`, `33x33`).
   - `apps/math_explorer_gui` executed a standalone $\mathcal{O}(N^2)$ trigonometric DFT loop in `compute_coarse_fft_profile` contrary to [ADR 20261127](20261127-promote-gui-solvers-to-domain-crates.md).
2. **Tier Isolation & `#![no_std]` Portability**:
   - Under [ADR 20261127](20261127-enforce-tier-dag-and-kernel-promotion.md), [ADR 20261127 bare-metal gate](20261127-dynamic-no-std-bare-metal-ci-gate.md), and [ADR 20261202](20261202-canonical-five-tier-crate-layout-and-dag-gates.md), Tier 1 (`01_pure`) crates cannot depend upward on Tier 2 (`02_engines`), and Tier 1/2 mathematical substrates must compile on bare-metal `thumbv7em-none-eabihf` without `std` or `alloc` leakage under `--no-default-features --features serde`.
3. **Real-Only Linear Algebra Substrate**:
   - `engine_linalg` lacked `#![no_std]` complex Hermitian eigensolvers (needed by radar subspace MUSIC estimation) and general real non-symmetric Francis double-shift QR Schur eigensolvers (needed by epidemiological next-generation spectral radius $R_0 = \rho(F V^{-1})$ and dynamical stability analyzers).

## Decision

1. **Create `#![no_std]` Tier 2 `crates/02_engines/engine_spectral`**:
   - Implement generic `math_scalars::{RealField, ComplexField}` iterative radix-2 Cooley-Tukey and Rabiner, Schafer & Rader (1969) Bluestein chirp-convolution 1D and 2D FFTs/IFFTs over caller-owned `math_memory::SolverWorkspace` arenas (`default = []`, zero `std`/`alloc` activation under `--features serde`).
   - Provide packed Hermitian 1D and 2D `RFFT`/`IRFFT`, symmetric and periodic Hann/Blackman windows, Short-Time Fourier Transforms (`try_stft`, `try_stft_power`), orthogonal 1D Haar and Daubechies-4 (`db4`) discrete wavelets (`try_dwt_1d`, `try_idwt_1d`), even/odd-exact `fftshift_index` and `ifftshift_index`, arbitrary-spiral and zoom-band Bluestein Chirp Z-Transforms (`try_czt`, `try_czt_zoom_band`), zero-padded cross-correlation (`try_cross_correlate_real`, `try_estimate_time_delay`), and `#[non_exhaustive]` `SpectralError` implementing `math_diagnostics::Diagnostic`.
   - Delegate `engine_pde::fft` radix-2 transforms to `engine_spectral` and expose `WasmSpectralWorkspace` in `crates/04_bindings/oxidize_wasm`.
2. **Extend `#![no_std]` `engine_linalg` & `math_commons`**:
   - Add cyclic complex Hermitian Jacobi eigensolvers (`hermitian_eigen_jacobi`, `try_hermitian_eigen_jacobi`) and Householder Hessenberg + Francis implicit double-shift QR real Schur solvers (`real_schur_francis`, `real_eigenvalues_francis`) to [crates/02_engines/engine_linalg](../../crates/02_engines/engine_linalg/Cargo.toml).
   - Add zero-allocation stack-worklist adaptive 1D Clenshaw-Curtis ($N = 8 / N = 16$) and Gauss-Kronrod ($G_7\text{-}K_{15}$) quadrature plus shared `TransformError` and `SpectralTransform` definitions to [crates/01_pure/math_commons](../../crates/01_pure/math_commons/Cargo.toml).
3. **Kernel Promotions, Domain Bug Fixes & Dependency Removal**:
   - Promote `FastFourierTransform` and `SpectralAnalyzer2D` (`SpectralPeak2D`, `SpectralMode2D`) to `engine_spectral` and `eigen::{is_stable, natural_frequencies}` to `engine_linalg::nalgebra_ops::eigen`, re-exporting them seamlessly through [crates/04_bindings/oxidizemath/src/pure_math_facade.rs](../../crates/04_bindings/oxidizemath/src/pure_math_facade.rs) without upward Tier 1 -> Tier 2 dependencies, and refresh `api_baseline` via `--allow-breaking-certified`.
   - Promote `compute_coarse_fft_profile` from `apps/math_explorer_gui` to `domain_engineering::engineering::radar` over `engine_spectral`.
   - Fix optical motion delay estimation via `try_calculate_time_delay` over zero-padded $\operatorname{IFFT}(\overline{S_1} \cdot S_2)$ and replace MRI k-space `shift_idx` with `engine_spectral::ifftshift_index`.
   - Rewire MRI, Lenia, quantum DFT/QFT, radar CZT/MUSIC, epidemiology $R_0$, and GUI audio tests to `engine_spectral`, `engine_linalg`, and `math_commons`, removing `rustfft` and `quadrature` from root [Cargo.toml](../../Cargo.toml) and all workspace manifests.

## Consequences

- `rustfft` and `quadrature` are completely eliminated from the workspace dependency graph, reducing external crate surface and unifying all spectral transforms on a verified `#![no_std]` foundation.
- `engine_spectral`, `engine_linalg`, and `math_commons` pass `xtask check-no-std` across native and `thumbv7em-none-eabihf` bare-metal targets with zero heap allocations inside `SolverWorkspace`-backed transforms.
- `try_calculate_time_delay` recovers exact positive and negative lags (`+0.12 s` pulse lag, `+0.05 s` 1 Hz lag) while rejecting invalid sample rates, and `KSpaceReconWorkspace` preserves `>= 99.90 dB` DC keyhole PSNR on odd (`5x5`, `33x33`) and even (`32x32`) k-space grids.
