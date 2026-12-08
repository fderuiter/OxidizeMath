# ADR 20261208: Fix Spectral Engine Preallocation, Kaiser Stability, Delay Ties, and 2D Peaks

## Status

Accepted

## Context

Four localized numerical and capacity defects in `crates/02_engines/engine_spectral` broke valid inputs:

- `FastFourierTransform::with_capacity` and `ensure_capacity` called `fft_1d_workspace_bytes`, which returns `0` bytes for power-of-two lengths. Preallocating with a power-of-two maximum (e.g. `64`) left zero scratch for smaller non-power-of-two transforms (e.g. `63` or `17`) executed via zero-allocation `forward_into` and `inverse_into`.
- `bessel_i0` in `windows.rs` truncated at 32 power-series terms and `kaiser_weight` divided unscaled $I_0(\beta\sqrt{1 - u^2}) / I_0(\beta)$, overflowing to `NaN` for large $\beta$ in both `f32` and `f64`, while `try_fill_kaiser_window` and `try_apply_kaiser_window_inplace` did not reject non-finite $\beta$.
- `try_estimate_time_delay` in `correlation.rs` clamped `tie_margin` with `.max(T::ONE)`, suppressing valid negative-lag correlation peaks on low-amplitude signals.
- `SpectralAnalyzer2D` in `analyzer2d.rs` hardcoded inconsistent DC exclusion radii squared (`<= 4` in `top_peaks`/`is_non_dc_local_max` and `<= 1` in `extract_top_modes`/`is_upper_local_maximum`), hiding fundamental modes ($k_x^2 + k_y^2 \in \{1, 2, 4\}$) and failing on small grids.

## Decision

1. **Worst-Case 1D Scratch Preallocation (`bluestein.rs`, `discrete_fft.rs`, `lib.rs`)**:
   - Add and re-export `fft_1d_max_workspace_bytes<T: RealField>(max_len: usize) -> usize`, returning `0` for `max_len <= 2`, `fft_1d_workspace_bytes::<T>(max_len - 1)` when `max_len` is a power of two, and `fft_1d_workspace_bytes::<T>(max_len)` otherwise.
   - Update `FastFourierTransform::ensure_capacity` to allocate `fft_1d_max_workspace_bytes::<f64>(max_len)` while keeping `ensure_scratch` exact for single-length `forward`/`inverse` calls.
2. **Exponentially Scaled Bessel Evaluation & Finiteness Guards (`windows.rs`)**:
   - Replace `bessel_i0` with `bessel_i0e` computing $e^{-|x|} I_0(x)$ via `RealField` operations only (convergent power series for $|x| \le 15$, Hankel asymptotic expansion for $|x| > 15$).
   - Update `kaiser_weight` to compute `(beta_abs * rad - beta_abs).exp() * (bessel_i0e(beta_abs * rad) / bessel_i0e(beta_abs))` and return `T::ZERO` for non-finite `beta`.
   - Reject non-finite `beta` with `SpectralError::NonFiniteInput` in `try_fill_kaiser_window` and `try_apply_kaiser_window_inplace` before mutating slices.
3. **Scale-Invariant Time-Delay Tie Margin (`correlation.rs`)**:
   - Remove `.max(T::ONE)` from `tie_margin` in `try_estimate_time_delay`, using `T::from_f64(64.0) * T::EPSILON * best_val.abs()`.
4. **Unified Configurable 2D DC Exclusion (`analyzer2d.rs`)**:
   - Add `dc_exclusion_radius_sq: isize` (defaulting to `0`) and `SpectralAnalyzer2D::set_dc_exclusion_radius_sq(&mut self, radius_sq: isize)` (clamping to `>= 0`).
   - Replace hardcoded `<= 4` and `<= 1` checks in `top_peaks`, `is_non_dc_local_max`, `extract_top_modes`, and `is_upper_local_maximum` with `<= self.dc_exclusion_radius_sq`.

## Consequences

- **Positive**: Preallocated arbitrary-length FFTs, large-beta Kaiser windows, low-amplitude time-delay estimation, and fundamental 2D mode extraction on small grids all work accurately with `#![no_std]` compatibility and zero-allocation hot loops preserved.
- **API Baseline**: Adds two backwards-compatible public API items (`engine_spectral::fft_1d_max_workspace_bytes` and `SpectralAnalyzer2D::set_dc_exclusion_radius_sq`), reflected in `apps/unified_verification/api_baseline/engine_spectral.json`.
