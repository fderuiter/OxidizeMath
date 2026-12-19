# ADR: Harden `FastEkf::update_unit_obs` and Fix `CirExactStepper` Exact Sampling

## Status

Accepted (2026-12-19)

## Context

Two numerical variance-corruption defects existed in `crates/02_engines/engine_diffeq`:

1. `FastEkf::update_unit_obs` in `crates/02_engines/engine_diffeq/src/ekf.rs` applied naive rank-1 covariance subtraction (`P -= K * P[obs_idx]`) and skipped finiteness checks on `z_meas`, `r_var`, and intermediate quantities. Under diffuse priors ($P_{oo} \gg R$), catastrophic cancellation collapsed posterior covariance instead of matching the symmetric PSD Bucy-Joseph form used in `KalmanFilter::update` and `FastCvKalman::update`, while `NaN`/`inf` measurements mutated filter state.
2. `CirExactStepper::try_step` in `crates/02_engines/engine_diffeq/src/cir_qe.rs` passed unbounded non-centrality parameters $\lambda = v_t e^{-\kappa\Delta t} / c$ to `sample_poisson`, which switched to a rounded normal approximation above $\lambda = 30.0$ and saturated at `u64::MAX` via `approx as u64`. For small $\Delta t$ or $\xi$, this corrupted transition mean and variance; for daily steps ($\lambda \approx 224$) and Feller-violating regimes ($d \le 1$), the normal approximation biased the discrete Poisson-Gamma mixture.

## Decision

1. **Harden `FastEkf::update_unit_obs` with stack Bucy-Joseph updates and finiteness guards**:
   - Validate finiteness of `z_meas`, `r_var`, innovation `y`, raw innovation variance, candidate state, and candidate covariance before mutating `self`, returning early on any non-finite value while preserving `MIN_MEASUREMENT_VARIANCE` clamping for finite `r_var < MIN_MEASUREMENT_VARIANCE` (including `r_var == 0.0`).
   - Replace naive rank-1 subtraction with the stack Bucy-Joseph update $(I - K H) P (I - K H)^T + r_{\text{safe}} K K^T$ using zero-allocation `engine_linalg` array helpers (`identity_array`, `mat_mul_array`, `mat_mul_transpose_right_array`), explicitly setting $(I - K H)_{\text{obs},\text{obs}} = r_{\text{safe}} / S$ to avoid cancellation under diffuse priors.
2. **Extract CIR sampling into private sibling module `cir_sampling.rs`**:
   - Declare private `mod cir_sampling;` in `crates/02_engines/engine_diffeq/src/lib.rs` (avoiding unguarded `#[path]` attributes while keeping `cir_qe.rs` below the 500-line ceiling and preserving the public module layout and `semver_lock` surface).
   - For $d > 1$, compute $v_{t+\Delta t}$ directly in variance space via the exact Glasserman (2004) identity $(\sqrt{c}\,Z + \sqrt{v_t e^{-\kappa\Delta t}})^2 + 2c\,\mathrm{Gamma}((d - 1)/2)$, eliminating Poisson sampling and $\lambda$ overflow for arbitrarily small $\Delta t$ or $\xi$.
   - For $d \le 1$, replace the normal approximation in `sample_poisson` with an exact `#![no_std]` Hörmann (1993) PTRS rejection sampler for $10 < \lambda \le 10^{12}$ (reusing `math_commons::special_functions::ln_gamma`) and Knuth sampling for $\lambda \le 10$, returning exact integer-valued `f64` counts with zero `u64` casts.
   - For $d \le 1$ with $\lambda > 10^{12}$ or non-finite $\lambda$, fall back to a variance-space moment-matched draw preserving exact conditional mean and variance, and guard `c <= 0`, `v_current == 0`, `dt == 0`, and `df` near `1.0`.

## Consequences

- `FastEkf::update_unit_obs` preserves symmetric PSD covariance under diffuse priors and guarantees no-op safety on non-finite inputs while maintaining zero heap allocations and backward compatibility for finite `r_var == 0.0`.
- `CirExactStepper::try_step` produces exact, overflow-safe non-negative CIR transitions across small-step, daily-step, and Feller-violating regimes with zero public API drift and full `#![no_std]` / `wasm32` compatibility.
