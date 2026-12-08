# ADR 20261208: Harden Tier 1 Kernel Validation, ZIP Log-Likelihood, and ODE Resizing

## Status

Accepted

## Context

An audit of Tier 1 `Certified` kernels in `math_commons` and `pure_math` identified five localized defects affecting input validation, numerical stability, and panic safety:

1. **Exact Integer Division (`bareiss.rs`)**: `i128::try_exact_div` in [`bareiss.rs`](../../crates/01_pure/math_commons/src/bareiss.rs) called `checked_div` without checking the remainder, silently truncating non-exact divisions in violation of the `BareissRing::try_exact_div` contract.
2. **Negacyclic NTT Validation (`ntt.rs`)**: `ntt_mul_negacyclic_in_place` in [`ntt.rs`](../../crates/01_pure/pure_math/src/pure_math/algebra/polynomial/ntt.rs) computed `psi % q` before `validate_ntt_params` rejected `q <= 2`, panicking on `q == 0`.
3. **ZIP MLE Argument Validation (`estimation.rs`)**: `ZipRegression::fit_mle` in [`estimation.rs`](../../crates/01_pure/pure_math/src/pure_math/statistics/zip_regression/estimation.rs) clamped `max_iter` and `tol` before calling `fit_em`, masking invalid `max_iter == 0`, non-positive, or non-finite tolerances and allowing `tol * 10.0` to overflow to infinity for large finite tolerances.
4. **ZIP Log-Likelihood Underflow (`distribution.rs`, `regression.rs`)**: `ZipRegression::log_likelihood` in [`regression.rs`](../../crates/01_pure/pure_math/src/pure_math/statistics/zip_regression/regression.rs) evaluated `dist.pmf(count).ln()`, where `poisson_pmf` in [`distribution.rs`](../../crates/01_pure/pure_math/src/pure_math/statistics/zip_regression/distribution.rs) exponentiated `log_prob` and underflowed to `0.0` on extreme counts.
5. **ODE `DVector<f64>` Resizing (`nalgebra_state.rs`)**: `VectorOperations::copy_from` and `copy_from_scaled` for `DVector<f64>` in [`nalgebra_state.rs`](../../crates/01_pure/pure_math/src/pure_math/analysis/ode/nalgebra_state.rs) delegated to `nalgebra::Matrix::copy_from` on length mismatch, panicking instead of resizing like `VecState` in [`state.rs`](../../crates/01_pure/pure_math/src/pure_math/analysis/ode/state.rs).

## Decision

1. Check `self.checked_rem(*rhs)` before `self.checked_div(*rhs)` in `i128::try_exact_div`, returning `IntBareissError::Overflow` on `None` (including `i128::MIN / -1`) and `IntBareissError::InvalidDivision` on non-zero remainders.
2. Validate `n` (`n == 0`, non-power-of-two, `n > MAX_NTT_LEN`) and `q <= 2` in `ntt_mul_negacyclic_in_place` prior to computing `omega = (psi % q)^2 mod q`.
3. Share a private `validate_fit_params` guard between `fit_em` and `fit_mle`, rejecting invalid `max_iter` and `tol` upfront and clamping `(tol * 10.0)` to `[1e-6, f64::MAX]` for the EM warm-start.
4. Add a `pub(super)` `ZipDistribution::log_pmf` helper and private `poisson_log_pmf` helper using explicit `rho == 0.0`/`rho == 1.0` handling and log-sum-exp for `k == 0`, and accumulate `dist.log_pmf(...)` directly in `ZipRegression::log_likelihood`.
5. Resize `DVector<f64>` with `resize_vertically_mut` on length mismatch in `copy_from` and `copy_from_scaled` before running the slice loop, keeping the equal-length hot path allocation-free.

## Consequences

- **Positive**: Restores documented error contracts, eliminates runtime panics on invalid NTT moduli and mismatched ODE state vectors, and keeps ZIP log-likelihood finite for extreme counts.
- **Neutral**: Preserves all `Certified` public API signatures (`check-api-drift`), `#![no_std]` compatibility in `math_commons`, and zero-allocation fast paths for equal-length ODE vectors.
