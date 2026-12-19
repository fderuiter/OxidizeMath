# ADR: Fix PAVA Tie Pooling, Baum-Welch MAP Objective, and BCa Denominator Guard

## Status

Accepted (2026-12-19)

## Context

Three statistical estimator kernels in `crates/01_pure/pure_math` corrupted outputs on valid inputs:

1. `pool_pava_core` in `crates/01_pure/pure_math/src/pure_math/statistics/calibration/isotonic.rs` ran backward monotonicity merges after each individual observation before pooling contiguous tied scores, and compared scores via `to_bits()` (splitting `-0.0` and `+0.0`). Combined with `sort_unstable_by` in `IsotonicCalibrator::fit`, tied scores such as `[0.0, 1.0, 1.0]` with targets `[0.4, 0.0, 1.0]` triggered premature merges and produced order-dependent fits.
2. `HiddenMarkovModel::fit_baum_welch_into` in `crates/01_pure/pure_math/src/pure_math/statistics/markov/hmm/baum_welch.rs` performed MAP M-steps with symmetric Dirichlet pseudocounts `dirichlet_alpha > 0`, but evaluated rollback and convergence tolerance solely against the unpenalized data log-likelihood, rolling back valid MAP updates when the prior shifted parameters toward the interior.
3. `bca_adjusted_prob` in `crates/01_pure/pure_math/src/pure_math/statistics/bootstrap/bca.rs` checked `denom.abs() <= 1e-12` instead of `denom <= 1e-12`. When `accel * (z0 + z_alpha) > 1`, the negative denominator flipped the sign of `numer / denom` and inverted BCa confidence bounds (`ci_lower > ci_upper`).

## Decision

1. **Pool tied scores before backward merging in `isotonic.rs`**:
   - Accumulate each contiguous run of equal scores in `pool_pava_core` using floating-point equality after finiteness checks (canonicalizing `-0.0` to `+0.0`), validate every observation in the tie group, push a single `PavaBlock` with the group's weighted mean, and then execute the backward merge loop.
2. **Check the penalized MAP objective in `baum_welch.rs`**:
   - Add a private `dirichlet_log_prior` helper summing `alpha * ln(p)` over `initial`, `emissions`, and (when `has_transitions` is true) `transitions`, returning `-inf` on zero entries and `0` when `dirichlet_alpha == 0`.
   - Evaluate rollback and convergence tolerance in `fit_baum_welch_into` against `data_ll + dirichlet_log_prior`, naturally accepting the first MAP update when zero initial parameters yield a `-inf` starting prior while positive `dirichlet_alpha` produces finite parameters. Keep `BaumWelchReport` and `log_likelihood_history` recording data log-likelihood.
3. **Guard non-positive denominators in `bca.rs`**:
   - Change `denom.abs() <= 1e-12` to `denom <= 1e-12` in `bca_adjusted_prob`, returning `1.0` when `numer >= 0.0` and `0.0` otherwise so `q_lo <= q_hi` and `ci_lower <= ci_upper` hold for all finite acceleration values.

## Consequences

- `fit_pava_sorted_into` and `IsotonicCalibrator::fit` produce exact, permutation-invariant monotonic fits on tied scores (including `-0.0`/`+0.0`) with zero allocations in the core kernel.
- `fit_baum_welch_into` accepts and converges under MAP Dirichlet priors while preserving identical pure-MLE behavior (`dirichlet_alpha == 0`), public `semver_lock` signatures, `#![no_std]` compatibility, and zero-allocation guarantees.
- `BootstrapWorkspace::bca_ci` and `build_bca_estimate` never invert confidence intervals under extreme positive or negative jackknife acceleration.
