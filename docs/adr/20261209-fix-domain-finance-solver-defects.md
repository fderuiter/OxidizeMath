# ADR 20261209: Fix Six Solver Defects and Add Invariant Test Suite in `domain_finance`

## Status

Accepted

## Context

Numerical and boundary audits of [`domain_finance`](../../crates/03_domains/domain_finance/README.md) identified six localized defects across pricing, Kelly optimization, copula tail risk, rough volatility, and affine yield-curve modules:

1. **Barrier Reflection Sign Inversion (`options.rs`)**:
   - `barrier_out_closed_form` in [`options.rs`](../../crates/03_domains/domain_finance/src/finance/options.rs) evaluated `A - B - C + D` instead of the Reiner-Rubinstein formula `A - B + C - D` for Up-and-Out Calls (`K < H`) and Down-and-Out Puts (`K > H`), producing mispriced options that failed to vanish as `S -> H`.
2. **Missing `lambda` Normalization in Kelly Laplace Drawdown Gradient (`slate_eval.rs`)**:
   - `eval_laplace_quadrature` in [`slate_eval.rs`](../../crates/03_domains/domain_finance/src/finance/kelly/slate_eval.rs) omitted division of `gamma_kernel` by `prob.lambda`, introducing an extraneous `lambda` factor relative to `finalize_slate_output` and stalling Armijo backtracking when `lambda != 1`.
3. **Clayton Copula Overflow and Student-t Tail Quadrature (`tail_dependent.rs`)**:
   - `ClaytonCopula::cdf` and the Clayton branch of `equicorr_crash_probability` in [`tail_dependent.rs`](../../crates/03_domains/domain_finance/src/finance/copula/tail_dependent.rs) accumulated `u_i^{-theta}` directly, overflowing to `0.0` or `NaN` for large `theta`.
   - `StudentTCopula::equicorr_joint_crash` used a local clamped bisection helper (`[-200, 200]`) instead of `pure_math::pure_math::special_functions::distributions::students_t_inverse_cdf` and integrated the chi-squared density uniformly in `w`, missing singular mass near `w = 0` for `nu in (1, 2)`.
4. **Unchecked `RoughVolWorkspace` Slice Lengths (`rough_vol.rs`)**:
   - `rough_bergomi_smile_into` in [`rough_vol.rs`](../../crates/03_domains/domain_finance/src/finance/rough_vol.rs) sliced `ws.dw`, `ws.dw_sing`, and `ws.volterra` directly without validating their lengths or FFT scratch buffer lengths, risking out-of-bounds panics.
5. **Unchecked Covariance Positive-Definiteness and Variance Clamping (`portfolio.rs`, `tail_risk.rs`, `cholesky.rs`)**:
   - `evaluate_portfolio_kelly_metrics` in [`portfolio.rs`](../../crates/03_domains/domain_finance/src/finance/kelly/portfolio.rs) and `parametric_lognormal_tail_risk` in [`tail_risk.rs`](../../crates/03_domains/domain_finance/src/finance/kelly/tail_risk.rs) validated only positive diagonals and symmetry, silently clamping negative quadratic variance `w^T Sigma w` to `0.0` for indefinite matrices.
6. **Singular Finite-Difference Forward Rates (`yield_curves.rs`)**:
   - `CirModel::curve_point` and `HullWhiteModel::curve_point` in [`yield_curves.rs`](../../crates/03_domains/domain_finance/src/finance/yield_curves.rs) computed forward rates with finite differences over `(tau + eps) - (tau - eps).max(1e-7)`, dividing by zero at `tau = 1e-7 / 1.1` and producing `NaN`.

## Decision

1. **Restore Reiner-Rubinstein Signs**: Update `barrier_out_closed_form` to evaluate `A - B + C - D` for Up-and-Out Calls (`K < H`) and Down-and-Out Puts (`K > H`) while preserving knock-in parity.
2. **Normalize Laplace Drawdown Gradient**: Divide `gamma_kernel` by `prob.lambda` in `eval_laplace_quadrature`.
3. **Stabilize Clayton and Student-t Copulas**: Rewrite `ClaytonCopula::cdf` and the Clayton branch of `equicorr_crash_probability` with log-sum-exp scaling factored by `min(u)`; replace the local Student-t quantile helper with `pure_math::pure_math::special_functions::distributions::students_t_inverse_cdf`; and apply singularity-removing substitutions (`w = t^{2/nu}` with `t = t_max * s^2` for `nu <= 2`, and `w = u^2` for `nu > 2`) in `StudentTCopula::equicorr_joint_crash`.
4. **Validate `RoughVolWorkspace` Up Front**: Validate `dw`, `dw_sing`, `volterra`, `fft_a`, and `fft_b` against `cfg.steps` and `volterra_fft_buf_len(cfg.steps)` at entry to `rough_bergomi_smile_into`, returning `RoughVolError::BufferTooSmall`.
5. **Enforce Cholesky Positive-Definiteness**: Add `verify_covariance_positive_definite` in [`cholesky.rs`](../../crates/03_domains/domain_finance/src/finance/kelly/cholesky.rs) (stack-backed zero-allocation fast path for `n <= 16` with an `alloc_ok` fallback for larger matrices), invoke it in `evaluate_portfolio_kelly_metrics` (and transitively `parametric_lognormal_tail_risk`), and reject negative variance with `KellyError::NotPositiveDefinite` instead of clamping.
6. **Use Exact Analytical Forward Rates**: Replace finite-difference forward rates in `CirModel::curve_point` and `HullWhiteModel::curve_point` with exact derivatives `-d(ln P)/d(tau)` and stabilize `CirModel::affine_coeffs` with `exp_m1`/`ln_1p`.
7. **Add Cross-Module Invariant Suite**: Add deterministic boundary tests and `#[cfg(not(target_arch = "wasm32"))]` `proptest` invariants in [`test_finance_solver_invariants.rs`](../../crates/03_domains/domain_finance/tests/test_finance_solver_invariants.rs) and Laplace finite-difference gradient checks in [`kelly/tests.rs`](../../crates/03_domains/domain_finance/src/finance/kelly/tests.rs).

## Consequences

- **Positive**: Eliminates silent mispricing, solver stalling, copula overflow, workspace panics, silent indefinite covariance acceptance, and short-maturity `NaN` forward rates across `domain_finance`.
- **Neutral**: Preserves all existing public API signatures, error enum variants, `#[verified_engine::verified]` zero-allocation guarantees, `wasm32` compatibility, and file/function length limits.
