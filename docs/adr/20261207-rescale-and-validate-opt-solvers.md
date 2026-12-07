# ADR 20261207: Rescale and Validate Equilibrium, Dynamic Programming, Mean-Field Game, and Execution Solvers

## Status

Accepted

## Context

Five zero-allocation solvers in Tier 2 [`engine_opt`](../../crates/02_engines/engine_opt/README.md) exhibited scale-sensitivity, domain-validation gaps, zero-centered Hamiltonian splitting errors, or hyperbolic overflow on extreme parameter regimes:

1. **Shared Bimatrix Payoff Shifting (`nash::lemke_howson`)**: `init_shifted_tableaux` shifted both `payoff_a` and `payoff_b` by a single global minimum across players, allowing large negative payoffs in one player's matrix (e.g., $-2 \times 10^{12}$ or $-2 \times 10^{15}$) to swamp the other player's strategic differences inside `LEX_TIE_TOL` or fail `normalize_simplex`'s fixed `1.0e-15` sum cutoff.
2. **Fixed `1.0e-15` Regret Matching Cutoffs (`nash::regret`)**: `update_regrets_and_strategies` and `extract_average_profile` gated `CFR+` regret normalization on hardcoded `1.0e-15` sums and multiplied by `1.0 / pos_sum`, freezing micro-scaled polymatrix games (`<= 10^{-16}`) at uniform strategies and risking `0.0 * inf` `NaN` values on subnormal positive regrets.
3. **Unchecked `DiscreteMdp` Rows, Missing Exit Rewards, and Fixed Howard Tie Tolerance (`dp`)**: `DenseTabularMdp::visit_transitions` indexed slices directly without bounds guards and omitted sub-stochastic exit rewards `(1 - \sum_{s'} P(s' \mid s, a)) R(s, a)`, while `solve_infinite_horizon_dp` and `solve_finite_horizon_dp` lacked row validation across `DiscreteMdp`, enforced a fixed `POLICY_TIE_EPS = 1.0e-13`, and marked unchanged sweeps converged even when `bellman_residual > cfg.tolerance`.
4. **Zero-Centered Hamiltonian Splitting in 1D Mean-Field Games (`mfg`)**: `step_hjb_once` hardcoded `H(max(d_-, 0)) + H(min(d_+, 0)) - H(0)` and omitted `|H'(0)|` from `max_hjb_wave_speed`, violating viscosity monotonicity and Neumann boundary CFL stability whenever `MfgHamiltonian` attained its minimum away from $p = 0$ or lacked a finite minimizer.
5. **Unscaled Hyperbolic Execution Ratios (`almgren_chriss`)**: `almgren_chriss_analytical_trajectory_into` computed `acosh` via `ln(1 + h + sqrt(h(2 + h)))` and divided `sinh(kappa * rem_t) / sinh(kappa * T)` directly, losing precision for small urgency and overflowing `f64` once $h > 10^{154}$ or $\kappa T > 710.48$.

## Decision

1. **Independent Affine Bimatrix Normalization (`engine_opt::nash::lemke_howson`)**:
   - Normalize `payoff_a` and `payoff_b` independently onto `[1.0, 2.0]` inside `init_shifted_tableaux` via overflow-safe half-spreads `(0.5 * u - 0.5 * min_u) / half_spread + 1.0` (mapping constant matrices to `1.0`), require finite `sum > 0.0` with direct division in `normalize_simplex`, and evaluate `BimatrixNashStats` on raw payoffs.
2. **Scale-Relative `CFR+` Regret Floors (`engine_opt::nash::regret`)**:
   - Anchor the positive-regret floor in `solve_polymatrix_regret_matching` to `f64::EPSILON * max_abs_payoff` and normalize positive regrets and cumulative strategies by direct division without fixed `1.0e-15` thresholds.
3. **Fallible `DiscreteMdp` Row Validation and Scale-Relative Howard DP (`engine_opt::dp`)**:
   - Extract private Howard helpers into `src/dp/howard.rs`, guard short `DenseTabularMdp` slices via out-of-range state sentinels without panicking, emit `(1.0 - row_sum, state, r, true)` for valid sub-stochastic exit actions, validate state bounds, finiteness, and `0.0 <= sum P <= 1.0` across all rows in infinite- and finite-horizon DP, scale greedy tie-breaking by `8.0 * f64::EPSILON * best_q.abs().max(q.abs())`, and set `stats.converged` strictly from `bellman_residual <= cfg.tolerance`.
4. **Monotone Convex Godunov HJB Splitting (`engine_opt::mfg`)**:
   - Extract backward HJB sweep helpers into `src/mfg/hjb.rs`, evaluate the convex Godunov Hamiltonian over `[d_minus, d_plus]` via `max(H(d_minus), H(d_plus))` for `d_minus > d_plus` and derivative-sign endpoint dispatch with cached safeguarded secant-bisection for `p_star` when `d_minus <= d_plus`, and seed `max_hjb_wave_speed` with `|H'(0.0)|`.
5. **Overflow-Safe Hyperbolic Almgren-Chriss Schedules (`engine_opt::almgren_chriss`)**:
   - Guard `acosh(1 + half_ratio)` with `RealField::ln_1p` and `LN_2 + ln(half_ratio)` above `1.0e150`, evaluate `exp(-kappa * t_k) * RealField::expm1(-2.0 * kappa * rem_t) / RealField::expm1(-2.0 * kt_total)` above the `kt_total < 1.0e-8` TWAP limit, pin exact endpoints `(initial_inventory, 0.0)`, and return `OptError::NumericalInstability` if `kappa` is non-finite.

## Consequences

- **Positive**: Restores scale-invariant bimatrix Lemke-Howson, polymatrix `CFR+`, and Howard policy iteration across micro-scale and macro-scale inputs, enforces fallible `OptError` diagnostics across malformed `DiscreteMdp` rows, recovers exact viscosity solutions for drifted/kinked and monotone MFG Hamiltonians, and keeps Almgren-Chriss schedules finite and monotone across arbitrarily large urgency $\kappa T$.
- **Positive**: Preserves `#![no_std]` compatibility, zero heap allocations under `VerifiedAllocator`, `< 500`-line source files, and 100% of existing public API signatures and `ScalarWorkspace` capacities in [`engine_opt.json`](../../apps/unified_verification/api_baseline/engine_opt.json).
- **Trade-offs**: Adds private internal modules `crates/02_engines/engine_opt/src/dp/howard.rs` and `crates/02_engines/engine_opt/src/mfg/hjb.rs` and upfront $O(S A)$ row validation per DP solve.
