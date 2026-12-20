# ADR 20261212: Restore NUTS Detailed Balance and Vehtari MCMC Diagnostics

## Status

Accepted (2026-12-12)

## Context

In `engine_prob`, the `#![no_std]` zero-allocation No-U-Turn Sampler (`nuts_sample_into`) and MCMC convergence diagnostics (`split_r_hat`, `effective_sample_size`, `summarize_chains`) exhibited numerical and statistical defects:

1. **NUTS detailed-balance violations**: `expand_nuts_subtree` (`crates/02_engines/engine_prob/src/mcmc/nuts.rs`) clamped `(-delta)` to `[-700.0, 0.0]`, capping negative energy changes at linear weight `1.0`, and ran a flat leapfrog loop without checking internal binary subtree U-turns, causing inflated posterior variance (e.g., ~2.20 on 1D `N(0, 1)` with zero divergences). Rejecting valid subtrees on a combined-trajectory `check_u_turn` before proposal acceptance also freezes chains with zero divergences when `step_size / sigma` lies in `(\sqrt{2}, 2.0)`.
2. **MCMC diagnostic false positives and unmixed-mode blindness**: In `crates/02_engines/engine_prob/src/mcmc/diagnostics.rs`, `split_r_hat` returned `Ok(1.0)` whenever `w <= 1e-18` (masking disjoint stuck chains and small-scale chains) and masked `NaN` via `(var_hat / w).max(1.0)`; `effective_sample_size` returned `Ok(n as f64)` on non-finite or constant chains, paired lags `(1, 2)` instead of Geyer even-odd pairs `(2m, 2m + 1)` starting at `rho_0 = 1.0`, and skipped lag loops for `n = 4` or `n = 5`; and `summarize_chains` summed independent per-chain ESS values without between-chain variance.

## Decision

1. **Log-Space Multinomial NUTS with Zero-Allocation Binary Subtree U-Turns**:
   - Compute unclamped log-weights `log_w = -delta` combined via `log_sum_exp` (`libm::log1p` / `libm::exp`) in `expand_nuts_subtree` and `nuts_transition`.
   - Extend `NutsBuffers` with preallocated `(q, p)` checkpoint slices of size `(max_tree_depth - 1) * dim` to verify every completed internal binary subtree U-turn iteratively during `expand_nuts_subtree`.
   - Update `nuts_scratch_len(dim)` to `28 * dim` (covering `max_tree_depth <= 10`) and validate `scratch_len >= (10 + 2 * (config.max_tree_depth - 1)) * dim` plus finite positive `max_delta_energy` in `validate_nuts_args`.
   - Reject only divergent (`sub.diverged`) or internally U-turning (`sub.u_turn`) subtrees in `nuts_transition` before multinomial proposal acceptance; after merging a valid subtree into `buf.q_cur` and `log_weight_sum`, stop further doubling if the combined-trajectory `check_u_turn(buf.q_minus, buf.q_plus, buf.p_minus, buf.p_plus)` holds (matching Hoffman & Gelman 2014 / Betancourt 2017).
2. **Vehtari et al. (2021) Diagnostics and Non-Finite / Degenerate Rejection**:
   - Reject any non-finite element with `ProbError::NumericalInstability` across `split_r_hat`, `effective_sample_size`, and `summarize_chains`.
   - Remove the `w <= 1e-18` shortcut and unchecked `.max(1.0)` in `split_r_hat`: return `Err(ProbError::NumericalInstability)` when `w == 0.0 && b_over_n == 0.0` or `var_hat / w` is non-finite, and `Ok(f64::INFINITY)` when `w == 0.0 && b_over_n > 0.0`.
   - Reject zero-variance chains in `effective_sample_size`, pair Geyer even-odd lags `(2m, 2m + 1)` starting at `rho_0 = 1.0` with `tau = -1.0 + 2.0 * sum(P_m)` and initial monotone positive truncation for all `2 * m + 1 < n`.
   - Compute zero-allocation Vehtari et al. (2021) multi-chain pooled ESS over split halves in `summarize_chains` using `rho_t = 1.0 - (w - mean_s_t) / var_hat` and Geyer initial monotone positive pairs.

## Consequences

- Public API signatures in `api_baseline/engine_prob.json`, `#![no_std]`, `#![forbid(unsafe_code)]`, and `VerifiedAllocator` zero-allocation compliance are preserved.
- NUTS recovers accurate posterior means and variances on 1D standard and 2D anisotropic Gaussians, and `split_r_hat`, `effective_sample_size`, and `summarize_chains` accurately flag stuck, constant, non-finite, short, and unmixed multi-modal chains.
