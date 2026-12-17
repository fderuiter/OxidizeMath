# ADR 20261216: Fix Logistic Seeding Sign, Rank-0 LM Jacobians, and iLQR Convergence

## Status

Accepted

## Context

Three solver routines in Tier 2 [`engine_opt`](../../crates/02_engines/engine_opt/README.md) returned incorrect fits or reported false convergence:

1. **Positive-Only Growth-Rate Clamping (`fit::seeds::seed_logistic_inner`)**: Clamping `-slope` to `[k_lo, k_hi]` with `k_lo > 0` flipped negative logistic growth rates positive and sent `x0 = x_min + intercept / k` far outside the sample domain.
2. **Rank-0 Jacobian False Convergence (`fit::lm_system::accumulate_normal_system`, `fit::lm::lm_core`)**: When every Jacobian column had zero norm, `scaled_grad` remained `0.0`, causing `lm_core` to exit on iteration `0` with `Ok(theta)` even when `current_sse > sse_zero`.
3. **Hardcoded iLQR Regularization Floor and Unchecked Stationarity (`ilqr::run_ilqr_iterations`)**: `reg_floor = cfg.reg_init.max(1.0)` prevented `reg` from being recognized as damped on small-cost problems, `reg` only decayed to `1.0e-10`, and the post-step convergence check `improvement <= cfg.tolerance * (1.0 + curr_cost.abs())` did not require feedforward stationarity (`undamped_ff <= cfg.tolerance`) or scale-relative cost tolerance.

## Decision

1. **Sign-Preserving Logistic Seeding (`fit/seeds.rs`)**: Preserve the sign of `k_raw = -slope` while clamping `k_raw.abs()` to `[k_lo, k_hi]`, guard `x0 = x_min + intercept / k` with `k_raw.abs() * span > 1e-9`, and fall back to `x_mid` when the estimate is non-finite or outside `[x_min - 10.0 * span, x_max + 10.0 * span]`.
2. **Fail-Closed Rank-0 Jacobian Guard (`fit/lm_system.rs`, `fit/lm.rs`)**: Pass `sse_zero` into `accumulate_normal_system`, track whether any Jacobian column has `col_norm > 0.0`, and return `Err(FitError::SingularMatrix)` when all columns are zero and `current_sse > sse_zero`. Exact fits (`initial_sse <= sse_zero`) and partial rank-deficient Jacobians with at least one nonzero column retain existing behavior.
3. **Scale-Relative Stationary iLQR Convergence (`ilqr.rs`)**: Lower `reg_floor` and post-step `reg` decay floor to `1.0e-12`, replace the additive `1.0` cost floor with `cost_scale = prev_cost.abs().max(curr_cost.abs())`, and require `!damped_step && undamped_ff <= cfg.tolerance && improvement <= cfg.tolerance * cost_scale` for post-step convergence.

## Consequences

- **Positive**: Decreasing logistic curves converge to machine precision, flat logistic inputs produce finite centered seeds, rank-0 Jacobians with nonzero residuals fail closed with `FitError::SingularMatrix`, and small-cost linear and nonlinear iLQR problems converge to optimal cost with `max_feedforward <= cfg.tolerance`.
- **Positive**: Preserves `#![no_std]` and optional `alloc` support, zero-allocation workspace bounds, all existing public signatures in [`engine_opt/fit.json`](../../apps/unified_verification/api_baseline/engine_opt/fit.json) and [`engine_opt/ilqr.json`](../../apps/unified_verification/api_baseline/engine_opt/ilqr.json), `<= 60` statements/lines per function, and `<= 500` lines per file.
- **Trade-offs**: Small-cost iLQR problems initialized with large `reg_init` perform additional regularization-decay iterations before reporting convergence instead of stopping prematurely.
