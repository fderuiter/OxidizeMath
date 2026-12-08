# ADR 20261208: Guard NaN Constraints, Line-Search Configs, and Active-Set Rank in Optimization Solvers

## Status

Accepted

## Context

Five optimization modules in Tier 1 [`pure_math`](../../crates/01_pure/pure_math/README.md) exhibited silent numerical hazards on non-finite evaluations, invalid line-search hyperparameters, and rank-deficient active sets:

1. **Silent `NaN` Constraint Dropping (`aug_lagrangian.rs`)**: `eval_phr_lagrangian` evaluated `shifted > 0.0`, which evaluates to `false` for `NaN`, silently dropping out-of-domain inequality constraints and their Jacobians. Meanwhile, `max_constraint_violation` masked `NaN` via `f64::max`, `update_dual_multipliers` propagated `NaN` through `clamp`, and the outer penalty loop overwrote `prev_violation` with `NaN`.
2. **Unvalidated Line-Search Parameters (`constrained.rs`, `lbfgsb.rs`)**: `ProjectedGradientSolver::solve_with_workspace` and `LbfgsBSolver::solve_with_workspace` validated tolerances and step/memory parameters but omitted validation of `armijo_c1` and `backtrack_beta`, allowing boundary or non-finite values outside `(0, 1)`.
3. **Rank-Deficient Active Sets and Singular KKT Pivots (`qp.rs`, `qp_kkt.rs`)**: `QuadraticProgram::init_working_set` inserted all nearly-active inequalities without checking linear independence or capping active rows at `n`, while `solve_dense_gaussian_in_place` clamped near-zero pivots to `piv_tol` without signaling ill-conditioning for Tikhonov dual regularization.

## Decision

1. **Propagate `NaN` Constraints and Guard Outer/Dual Updates (`aug_lagrangian.rs`)**:
   - Return `f64::NAN` immediately from `eval_phr_lagrangian` whenever `fx`, any `g_val`, or any `h_val` entry is non-finite so the inner `L-BFGS-B` line search rejects out-of-domain steps (and rejects non-finite initial points with `OptimizationError::InvalidInput`).
   - Return `f64::NAN` from `max_constraint_violation` if any `g_val` or `h_val` entry is `NaN`, skip dual multiplier updates on non-finite constraint values, and escalate `rho` up to `max_penalty` on non-finite violations without overwriting `prev_violation`.
2. **Validate Line-Search Hyperparameters (`constrained.rs`, `lbfgsb.rs`)**:
   - Add private `validate_line_search_params(armijo_c1, backtrack_beta)` in `constrained.rs` rejecting non-finite values or values outside `(0.0, 1.0)` with `OptimizationError::InvalidInput`, called in both `ProjectedGradientSolver::solve_with_workspace` and `LbfgsBSolver::solve_with_workspace` prior to any objective evaluation while keeping `pub const fn new` unchanged.
3. **Zero-Allocation MGS Active-Set Filtering and Tikhonov KKT Retry (`qp.rs`, `qp_kkt.rs`)**:
   - Add `try_append_independent_row` in `qp_kkt.rs` performing two-pass modified Gram-Schmidt orthogonalization using the top-left `n x n` region of `ws.kkt_mat` and `ws.kkt_sol[0..n]` as zero-allocation scratch buffers, capping active rows at `n` and skipping rows with residual norm `<= 1e-10 * row_norm`.
   - Update `solve_dense_gaussian_in_place` to return a `bool` indicating whether all pivots stayed at or above `piv_tol`, and update `solve_active_kkt` (via `assemble_active_kkt`) to retry once with scale-relative Tikhonov dual regularization `-reg` on `(n..dim)` after a singular pivot.

## Consequences

- **Positive**: Rejects non-finite constraints and invalid line-search configs cleanly, prevents `NaN` multiplier poisoning, and stabilizes active-set QP solves on degenerate vertices and linearly dependent equality constraints.
- **Positive**: Preserves all `Certified` public signatures in [`pure_math.json`](../../apps/unified_verification/api_baseline/pure_math.json), zero heap allocations inside `#[verified_engine::verified]` workspace paths, `<= 500` lines per file, and `<= 60` lines per function.
- **Trade-offs**: Adds an upfront $O(n^2)$ two-pass MGS basis check during `init_working_set` and one re-assembly/solve pass in `solve_active_kkt` only when a singular pivot occurs.
