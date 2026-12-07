# ADR 20261207: Workspace-Backed iLQR Rollouts, Armijo Convergence Gating, and Active-Set Box-QP Gains in `engine_opt`

## Status

Accepted

## Context

Following [ADR 20261127](20261127-shooting-control-howard-dp-mann-mfg-nash-engine.md), three limitations remained in `engine_opt::ilqr` and `engine_opt::mpc`:

1. **Fixed 64-Entry Jacobian Stack Cap in `try_single_shoot`**: Forward Armijo trial rollouts allocated `[0.0_f64; 64]` stack buffers for single-stage Jacobians `fx_tmp` and `fu_tmp`, rejecting problems with $n_x^2 > 64$ (such as $n_x \ge 9$ or $12 \times 4$) or $n_x n_u > 64$ (such as $8 \times 9$).
2. **False Convergence Under Rejected Armijo Line Searches**: When Armijo backtracking rejected candidate steps and escalated Levenberg-Marquardt regularization $\lambda$, damped feedforward steps $\|k_{\text{ff}}\|_\infty \propto \lambda^{-1}$ shrank below `cfg.tolerance` (or `10 * cfg.tolerance` when $\lambda > \lambda_{\max}$), marking unaccepted solves as `converged = true`.
3. **Post-Clamped Unconstrained Cholesky Stage Gains**: `solve_stage_gains` factored full $Q_{uu}$ via unconstrained `cholesky_solve` and clamped $u_k + k_{\text{ff}}$ afterward, introducing stationary-point KKT errors when off-diagonal $Q_{uu}$ couplings linked clamped and free controls for $n_u \ge 2$.

## Decision

1. **Carve Forward Rollout Scratch from `ScalarWorkspace` (`ilqr/rollout.rs`)**:
   - Extract rollout and Armijo backtracking helpers into `crates/02_engines/engine_opt/src/ilqr/rollout.rs`, carving `fx_tmp` ($n_x^2$) and `fu_tmp` ($n_x n_u$) from the idle `ric_ws` tail slice of `ScalarWorkspace` during line search with zero fixed stack caps or heap allocations.
2. **Gate Convergence Telemetry on Undamped Accepted Steps (`ilqr.rs`)**:
   - Track rejected Armijo searches and scale the feedforward stopping check by $(\lambda / \max(\lambda_0, 1)) \ge 1$ so heavy Levenberg-Marquardt damping cannot trigger premature convergence, and return `Ok(stats)` with `stats.converged = false` whenever $\lambda > \lambda_{\max}$.
3. **Primal Active-Set Box-QP Riccati Gains (`ilqr/box_qp.rs`, `ilqr/riccati.rs`)**:
   - Add zero-allocation `free_mask`, `grad_u`, `trial_u`, `quu_sub`, and `l_sub` slices to `RiccatiScratch` and `ilqr_workspace_len`.
   - Factor free principal blocks $Q_{uu,\mathcal{F}\mathcal{F}}$ via `engine_linalg::cholesky_factor` and `engine_linalg::cholesky_solve_factored`, zero clamped rows of $K_{\text{fb}}$, skip Cholesky factorization when all controls clamp ($n_f = 0$), and reuse a single full-matrix Cholesky factor across all $n_x$ feedback columns when bounds are absent or infinite.

## Consequences

- **Positive**: `solve_ilqr` and `solve_mpc` handle arbitrary $(n_x, n_u)$ dimensions inside `ScalarWorkspace` under `VerifiedAllocator`, converge to exact box-QP KKT stationary points on coupled multi-input bounds, and accurately report `converged = false` on non-descent / rejected line searches while preserving all public API signatures and single-input downstream trajectories.
- **Trade-offs**: Increases `ilqr_workspace_len(horizon, nx, nu)` by $3 n_u + n_u^2$ scalars (4 `f64`s / 32 bytes for $n_u = 1$), automatically absorbed by all `const fn` callers via `ilqr_workspace_len` and `mpc_workspace_len`.
