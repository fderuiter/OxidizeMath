# ADR 20261201: Modular Pure-Math Optimization Suite, Domain Solver Integrations, and Dedicated `OptimizationTab`

## Status

Accepted (2026-12-01)

## Context

Previously, [`crates/03_domains/pure_math/src/pure_math/analysis/`](../../crates/03_domains/pure_math/src/pure_math/analysis/mod.rs) exposed only first-order unconstrained optimizers (`SGD`, `Adam`) and the objective evaluator `L1RegularizedLeastSquares` without proximal solvers, constrained linear/quadratic/nonlinear programming kernels, derivative-free $n$-D or 1D minimizers, or multi-objective Pareto frontier extraction:

1. `L1RegularizedLeastSquares` computed $\frac{1}{2}\|Ax - y\|_2^2 + \lambda\|x\|_1$ and subgradients, but lacked proximal `ISTA` and Nesterov-accelerated `FISTA` solvers with closed-form `soft_threshold`.
2. Linear programming (`SimplexSolver`), convex quadratic programming (`QuadraticProgram`), box-constrained quasi-Newton (`LbfgsBSolver`) and `ProjectedGradientSolver`, smooth `AugmentedLagrangianSolver`, $n$-D `NelderMeadSolver`, 1D `BrentMinimizer`, and multi-objective `pareto` trade-off sweeps were absent from `pure_math`.
3. Downstream crates had to stop short of automated parameter synthesis: `domain_applied::applied::lorahub::LoraEnsemble` lacked gradient-free Nelder-Mead and proximal FISTA weight solvers, `domain_applied::applied::game_theory::equilibrium::BoxSet` lacked Euclidean box projection, and `domain_physics::physics::medical::optimization` contained only scalar penalty helper functions rather than a constrained IMRT fluence solver and PTV-vs-OAR Pareto sweep.
4. `math_explorer_gui` lacked an interactive `Optimization` workbench tab for inspecting Simplex pivots/shadow prices, active-set KKT multipliers, constrained nonlinear trajectories, and convex vs non-convex Pareto fronts, as well as box-constraint barriers in `LossLandscapeTool` and live IMRT Pareto trade-off curves in `DoseCalculationTool`.

## Decision

1. **Modular Zero-Allocation Solver Suite in `pure_math::analysis::optimization` and `roots`:**
   - Split [`optimization.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization.rs) into focused submodules (`<= 500` lines/file, `<= 60` lines/fn) while preserving 100% of existing public re-exports (`OptimizationError`, `L1RegularizedLeastSquares`, `Optimizer`, `SGD`, `AdamState`, `AdamState2D`, `Adam`, `ParamType`, `ModelOptimizer`, `Trainable`) and `domain_ai::ai::optimization` compatibility.
   - Added [`proximal.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/proximal.rs) (`soft_threshold`, `ProximalWorkspace`, `solve_ista_with_workspace`, `solve_fista_with_workspace` with power-iterated Lipschitz step sizing and backtracking), [`lp.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/lp.rs) + [`lp_tableau.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/lp_tableau.rs) (two-phase `SimplexSolver` with Bland's anti-cycling rule, dual shadow prices, and explicit `LpStatus::{Optimal, Infeasible, Unbounded}`), [`qp.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/qp.rs) + [`qp_kkt.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/qp_kkt.rs) (primal active-set `QuadraticProgram` with equality/inequality KKT multipliers), [`constrained.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/constrained.rs) (`BoxBounds`, `project_box_in_place`, `ProjectedGradientSolver`), [`lbfgsb.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/lbfgsb.rs) (ring-buffer two-loop `LbfgsBSolver`), [`aug_lagrangian.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/aug_lagrangian.rs) (`AugmentedLagrangianSolver`), [`direct_search.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/direct_search.rs) (`NelderMeadSolver`), [`pareto.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/optimization/pareto.rs) (`dominates`, `extract_pareto_frontier`, `extract_pareto_frontier_indices_into`, `sweep_weighted_sum`, `sweep_epsilon_constraint_2d`), and [`brent_min.rs`](../../crates/03_domains/pure_math/src/pure_math/analysis/brent_min.rs) (`BrentMinimizer`, `Minimizer1D` re-exported from both `roots` and `optimization`).

2. **Cross-Domain Integrations in `domain_applied` and `domain_physics`:**
   - Added [`lorahub/optimization.rs`](../../crates/03_domains/domain_applied/src/applied/lorahub/optimization.rs) (`LoraEnsemble::optimize_weights_nelder_mead` and `LoraEnsemble::optimize_weights_fista`) and Euclidean projection helpers (`BoxSet::project`, `project_into`, `project_in_place`) in [`equilibrium.rs`](../../crates/03_domains/domain_applied/src/applied/game_theory/equilibrium.rs).
   - Upgraded [`medical/optimization.rs`](../../crates/03_domains/domain_physics/src/physics/medical/optimization.rs) with `ImrtProblem`, preallocated `ImrtWorkspace`, `solve_imrt_weights_with_workspace` (`LbfgsBSolver` under pure fluence bounds, `AugmentedLagrangianSolver` when hard OAR max-dose constraints are present), and `sweep_imrt_pareto_frontier`.

3. **Dedicated `OptimizationTab` and Cross-Tab Constraint/Pareto Controls in `math_explorer_gui`:**
   - Added [`tabs/optimization/mod.rs`](../../apps/math_explorer_gui/src/tabs/optimization/mod.rs) (`#[cfg(feature = "applied")]`, `#tab=optimization`) registering `LpSimplexTool`, `QpActiveSetTool`, `ConstrainedContourTool`, and `ParetoWorkbenchTool` with six starter presets, DOI-backed Theory Portal links, and lossless URL sharing.
   - Added [`loss_landscape/box_barrier.rs`](../../apps/math_explorer_gui/src/tabs/ai/loss_landscape/box_barrier.rs) for live 2D `[w_min, w_max] x [b_min, b_max]` projection in `LossLandscapeTool`, and [`medical/dose/opt_panel.rs`](../../apps/math_explorer_gui/src/tabs/medical/dose/opt_panel.rs) for interactive IMRT beam-weight synthesis and PTV-vs-OAR Pareto trade-off inspection in `DoseCalculationTool`.

## Consequences

- Every preallocated `*_with_workspace` solver executes with zero dynamic heap allocations inside `VerifiedEngine::run_verified` under `VerifiedAllocator`, verified in [`test_optimization_zero_alloc.rs`](../../crates/03_domains/pure_math/tests/test_optimization_zero_alloc.rs).
- Zero external Cargo dependencies were added, keeping the release `wasm32-unknown-unknown` bundle well within the 5 MB compressed budget (3.58 MB Brotli, 4.35 MB Gzip) while maintaining strict five-tier DAG isolation (`domain_applied` and `domain_physics` depend only on `pure_math`, never on sibling domain crates).
