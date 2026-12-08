# ADR 20261207: Core `#![no_std]` ODE/PDE Engines, Boundary Shims, and Tier 1 Numerical Repairs

- **Date**: 2026-12-07
- **Status**: Accepted
- **Scope**: `engine_diffeq`, `engine_pde`, `pure_math`, `domain_physics`, `oxidize_wasm`, `oxidizemath`, `math_explorer_gui`

## Context

Prior to this change:
1. Tier 2 `engine_diffeq` only exposed stochastic (Euler-Maruyama, BAOAB Langevin) and Kalman filter engines; deterministic explicit, adaptive, stiff, and symplectic ODE integrators existed only in Tier 1 `pure_math` or ad-hoc Tier 3 loops.
2. Tier 2 `engine_pde` only exposed explicit stencil steppers and 1D/2D radix-2 FFTs; elliptic Poisson solves, unconditionally stable parabolic (Crank-Nicolson / ADI) schemes, and variable-step Verlet wave steppers were absent at Tier 2.
3. Tier 1 `pure_math` contained three numerical defects:
   - `ImplicitMidpoint` and `GaussLegendre4` used fixed-point iteration that diverged on stiff systems when $\frac{1}{2} L |\Delta t| \ge 1$.
   - `RectangularLaplaceSolver::evaluate` ignored `self.height` and evaluated $\sinh(n\pi y / a)$ directly, overflowing to `inf`/`NaN` at high harmonic indices (`n = 227`).
   - `Wave2DSolver::advance_single_cell` assumed uniform $\Delta t$ across step-size changes instead of applying the variable-step Verlet ratio $r = \Delta t / \Delta t_{\text{prev}}$.

## Decision

1. **Tier 2 `engine_diffeq` (`#![no_std]`, zero-allocation over `SolverWorkspace`)**:
   - Added `OdeSystem<T: RealField>`, `OdeJacobian<T: RealField>`, `StepOutcome<T>`, and finite-difference Jacobian evaluation (`try_finite_difference_jacobian`).
   - Implemented explicit steppers (`EulerStepper`, `HeunStepper`, `Rk4Stepper`), cubic Hermite dense output (`try_hermite_interpolate`), and embedded 5(4) Dormand-Prince (`Dopri5Stepper`) with PI step-size control.
   - Added optional `linalg` feature gating `engine_linalg` LU-backed implicit steppers: L-stable `Sdirk2Stepper`, Newton-converged `ImplicitMidpointStepper`, and coupled $2d \times 2d$ Newton-converged `GaussLegendre4Stepper`.
   - Added `DiffeqError::ConvergenceFailed` (`DIFFEQ-006`) and `DiffeqError::StepRejected` (`DIFFEQ-007`).

2. **Tier 2 `engine_pde` (`#![no_std]`, zero-allocation over `SolverWorkspace`)**:
   - Implemented 2D/3D `PoissonSolver` supporting matrix-free Conjugate Gradient (Dirichlet, Neumann with zero-mean projection, Periodic) and 2D periodic radix-2 FFT spectral solves.
   - Implemented 1D (Thomas / periodic Sherman-Morrison) and 2D (matrix-free CG) `CrankNicolsonStepper`, 2D Peaceman-Rachford `AdiParabolicStepper`, and variable-step-ratio `VerletWave2DStepper`.
   - Added `PdeError::ConvergenceFailed` (`PDE-008`).

3. **Tier 1 `pure_math` Numerical Repairs (preserving strict DAG isolation)**:
   - Added default `as_f64_slice` / `as_f64_slice_mut` accessors on `VectorOperations` and a damped Newton-Raphson stage solver (`implicit_newton.rs`) for `ImplicitMidpoint` and `GaussLegendre4` with residual checking and rollback on non-convergence.
   - Repaired `RectangularLaplaceSolver::evaluate` to compute the log-attenuated ratio $e^{\lambda(y-b)}(1 - e^{-2\lambda y})/(1 - e^{-2\lambda b})$ using `self.height` and `exp_m1`.
   - Repaired `Wave2DSolver::advance_single_cell` to use $r = \Delta t / \Delta t_{\text{prev}}$ and $\Delta t_{\text{eff}}^2 = \frac{1}{2}\Delta t(\Delta t + \Delta t_{\text{prev}})$.

4. **Boundary Shims & Downstream Integration**:
   - Added zero-cost boundary conversion shims in `oxidizemath::boundary_shims` (re-exported under `oxidizemath::pure_math::analysis::pde`) mapping Tier 1 `oxidize_core::boundary::NeumannBoundary`, `pure_math` `DirichletBoundary`/`NeumannBoundary`, and `BoundaryMode2D` into `engine_pde::BoundaryCondition` without violating the crate DAG.
   - Coupled `engine_pde::PoissonSolver` into `domain_physics::FluidParticleSystem::project_pressure_2d`.
   - Added `WasmOdeWorkspace` (`Dopri5Stepper`, `Sdirk2Stepper`) and extended `WasmPdeWorkspace` (`solvePoisson2d`, `stepWave2dInPlace`) in `oxidize_wasm`.
   - Emitted standalone adaptive Dormand-Prince (`dopri5_step`) routines alongside `rk4_step` in `math_explorer_gui` ODE and SIR Rust code exports.

## Consequences

- `engine_diffeq` and `engine_pde` remain `#![no_std]` (`default = []`) with zero heap allocation in hot loops verified via `VerifiedAllocator`.
- All existing `Certified` `0.4.0` public API signatures are preserved without breaking changes; new public items are strictly additive.
- Tier 1 `pure_math` remains free of upward dependencies on Tier 2 engines.
