#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
// [cite:engine_opt]

#[cfg(feature = "alloc")]
extern crate alloc;

/// Multi-period Almgren-Chriss optimal market execution over projected `MPC`.
///
/// # Example
///
/// ```rust
/// use engine_opt::{AlmgrenChrissConfig, almgren_chriss_analytical_trajectory_into};
///
/// let cfg = AlmgrenChrissConfig {
///     initial_inventory: 100.0,
///     horizon_time: 1.0,
///     volatility: 0.2,
///     risk_aversion: 1e-4,
///     temporary_impact: 0.05,
///     max_trade_per_period: f64::INFINITY,
/// };
/// let mut inv = [0.0_f64; 5];
/// let cost = almgren_chriss_analytical_trajectory_into(&cfg, 4, &mut inv)
///     .expect("analytical trajectory");
/// assert!(cost.is_finite());
/// assert!((inv[0] - cfg.initial_inventory).abs() < 1e-12);
/// assert!(inv[4].abs() < 1e-9);
/// ```
pub mod almgren_chriss;
/// `#![no_std]` Euclidean box projection kernels and box-constrained optimization summaries.
pub mod box_bounds;
/// Finite-horizon backward induction and infinite-horizon Howard policy iteration (`lu_solve`) solvers.
///
/// # Example
///
/// ```rust
/// use engine_opt::dp_finite_workspace_len;
///
/// assert!(dp_finite_workspace_len(4, 2) > 0);
/// ```
pub mod dp;
/// Typed `#![no_std]` curve-fitting, optimal-control, dynamic-programming, MFG, and Nash error diagnostics.
pub mod error;
/// Stack-allocated polynomial and damped Levenberg-Marquardt curve-fitting solvers.
///
/// # Example
///
/// ```rust
/// use engine_opt::fit::{FitModel, fit_model};
///
/// let xs = [0.0_f64, 1.0, 2.0, 3.0];
/// let ys = [1.0_f64, 3.0, 5.0, 7.0];
/// let fit = fit_model(&(&xs[..], &ys[..]), FitModel::Linear, false).expect("linear fit");
/// assert!((fit.eval(2.5) - 6.0).abs() < 1e-12);
/// assert!(fit.r_squared > 0.999_999);
/// ```
pub mod fit;
/// Single-shooting box-projected iterative LQR (`iLQR`) solvers.
pub mod ilqr;
/// Box-constrained limited-memory BFGS (`L-BFGS-B`) quasi-Newton solver.
#[cfg(feature = "alloc")]
pub mod lbfgsb;
/// Two-phase Simplex linear programming (`LP`) solver with Bland's anti-cycling rule.
#[cfg(feature = "alloc")]
pub mod lp;
/// Monotone 1D Mean-Field Game (Engquist-Osher HJB / donor-cell Fokker-Planck) Mann solvers.
pub mod mfg;
/// Constrained receding-horizon projected nonlinear Model Predictive Control (`MPC`) solvers.
pub mod mpc;
/// Lemke-Howson bimatrix complementary pivoting and polymatrix regret-matching Nash solvers.
pub mod nash;
/// Derivative-free n-dimensional Nelder-Mead simplex minimizer.
#[cfg(feature = "alloc")]
pub mod nelder_mead;
/// Proximal splitting (`ISTA` / `FISTA`) solvers and `#![no_std]` soft-thresholding.
pub mod proximal;
/// Primal active-set convex quadratic programming (`QP`) solver backed by `engine_linalg` LU.
#[cfg(feature = "alloc")]
pub mod qp;
/// Central finite-difference parameter perturbation, elasticity, and instruction-budget math.
pub mod sensitivity;

pub use almgren_chriss::{
    AlmgrenChrissConfig, almgren_chriss_analytical_trajectory_into, almgren_chriss_workspace_len,
    solve_almgren_chriss_mpc_into,
};
#[cfg(feature = "alloc")]
pub use box_bounds::{BoxBounds, ConstrainedSolution};
pub use box_bounds::{ConstrainedStats, project_box_in_place, project_box_slice};
pub use dp::{dp_finite_workspace_len, dp_infinite_workspace_len};
pub use error::{FitError, LinalgError, OptError};
pub use ilqr::ilqr_workspace_len;
#[cfg(feature = "alloc")]
pub use lbfgsb::{LbfgsBConfig, LbfgsBSolver, LbfgsBWorkspace};
#[cfg(feature = "alloc")]
pub use lp::{
    LinearProgram, LpConstraintSense, LpPivotStep, LpRef, LpSolution, LpStats, LpStatus,
    SimplexConfig, SimplexSolver, SimplexWorkspace,
};
pub use math_scalars::series::{PointSeries, Sample2D};
pub use math_scalars::workspace::{ScalarWorkspace, SolverWorkspace};
pub use mfg::mfg_1d_workspace_len;
pub use mpc::mpc_workspace_len;
pub use nash::{nash_bimatrix_workspace_len, nash_polymatrix_workspace_len};
#[cfg(feature = "alloc")]
pub use nelder_mead::{
    NelderMeadConfig, NelderMeadSolution, NelderMeadSolver, NelderMeadStats, NelderMeadWorkspace,
};
pub use proximal::{L1RegularizedLeastSquares, ProximalConfig, ProximalStats, soft_threshold};
#[cfg(feature = "alloc")]
pub use proximal::{ProximalSolution, ProximalWorkspace};
#[cfg(feature = "alloc")]
pub use qp::{QpConfig, QpRef, QpSolution, QpStats, QpStatus, QpWorkspace, QuadraticProgram};

#[cfg(test)]
mod serde_tests;

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(all(test, feature = "std"))]
macro_rules! theory_verification {
    (
        module = $module_name:expr,
        constants = { $( $const_name:ident = $const_val:expr; )* },
        test = $test_body:block
    ) => {
        mod theory_verification {
            $( const $const_name: f64 = $const_val; )*

            #[test]
            #[verified_engine::verified]
            fn test_theory_verification() {
                let _ = $module_name;
                $test_body
            }
        }
    };
}

#[cfg(all(test, feature = "std"))]
theory_verification!(
    module = "engine_opt",
    constants = {
        PARABOLIC_PEAK_Y = 4.0;
    },
    test = {
        use crate::fit::{FitModel, fit_model};
        use scientific_metadata::theory::{MaturityTier, TheoryDescribable};

        let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
        let ys = [0.0, 3.0, 4.0, 3.0, 0.0];
        let fit = fit_model(&(&xs[..], &ys[..]), FitModel::Quadratic, false).unwrap();
        assert!((fit.eval(2.0) - PARABOLIC_PEAK_Y).abs() < 1e-9);
        assert_eq!(FitModel::Quadratic.maturity_tier(), MaturityTier::Validated);
    }
);
