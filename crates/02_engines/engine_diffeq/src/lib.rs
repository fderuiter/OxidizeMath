#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
// [cite:engine_diffeq]

#[cfg(feature = "alloc")]
extern crate alloc;

/// Symmetric `B-A-O-A-B` underdamped Langevin dynamics solver.
///
/// # Example
///
/// ```rust
/// use engine_diffeq::{BaoabLangevinSolver, BaoabParams};
///
/// let params = BaoabParams {
///     mass: 1.0_f64,
///     friction: 0.5,
///     temperature: 1.0,
///     dt: 0.01,
/// };
/// let solver = BaoabLangevinSolver::try_new(params).expect("valid BAOAB params");
/// assert_eq!(solver.params().dt, 0.01);
/// assert!(BaoabLangevinSolver::<f64>::scratch_len(3) >= 3);
/// ```
pub mod baoab;
/// Zero-allocation stiff Backward Differentiation Formula (`BDF1`–`BDF5`) ODE stepper.
#[cfg(feature = "linalg")]
pub mod bdf;
/// Zero-allocation two-point Boundary Value Problem (`BVP`) shooting and collocation solver.
#[cfg(feature = "linalg")]
pub mod bvp;
/// Positivity-preserving exact CIR and Andersen (2008) Quadratic-Exponential (QE) variance steppers.
pub mod cir_qe;
mod cir_sampling;
/// Shared `#![no_std]` closed-loop plant telemetry and actuation-shaping primitives.
pub mod control;
/// Zero-allocation index-1 mass-matrix Differential-Algebraic Equation (`DAE`) solver.
#[cfg(feature = "linalg")]
pub mod dae;
#[cfg(feature = "linalg")]
mod dae_kernels;
/// Zero-allocation embedded 5(4) Dormand-Prince (`DOPRI5`) adaptive ODE stepper.
pub mod dopri5;
/// Zero-allocation `#![no_std]` stack Extended Kalman Filter (`FastEkf`) and RK4 variational tangent integrator.
#[cfg(feature = "linalg")]
pub mod ekf;
/// Stack-allocated `#![no_std]` error types for differential equation solvers.
pub mod error;
/// Multivariate Itô and Stratonovich Euler-Maruyama / Euler-Heun SDE solver.
pub mod euler_maruyama;
/// Zero-allocation Brent root-finding event detector over cubic Hermite dense output.
pub mod event;
/// Zero-allocation 2-state Constant-Velocity scalar Kalman filter (`FastCvKalman`).
pub mod fast_cv;
/// Zero-allocation 2-stage 4th-order Newton-converged symplectic Gauss-Legendre (`GL4`) stepper.
#[cfg(feature = "linalg")]
pub mod gl4;
/// Zero-allocation discrete stochastic jump (Gillespie SSA) selection helpers.
///
/// # Example
///
/// ```rust
/// use engine_diffeq::{BASE_SEED, OxidizeRng, ssa_sample_event};
///
/// let mut rng = OxidizeRng::new(BASE_SEED);
/// let rates = [0.5_f64, 1.5_f64];
/// let (tau, event_idx) = ssa_sample_event(&rates, &mut rng).expect("positive propensity");
/// assert!(tau > 0.0 && tau.is_finite());
/// assert!(event_idx < rates.len());
/// ```
pub mod jump;
/// Generic discrete-time linear and Extended Kalman Filter (`EKF`) state estimation.
#[cfg(feature = "alloc")]
pub mod kalman;
/// Multivariate Itô and Stratonovich Milstein strong-order-1.0 SDE solver.
pub mod milstein;
#[cfg(feature = "linalg")]
mod nordsieck;
/// Zero-allocation explicit ODE steppers (`Euler`, `Heun`, `RK4`) and Hermite dense output.
pub mod ode_explicit;
/// Zero-allocation stiff (`SDIRK2`) and Newton-converged symplectic (`ImplicitMidpoint`) ODE steppers.
#[cfg(feature = "linalg")]
pub mod ode_implicit;
/// History-aware Ogata (1981) modified thinning solver for self-exciting Hawkes point processes.
pub mod ogata;
/// Zero-allocation 2-stage 2nd-order L-stable Rosenbrock-W (`ROS2`) stiff ODE stepper.
#[cfg(feature = "linalg")]
pub mod rosenbrock;
/// Derivative-free strong-order-1.5 Stochastic Runge-Kutta (`SRIW1`) SDE solver.
pub mod sriw1;
/// Multivariate ODE, SDE, and Langevin system traits and calculus definitions.
pub mod system;

pub use baoab::{BaoabLangevinSolver, BaoabParams};
#[cfg(feature = "linalg")]
pub use bdf::{BdfStepper, MAX_BDF_ORDER};
#[cfg(feature = "linalg")]
pub use bvp::{BvpReport, BvpSolver, BvpSystem};
pub use cir_qe::{
    AndersenQeParams, AndersenQeStepper, CirExactStepper, CirParams, DEFAULT_QE_PSI_CRITICAL,
    HestonState,
};
#[cfg(feature = "linalg")]
pub use dae::{DaeJacobian, DaeSolver, DaeSystem};
pub use dopri5::Dopri5Stepper;
#[cfg(feature = "linalg")]
pub use ekf::{FastEkf, MIN_COV_DIAG, MIN_MEASUREMENT_VARIANCE, rk4_step_with_jacobian};
pub use error::{DiffeqError, KalmanError};
pub use euler_maruyama::EulerMaruyamaSolver;
pub use event::{EventDetector, EventDirection, EventFunction, EventLocation};
pub use fast_cv::FastCvKalman;
#[cfg(feature = "linalg")]
pub use gl4::GaussLegendre4Stepper;
pub use jump::ssa_sample_event;
#[cfg(feature = "alloc")]
pub use kalman::{KalmanFilter, KalmanFilterBuilder, KalmanModel, KalmanSystem};
#[cfg(feature = "alloc")]
pub use math_memory::OwnedByteArena;
pub use math_memory::{ArenaCheckpoint, ArenaError, ByteArena, ByteCursor, SolverWorkspace};
pub use math_rng::{BASE_SEED, OxidizeRng};
pub use math_scalars::{RealField, ScalarWorkspace};
pub use milstein::MilsteinSolver;
pub use ode_explicit::{EulerStepper, HeunStepper, Rk4Stepper, try_hermite_interpolate};
#[cfg(feature = "linalg")]
pub use ode_implicit::{ImplicitMidpointStepper, Sdirk2Stepper};
pub use ogata::{HawkesEvent, HawkesParams, OgataThinningSolver};
#[cfg(feature = "linalg")]
pub use rosenbrock::RosenbrockW2Stepper;
pub use sriw1::{CorrelatedWienerIncrement, Sriw1Solver};
pub use system::{
    LangevinSystem, OdeJacobian, OdeSystem, SdeSystem, StepOutcome, StochasticCalculus,
    eval_ito_effective_drift, fd_jacobian_scratch_len, try_eval_ito_effective_drift,
    try_finite_difference_jacobian,
};

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
mod serde_tests;
#[cfg(test)]
mod tests;
