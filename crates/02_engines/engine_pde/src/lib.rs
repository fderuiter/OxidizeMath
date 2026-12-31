#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
// [cite:engine_pde]

#[cfg(feature = "alloc")]
extern crate alloc;

/// 2D Peaceman-Rachford Alternating Direction Implicit (`ADI`) parabolic stepper.
pub mod adi;
/// Conservative 2D donor-cell upwind advection, Courant/Péclet diagnostics, and combined CFL bounds.
pub mod advection_2d;
/// Boundary condition specifications and ghost-cell lookup helpers for 1D, 2D, and 3D grids.
///
/// # Example
///
/// ```rust
/// use engine_pde::BoundaryCondition;
///
/// let field = [1.0_f64, 2.0, 3.0, 4.0];
/// let (left, center, right) = BoundaryCondition::Periodic.sample_1d(&field, 4, 0);
/// assert_eq!((left, center, right), (4.0, 1.0, 2.0));
/// ```
pub mod boundary;
/// `#![no_std]` zero-allocation 1D unitary complex Cayley Crank-Nicolson tridiagonal kernels.
pub mod cayley_1d;
/// `#![no_std]` zero-allocation 1D and 2D Crank-Nicolson parabolic diffusion steppers.
pub mod crank_nicolson;
/// Stack-allocated `#![no_std]` error types for continuum PDE and SPDE solvers.
pub mod error;
/// `#![no_std]` zero-allocation P1 cotangent-weight triangular FEM solver over `engine_linalg::CsrMatrixView`.
#[cfg(feature = "linalg")]
pub mod fem;
/// `#![no_std]` zero-allocation radix-2 1D/2D Cooley-Tukey FFT and Orszag 2/3-rule dealiasing.
///
/// # Example
///
/// ```rust
/// use engine_pde::try_fft_1d_inplace;
///
/// let mut buf = [1.0_f64, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0];
/// try_fft_1d_inplace(&mut buf, 4, false).expect("forward FFT");
/// try_fft_1d_inplace(&mut buf, 4, true).expect("inverse FFT");
/// assert!((buf[0] - 1.0).abs() < 1e-12);
/// assert!((buf[6] - 4.0).abs() < 1e-12);
/// ```
pub mod fft;
mod fourier_kernels;
/// Radix-2 semi-implicit Fourier SPDE stepper for Cahn-Hilliard, KPZ, and Edwards-Wilkinson fields.
pub mod fourier_stepper;
/// Deterministic coupled 1D, 2D, and 3D fused finite-difference stencil steppers.
pub mod fused_stepper;
/// `#![no_std]` zero-allocation 1D and 2D conservative Finite Volume Method (FVM) steppers.
pub mod fvm;
/// `#![no_std]` zero-allocation D2Q9 BGK Lattice Boltzmann collision and streaming kernels.
pub mod lbm;
mod lbm_kernels;
/// `#![no_std]` zero-allocation geometric V-cycle multigrid 2D Poisson solver.
pub mod multigrid;
mod multigrid_kernels;
/// `#![no_std]` zero-allocation 2D and 3D elliptic Poisson solver (CG and radix-2 spectral).
pub mod poisson;
mod poisson_kernels;
/// Spatio-temporal additive and staggered-face conserved-flux SPDE noise injectors.
pub mod spde_noise;
/// Explicit and operator-split SPDE stencil steppers with additive and conserved-flux noise.
pub mod spde_stencil;
/// 1D, 2D, and 3D Laplacian, gradient, upwind, and public 2D Biharmonic stencil operators.
///
/// # Example
///
/// ```rust
/// use engine_pde::StencilOperators;
///
/// let ops = StencilOperators::try_new_1d_f64(0.5).expect("positive step");
/// // Second derivative of f(x) = x^2 at x = 0.5 with dx = 0.5 is 2.0
/// let d2 = ops.central_diff_2nd(0.0, 0.25, 1.0);
/// assert!((d2 - 2.0).abs() < 1e-12);
/// ```
pub mod stencil;
/// `#![no_std]` zero-allocation 2D damped wave Verlet stepper with variable-step ratio scaling.
pub mod wave_verlet;

pub use adi::AdiParabolicStepper;
pub use boundary::BoundaryCondition;
pub use cayley_1d::{factor_cayley_tridiagonal_1d, sweep_cayley_tridiagonal_1d};
pub use crank_nicolson::CrankNicolsonStepper;
pub use error::{PdeError, SpectralError};
#[cfg(feature = "linalg")]
pub use fem::CotangentFemSolver;
pub use fft::{
    dealias_1d_spectrum, dealias_2d_spectrum, fft_1d_inplace, fft_2d_inplace,
    try_dealias_1d_spectrum, try_dealias_2d_spectrum, try_fft_1d_inplace, try_fft_2d_inplace,
};
pub use fourier_stepper::SemiImplicitFourierStepper;
pub use fused_stepper::FusedStencilStepper;
pub use fvm::{FluxLimiter, FvmConservationStepper};
pub use lbm::{
    D2Q9_CX, D2Q9_CY, D2Q9_OPPOSITE, D2Q9_WEIGHTS, D2Q9BgkStepper, LbmBoundaryY, LbmStepReport,
    bgk_relax, d2q9_bgk_collide, d2q9_bgk_collide_omega, d2q9_bgk_collide_with_forcing,
    d2q9_bgk_step_clean_rows, d2q9_equilibrium, d2q9_macroscopic, d2q9_macroscopic_branchless,
};
#[cfg(feature = "alloc")]
pub use math_memory::OwnedByteArena;
pub use math_memory::{ArenaCheckpoint, ArenaError, ByteArena, ByteCursor, SolverWorkspace};
pub use math_rng::{BASE_SEED, OxidizeRng};
pub use math_scalars::{GridBoundary, RealField, ScalarWorkspace};
pub use multigrid::MultigridPoissonSolver;
pub use poisson::{PoissonMethod, PoissonReport, PoissonSolver};
pub use spde_noise::{
    SpdeNoiseKind, inject_additive_noise_1d, inject_additive_noise_2d,
    inject_conserved_flux_noise_1d, inject_conserved_flux_noise_2d, try_inject_additive_noise_1d,
    try_inject_additive_noise_2d, try_inject_conserved_flux_noise_1d,
    try_inject_conserved_flux_noise_2d,
};
pub use spde_stencil::{ExplicitSpdeStencilStepper, SplitStepSpdeStencilStepper};
pub use stencil::{StencilNeighbors3D, StencilOperators};
pub use wave_verlet::VerletWave2DStepper;

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
mod serde_tests;
#[cfg(test)]
mod tests;
