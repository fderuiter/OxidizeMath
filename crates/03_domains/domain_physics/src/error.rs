use thiserror::Error;

/// Error variants raised by chaotic dynamical system simulations.
#[derive(Error, Debug, Clone, PartialEq, math_diagnostics::Diagnostic)]
pub enum ChaosError {
    /// The simulation parameters are invalid (e.g., negative time step).
    #[error("Invalid chaos simulation parameter: {0}")]
    InvalidParameter(String),
    /// Trajectory integration produced a non-finite state or norm.
    #[error("Non-finite state during Lyapunov integration")]
    NonFiniteState,
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

/// Error variants for continuum and Lattice Boltzmann fluid-dynamics simulations.
#[derive(Error, Debug, Clone, PartialEq, math_diagnostics::Diagnostic)]
pub enum FluidError {
    /// Density must be strictly positive.
    #[error("Fluid density must be strictly positive, got {value}")]
    InvalidDensity {
        /// Rejected fluid density $\rho$.
        value: f64,
    },
    /// Dynamic viscosity must be non-negative.
    #[error("Dynamic viscosity must be non-negative, got {value}")]
    InvalidViscosity {
        /// Rejected viscosity $\mu$.
        value: f64,
    },
    /// Lattice Boltzmann grid dimensions overflowed addressable capacity or were empty.
    #[error("Invalid or overflowing Lattice Boltzmann grid dimensions ({width}x{height})")]
    GridDimensionsOverflow {
        /// Requested grid width.
        width: usize,
        /// Requested grid height.
        height: usize,
    },
    /// A lattice velocity stencil component fell outside the nearest-neighbor range `[-1, 1]`.
    #[error("Lattice directions must be within [-1, 1]")]
    InvalidLatticeDirection,
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

/// Error variants for statistical-mechanics ensembles and Bose/Fermi distributions.
#[derive(Error, Debug, Clone, PartialEq, math_diagnostics::Diagnostic)]
pub enum StatMechError {
    /// Temperature must be non-negative (absolute zero is allowed as a limit).
    #[error("Invalid thermodynamic temperature: {0} K")]
    InvalidTemperature(f64),
    /// Chemical potential is invalid for the particle type and state (e.g., > Energy for Bosons).
    #[error(
        "Invalid chemical potential ({chemical_potential}) for state energy ({energy}): {reason}"
    )]
    InvalidChemicalPotential {
        /// Rejected chemical potential $\mu$.
        chemical_potential: f64,
        /// Single-particle state energy $\varepsilon$.
        energy: f64,
        /// Physical constraint violated (e.g. Bose-Einstein $\mu > \varepsilon$).
        reason: &'static str,
    },
    /// 2D Ginzburg-Landau grid dimensions overflowed addressable capacity.
    #[error("2D Ginzburg-Landau grid dimensions overflowed usize ({width}x{height})")]
    GridDimensionsOverflow {
        /// Requested grid width.
        width: usize,
        /// Requested grid height.
        height: usize,
    },
    /// Wrapped differential-equation solver error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Diffeq(#[from] engine_diffeq::DiffeqError),
    /// Wrapped partial-differential-equation solver error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Pde(#[from] engine_pde::PdeError),
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

mod umbrella;

pub use crate::physics::stat_mech::sandpile::SandpileError;
pub use crate::physics::volumetric::{VolumetricMeshError, VolumetricWgslError};
pub use umbrella::PhysicsError;

#[cfg(test)]
mod tests;
