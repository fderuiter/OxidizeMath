use math_commons::units::ElectronVolts;
use thiserror::Error;

/// Error variants for Standard Model renormalization-group and Higgs-sector calculations.
#[derive(Error, Debug, Clone, PartialEq, math_diagnostics::Diagnostic)]
pub enum StandardModelError {
    /// Energy scale must be positive.
    #[error("Invalid energy scale {scale} in {context}: must be positive")]
    InvalidEnergyScale {
        /// Rejected energy scale $\mu$.
        scale: f64,
        /// Caller context where the scale was evaluated.
        context: String,
    },
    /// Coupling constant must be positive.
    #[error("Invalid coupling constant alpha = {alpha}: must be positive")]
    InvalidCouplingConstant {
        /// Rejected coupling constant $\alpha$.
        alpha: f64,
    },
    /// The coupling constant diverges at this scale (Landau Pole).
    #[error("Coupling constant diverges at Landau pole scale {scale}")]
    LandauPole {
        /// Energy scale at which the running coupling hits a Landau pole.
        scale: f64,
    },
    /// Invalid number of quark flavors (e.g., negative).
    #[error("Invalid quark flavor count nf = {nf}")]
    InvalidFlavors {
        /// Rejected active quark flavor count $n_f$.
        nf: f64,
    },
    /// Spontaneous symmetry breaking requires a negative mass-squared parameter (`mu2 < 0`).
    #[error("Spontaneous symmetry breaking requires mu^2 < 0, got {mu2}")]
    UnbrokenSymmetry {
        /// Non-negative mass-squared parameter `mu^2`.
        mu2: f64,
    },
    /// Vacuum stability requires a positive quartic self-coupling (`lambda > 0`).
    #[error("Higgs potential stability requires lambda > 0, got {lambda}")]
    UnstableHiggsPotential {
        /// Non-positive quartic self-coupling `lambda`.
        lambda: f64,
    },
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

/// Error variants for solid-state BCS gap solvers, Fock states, and lattice models.
#[derive(Error, Debug, Clone, PartialEq, math_diagnostics::Diagnostic)]
pub enum SolidStateError {
    /// The iterative solver failed to converge within the maximum number of iterations.
    #[error("Convergence failed after {0} iterations. Last value: {1}")]
    ConvergenceFailure(usize, ElectronVolts),
    /// A parameter provided to the model or solver was invalid.
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    /// A general computation error occurred.
    #[error("Computation error: {0}")]
    ComputationError(String),
    /// Fock state mode index exceeded the number of allocated modes.
    #[error("Fock state index {index} is out of bounds for {len} modes")]
    FockIndexOutOfBounds {
        /// Out-of-bounds mode index.
        index: usize,
        /// Number of allocated Fock modes.
        len: usize,
    },
    /// Attempted to place more than one fermion into a single quantum state.
    #[error("Pauli exclusion principle violated: fermion occupation count {requested} exceeds 1")]
    PauliExclusionViolation {
        /// Invalid requested fermion occupation number.
        requested: u8,
    },
    /// Bosonic mode occupation reached the maximum representable count (`u8::MAX`).
    #[error("Boson occupation saturated at maximum representable count ({max})")]
    BosonOccupationOverflow {
        /// Maximum representable occupation count.
        max: u8,
    },
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

/// Error variants for relativistic astrophysics, black-hole metrics, and radiation processes.
#[derive(Error, Debug, Clone, PartialEq, math_diagnostics::Diagnostic)]
pub enum HighEnergyError {
    /// Mass must be positive.
    #[error("Mass must be positive, got {mass}")]
    InvalidMass {
        /// Rejected non-positive mass $M$.
        mass: f64,
    },
    /// Radius must be greater than Schwarzschild radius.
    #[error("Radius {radius} must exceed Schwarzschild limit {limit}")]
    InvalidRadius {
        /// Requested radial coordinate $r$.
        radius: f64,
        /// Event-horizon / Schwarzschild lower bound $r_s$.
        limit: f64,
    },
    /// Energy density cannot be negative.
    #[error("Magnetic energy density cannot be negative, got {u_b}")]
    InvalidEnergyDensity {
        /// Rejected magnetic energy density $U_B$.
        u_b: f64,
    },
    /// Lorentz factor must be >= 1.
    #[error("Lorentz factor gamma must be at least 1, got {gamma}")]
    InvalidLorentzFactor {
        /// Rejected Lorentz factor $\gamma$.
        gamma: f64,
    },
    /// Power law index p must be > 1.
    #[error("Power-law spectral index p must exceed 1, got {p}")]
    InvalidPowerLawIndex {
        /// Rejected spectral index $p$.
        p: f64,
    },
    /// Adiabatic index must be > 1.
    #[error("Adiabatic index gamma must exceed 1, got {gamma}")]
    InvalidAdiabaticIndex {
        /// Rejected adiabatic index $\gamma$.
        gamma: f64,
    },
    /// Density must be positive.
    #[error("Density rho must be positive, got {rho}")]
    InvalidDensity {
        /// Rejected rest-mass density $\rho$.
        rho: f64,
    },
    /// Pressure cannot be negative.
    #[error("Pressure p cannot be negative, got {p}")]
    InvalidPressure {
        /// Rejected pressure $p$.
        p: f64,
    },
    /// Velocity is invalid (e.g. >= c or < 0 if speed).
    #[error("Relativistic velocity v is out of valid subluminal bounds: {v}")]
    InvalidVelocity {
        /// Rejected coordinate speed $v$.
        v: f64,
    },
    /// Momentum is invalid.
    #[error("Invalid relativistic four-momentum")]
    InvalidMomentum,
    /// Invalid statistics parameters (e.g. negative counts).
    #[error("Invalid counting statistics parameters: {reason}")]
    InvalidStatisticsParams {
        /// Human-readable validation failure reason.
        reason: String,
    },
    /// Numerical instability encountered during high-energy statistical evaluation.
    #[error("{reason}")]
    NumericalInstability {
        /// Static description of the numerical failure.
        reason: &'static str,
    },
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
    /// Wrapped differential-geometry tensor error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Tensor(#[from] pure_math::error::TensorError),
}

mod umbrella;

pub use crate::quantum::{nuclear::types::NuclearError, quantum::hydrogenic::QuantumError};
pub use umbrella::QuantumDomainError;

#[cfg(test)]
mod tests;
