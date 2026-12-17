use thiserror::Error;

/// Error variants for radiotherapy dose-kernel evaluation and ion-chamber fluence calibration.
#[derive(Error, Debug, Clone, PartialEq, math_diagnostics::Diagnostic)]
pub enum DoseFluenceError {
    /// Point-spread kernel evaluated at singular origin $r = 0$.
    #[error("Radius cannot be zero (singularity at r=0)")]
    Singularity,
    /// Radial distance $r$ was negative.
    #[error("Radius must be non-negative")]
    NegativeRadius,
    /// Non-negative dosimetric quantity received an invalid value.
    #[error("Physical quantity must be non-negative: {0}")]
    InvalidPhysicalQuantity(String),
    /// Ordinary least-squares linear calibration requires at least two paired samples.
    #[error("Linear calibration requires at least {minimum} data points, got {actual}")]
    InsufficientCalibrationPoints {
        /// Minimum required sample count.
        minimum: usize,
        /// Supplied sample count.
        actual: usize,
    },
    /// Input calibration voltages had zero variance, making the slope undefined.
    #[error("Zero predictor variance in linear calibration; cannot fit line")]
    ZeroCalibrationVariance,
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

/// Error variants for magnetic resonance imaging (MRI) spin dynamics and polarization.
///
/// ```
/// use domain_medical_physics::error::{MedicalPhysicsError, MriError};
/// use domain_medical_physics::medical_physics::mri::proton::boltzmann_ratio;
///
/// let err = boltzmann_ratio(0.0, 3.0).unwrap_err();
/// assert_eq!(err, MriError::InvalidTemperature(0.0));
/// let wrapped: MedicalPhysicsError = err.into();
/// assert!(matches!(wrapped, MedicalPhysicsError::Mri(_)));
/// ```
#[derive(Error, Debug, Clone, PartialEq, math_diagnostics::Diagnostic)]
pub enum MriError {
    /// Temperature must be strictly positive and finite.
    #[error("Temperature must be strictly positive and finite, got {0}")]
    InvalidTemperature(f64),
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

mod umbrella;

pub use crate::medical_physics::medical::radar_gating::GatingError;
pub use umbrella::MedicalPhysicsError;

#[cfg(test)]
mod tests;
