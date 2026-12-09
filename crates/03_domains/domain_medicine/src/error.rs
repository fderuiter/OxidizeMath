// [cite:clinical_trials_statistics]
//! Typed leaf errors and crate-level umbrella error for `domain_medicine`.

use pure_math::pure_math::analysis::roots::AnalysisError;
use thiserror::Error;

/// Errors returned by pharmacokinetic compartmental and root-finding solvers.
#[derive(Debug, Error, math_diagnostics::Diagnostic)]
pub enum PharmacokineticsError {
    /// An invalid parameter was provided (e.g., negative volume or rate constant).
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// A numerical analysis method failed (e.g., root finding did not converge).
    #[error("Analysis error: {0}")]
    #[diagnostic(delegate)]
    AnalysisError(#[from] AnalysisError),
}

/// Errors returned by FreeSurfer GLM and MRI volumetric solvers.
#[derive(Debug, Clone, PartialEq, Error, math_diagnostics::Diagnostic)]
pub enum EngineeringError {
    /// Invalid parameter value (e.g. TotalBits = 0).
    #[error("Invalid engineering parameter {name}: {value}")]
    InvalidParameter {
        /// Parameter identifier.
        name: String,
        /// Rejected numeric value.
        value: f64,
    },
    /// Design matrix normal equations `X^T * X` are singular and cannot be inverted.
    #[error("Design matrix normal equations X^T * X are singular and not invertible")]
    SingularDesignMatrix,
    /// Contrast variance denominator is zero or negative, leaving the t-statistic undefined.
    #[error("Contrast standard error denominator is zero; t-statistic is undefined")]
    ZeroContrastVariance,
    /// Matrix or vector dimensions are non-conformable.
    #[error("{context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Invariant context describing the mismatched operand.
        context: &'static str,
        /// Expected dimension length.
        expected: usize,
        /// Actual dimension length.
        actual: usize,
    },
    /// At least one 3D MRI volume axis had zero voxels.
    #[error("MRI volume dimensions ({}, {}, {}) must all be non-zero", dims[0], dims[1], dims[2])]
    ZeroVolumeDimension {
        /// Supplied `[nx, ny, nz]` voxel dimensions.
        dims: [usize; 3],
    },
    /// Isotropic MRI voxel spacing was non-finite or non-positive.
    #[error("MRI voxel_size ({voxel_size}) must be finite and strictly positive")]
    InvalidVoxelSize {
        /// Rejected voxel size in millimeters.
        voxel_size: f64,
    },
    /// One or more world-space origin coordinates of an MRI volume were non-finite.
    #[error(
        "MRI origin coordinates ({}, {}, {}) must all be finite",
        origin[0],
        origin[1],
        origin[2]
    )]
    NonFiniteOrigin {
        /// Rejected world-space origin `[x0, y0, z0]`.
        origin: [f64; 3],
    },
    /// Product `nx * ny * nz` overflowed `usize`.
    #[error(
        "MRI volume dimensions ({}, {}, {}) overflow usize capacity",
        dims[0],
        dims[1],
        dims[2]
    )]
    VolumeDimensionsOverflow {
        /// Supplied `[nx, ny, nz]` voxel dimensions.
        dims: [usize; 3],
    },
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    #[diagnostic(delegate)]
    Math(#[from] math_commons::error::MathError),
}

mod umbrella;

pub use crate::medicine::clinical_trials::types::ClinicalTrialError;
pub use umbrella::MedicineError;
