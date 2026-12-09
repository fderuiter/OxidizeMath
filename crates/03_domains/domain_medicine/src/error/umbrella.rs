// [cite:clinical_trials_statistics]
//! Crate-level umbrella error for `domain_medicine`.

use super::{ClinicalTrialError, EngineeringError, PharmacokineticsError};
use math_diagnostics::Diagnostic;
use thiserror::Error;

/// Crate-level umbrella error aggregating all `domain_medicine` module errors.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(umbrella)]
pub enum MedicineError {
    /// Clinical trials biostatistics or win-ratio error.
    #[error("{0}")]
    ClinicalTrial(#[from] ClinicalTrialError),
    /// Pharmacokinetics compartmental or dosing solver error.
    #[error("{0}")]
    Pharmacokinetics(#[from] PharmacokineticsError),
    /// FreeSurfer volumetric or GLM inference error.
    #[error("{0}")]
    Engineering(#[from] EngineeringError),
    /// Pre-allocated `#![no_std]` byte-arena workspace error.
    #[error("{0}")]
    Arena(#[from] math_memory::ArenaError),
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] math_commons::error::MathError),
    /// Foundational `#![no_std]` differential-equation solver error.
    #[error("{0}")]
    Diffeq(#[from] engine_diffeq::DiffeqError),
    /// Foundational `#![no_std]` Kalman filter error.
    #[error("{0}")]
    Kalman(#[from] engine_diffeq::KalmanError),
    /// Foundational `#![no_std]` curve-fitting solver error.
    #[error("{0}")]
    Fit(#[from] engine_opt::error::FitError),
    /// Foundational `#![no_std]` optimization engine error.
    #[error("{0}")]
    Opt(#[from] engine_opt::error::OptError),
}
