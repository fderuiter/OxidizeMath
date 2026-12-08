// [cite:clinical_trials_statistics]
//! Crate-level umbrella error for `domain_medicine`.

use super::{ClinicalTrialError, EngineeringError, PharmacokineticsError};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use thiserror::Error;

/// Crate-level umbrella error aggregating all `domain_medicine` module errors.
#[derive(Debug, Error)]
pub enum MedicineError {
    /// Clinical trials biostatistics or win-ratio error.
    #[error(transparent)]
    ClinicalTrial(#[from] ClinicalTrialError),
    /// Pharmacokinetics compartmental or dosing solver error.
    #[error(transparent)]
    Pharmacokinetics(#[from] PharmacokineticsError),
    /// FreeSurfer volumetric or GLM inference error.
    #[error(transparent)]
    Engineering(#[from] EngineeringError),
    /// Pre-allocated `#![no_std]` byte-arena workspace error.
    #[error(transparent)]
    Arena(#[from] math_memory::ArenaError),
    /// Foundational mathematical kernel error.
    #[error(transparent)]
    Math(#[from] math_commons::error::MathError),
    /// Foundational `#![no_std]` differential-equation solver error.
    #[error(transparent)]
    Diffeq(#[from] engine_diffeq::DiffeqError),
    /// Foundational `#![no_std]` Kalman filter error.
    #[error(transparent)]
    Kalman(#[from] engine_diffeq::KalmanError),
    /// Foundational `#![no_std]` curve-fitting solver error.
    #[error(transparent)]
    Fit(#[from] engine_opt::error::FitError),
    /// Foundational `#![no_std]` optimization engine error.
    #[error(transparent)]
    Opt(#[from] engine_opt::error::OptError),
    /// Foundational `#![no_std]` PDE solver error.
    #[error(transparent)]
    Pde(#[from] engine_opt::PdeError),
    /// Foundational `#![no_std]` spectral transform error.
    #[error(transparent)]
    Spectral(#[from] engine_opt::error::SpectralError),
}

impl Diagnostic for MedicineError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::ClinicalTrial(err) => err.severity(),
            Self::Pharmacokinetics(err) => err.severity(),
            Self::Engineering(err) => err.severity(),
            Self::Arena(err) => err.severity(),
            Self::Math(err) => err.severity(),
            Self::Diffeq(err) => err.severity(),
            Self::Kalman(err) => err.severity(),
            Self::Fit(err) => err.severity(),
            Self::Opt(err) => err.severity(),
            Self::Pde(err) => err.severity(),
            Self::Spectral(err) => err.severity(),
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::ClinicalTrial(err) => err.visit_fields(visitor),
            Self::Pharmacokinetics(err) => err.visit_fields(visitor),
            Self::Engineering(err) => err.visit_fields(visitor),
            Self::Arena(err) => err.visit_fields(visitor),
            Self::Math(err) => err.visit_fields(visitor),
            Self::Diffeq(err) => err.visit_fields(visitor),
            Self::Kalman(err) => err.visit_fields(visitor),
            Self::Fit(err) => err.visit_fields(visitor),
            Self::Opt(err) => err.visit_fields(visitor),
            Self::Pde(err) => err.visit_fields(visitor),
            Self::Spectral(err) => err.visit_fields(visitor),
        }
        visitor.record_str("domain", "domain_medicine");
    }
}
