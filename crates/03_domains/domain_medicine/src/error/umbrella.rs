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
}

impl Diagnostic for MedicineError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::ClinicalTrial(err) => err.severity(),
            Self::Pharmacokinetics(err) => err.severity(),
            Self::Engineering(err) => err.severity(),
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::ClinicalTrial(err) => err.visit_fields(visitor),
            Self::Pharmacokinetics(err) => err.visit_fields(visitor),
            Self::Engineering(err) => err.visit_fields(visitor),
        }
        visitor.record_str("domain", "domain_medicine");
    }
}
