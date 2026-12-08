// [cite:cs]
use super::{CodingError, CryptoError, FormalVerificationError};
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_rng::RngError;
use pure_math::error::PureMathError;
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_cs` solvers and upstream math engines.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CsDomainError {
    /// Post-quantum cryptography, signature, or bilinear pairing error.
    #[error("{0}")]
    Crypto(#[from] CryptoError),
    /// Channel error-correction or entropy coding error.
    #[error("{0}")]
    Coding(#[from] CodingError),
    /// SAT, SMT, automata, or temporal model-checking error.
    #[error("{0}")]
    FormalVerification(#[from] FormalVerificationError),
    /// Foundational `#![no_std]` byte-arena workspace error.
    #[error("{0}")]
    Arena(#[from] ArenaError),
    /// Deterministic PRNG stream error.
    #[error("{0}")]
    Rng(#[from] RngError),
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] MathError),
    /// Foundational `math_commons` umbrella error.
    #[error("{0}")]
    MathCommons(#[from] MathCommonsError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}

impl From<&'static str> for CsDomainError {
    #[verified_engine::verified]
    fn from(reason: &'static str) -> Self {
        Self::Math(MathError::from(reason))
    }
}

impl CsDomainError {
    #[verified_engine::verified]
    fn as_diagnostic(&self) -> &dyn Diagnostic {
        match self {
            Self::Crypto(err) => err,
            Self::Coding(err) => err,
            Self::FormalVerification(err) => err,
            Self::Arena(err) => err,
            Self::Rng(err) => err,
            Self::Math(err) => err,
            Self::MathCommons(err) => err,
            Self::PureMath(err) => err,
        }
    }
}

impl Diagnostic for CsDomainError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        self.as_diagnostic().severity()
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        self.as_diagnostic().visit_fields(visitor);
        visitor.record_str("umbrella_type", "CsDomainError");
    }
}
