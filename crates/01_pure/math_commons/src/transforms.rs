// [cite:math_commons]
//! Shared `#![no_std]` spectral transform error and trait abstractions.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
#[cfg(feature = "alloc")]
use num_complex::Complex64;
use thiserror::Error;

/// Stack-allocated errors returned by discrete spectral transform trait implementations.
#[derive(Error, Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TransformError {
    /// Input buffer dimension violated transform size constraints.
    #[error("Input dimensions must be a power of 2")]
    InvalidDimension,
    /// Input buffer was empty.
    #[error("Input buffer is empty")]
    EmptyInput,
}

impl TransformError {
    /// Stable diagnostic code identifying this [`TransformError`] variant.
    #[inline]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidDimension => "XFORM-001",
            Self::EmptyInput => "XFORM-002",
        }
    }
}

impl Diagnostic for TransformError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        debug_assert!(!self.code().is_empty());
        visitor.record_str("error_type", "TransformError");
        visitor.record_str("code", self.code());
        visitor.record_display("description", self);
    }
}

/// Trait abstracting forward (time-to-frequency) and inverse (frequency-to-time) discrete transforms.
#[cfg(feature = "alloc")]
pub trait SpectralTransform {
    /// Computes the forward discrete Fourier transform $X_k = \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N}$.
    #[verified_engine::verified]
    fn forward(&mut self, input: &[Complex64]) -> Result<Vec<Complex64>, TransformError>;

    /// Computes the normalized inverse discrete Fourier transform $x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k e^{+2\pi i k n / N}$.
    #[verified_engine::verified]
    fn inverse(&mut self, input: &[Complex64]) -> Result<Vec<Complex64>, TransformError>;
}
