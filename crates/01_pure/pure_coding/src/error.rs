// [cite:pure_coding]
//! Stack-allocated `#![no_std]` error types for `pure_coding`.

use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

/// Result alias for `pure_coding` operations.
pub type CodingResult<T> = Result<T, CodingError>;

/// Typed failure modes across finite fields, polynomial rings, linear/cyclic codes, and Reed-Solomon decoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CodingError {
    /// Attempted inversion or division by the additive identity $0 \in \mathbb{F}_q$ or non-unit.
    DivisionByZero,
    /// Input or output slice length did not match the expected block or message dimension.
    DimensionMismatch {
        /// Expected slice length.
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Caller buffer capacity was too small to hold polynomial or matrix output.
    ScratchCapacityExceeded {
        /// Minimum required capacity.
        required: usize,
        /// Provided slice length.
        available: usize,
    },
    /// Element integer representative exceeded the field modulus or bit-width.
    InvalidFieldElement {
        /// Supplied value.
        value: u32,
        /// Exclusive upper bound / modulus.
        modulus: u32,
    },
    /// Modulus polynomial was reducible, zero, or had invalid degree for $\mathbb{F}_{p^m}$.
    InvalidModulusPolynomial,
    /// Generator/parity-check matrices or cyclic generator violated $G H^\top = 0$ or $g(x) \mid (x^n - 1)$.
    InvalidCodeParameters,
    /// Received word exceeded the decoder's unique error-correction radius $t = \lfloor(d - 1)/2\rfloor$.
    UncorrectableErrors {
        /// Number of locator degree / syndrome weight errors observed.
        detected_errors: usize,
        /// Maximum correctable weight $t$.
        max_correctable: usize,
    },
}

impl fmt::Display for CodingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::DivisionByZero => f.write_str("division or inversion by zero in finite field"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::ScratchCapacityExceeded {
                required,
                available,
            } => write!(
                f,
                "scratch buffer too small: required {required}, got {available}"
            ),
            Self::InvalidFieldElement { value, modulus } => {
                write!(
                    f,
                    "field element {value} out of range for modulus {modulus}"
                )
            }
            Self::InvalidModulusPolynomial => {
                f.write_str("invalid or reducible extension field modulus polynomial")
            }
            Self::InvalidCodeParameters => {
                f.write_str("invalid linear or cyclic code generator/parity parameters")
            }
            Self::UncorrectableErrors {
                detected_errors,
                max_correctable,
            } => write!(
                f,
                "uncorrectable codeword error pattern (detected {detected_errors}, max {max_correctable})"
            ),
        }
    }
}

impl core::error::Error for CodingError {}

impl Diagnostic for CodingError {
    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "CodingError");
        visitor.record_display("description", self);
    }
}
