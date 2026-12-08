// [cite:cs]
//! Typed leaf errors and crate-level umbrella error for `domain_cs`.

use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;
use thiserror::Error;

/// Errors returned by post-quantum cryptography, signature, and bilinear pairing kernels.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CryptoError {
    /// Input key, ciphertext, signature, or buffer length did not match expected protocol size.
    #[error("Cryptographic buffer length mismatch: expected {expected}, got {actual}")]
    InvalidLength {
        /// Expected byte or element count.
        expected: usize,
        /// Actual provided count.
        actual: usize,
    },
    /// Cryptographic parameter or scalar is outside the valid group or ring domain.
    #[error("Invalid cryptographic parameter `{name}`: {reason}")]
    InvalidParameter {
        /// Parameter identifier.
        name: &'static str,
        /// Diagnostic reason for rejection.
        reason: &'static str,
    },
    /// Signature or proof verification failed.
    #[error("Cryptographic verification failed: {reason}")]
    VerificationFailed {
        /// Diagnostic failure description.
        reason: &'static str,
    },
    /// Bounded rejection-sampling loop reached its safety iteration cap.
    #[error("Rejection sampling exceeded {max_attempts} bounded attempts")]
    SamplingExhausted {
        /// Maximum permitted iterations.
        max_attempts: usize,
    },
    /// Preallocated scratch arena or output slice is too small.
    #[error("Cryptography workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by CRC, Hamming SECDED, Reed-Solomon, LDPC, Polar, and ANS codecs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CodingError {
    /// Input or output slice length does not satisfy codec block or capacity bounds.
    #[error("Codec length mismatch: expected {expected}, got {actual}")]
    InvalidLength {
        /// Expected byte or symbol count.
        expected: usize,
        /// Actual provided count.
        actual: usize,
    },
    /// Codec parameter (parity symbols, block length, frequency sum, etc.) is invalid.
    #[error("Invalid codec parameter `{name}`: {reason}")]
    InvalidParameter {
        /// Parameter identifier.
        name: &'static str,
        /// Diagnostic reason for rejection.
        reason: &'static str,
    },
    /// Received codeword contains more errors than the code can correct.
    #[error("Uncorrectable channel error: {reason}")]
    Uncorrectable {
        /// Diagnostic error description.
        reason: &'static str,
    },
    /// Preallocated scratch arena or output buffer is too small.
    #[error("Coding workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by Tseitin CNF, CDCL SAT, difference-logic SMT, automata, and temporal checkers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FormalVerificationError {
    /// Formula, clause, state, or transition index is out of bounds.
    #[error("Index {index} out of bounds (limit {limit})")]
    IndexOutOfBounds {
        /// Offending index.
        index: usize,
        /// Exclusive upper bound.
        limit: usize,
    },
    /// Invalid solver parameter, empty structure, or mismatched slice length.
    #[error("Invalid formal verification parameter `{name}`: {reason}")]
    InvalidParameter {
        /// Parameter identifier.
        name: &'static str,
        /// Diagnostic reason for rejection.
        reason: &'static str,
    },
    /// Solver reached its bounded iteration or conflict limit without concluding.
    #[error("Solver reached bounded iteration limit ({max_steps})")]
    BoundExceeded {
        /// Maximum permitted iterations.
        max_steps: usize,
    },
    /// Preallocated scratch arena or output slice is too small.
    #[error("Formal verification workspace error: {0}")]
    Arena(#[from] ArenaError),
}

impl Diagnostic for CryptoError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Arena(err) = self {
            err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "CryptoError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for CodingError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Arena(err) = self {
            err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "CodingError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for FormalVerificationError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Arena(err) = self {
            err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "FormalVerificationError");
        visitor.record_display("description", self);
    }
}

mod umbrella;
pub use umbrella::CsDomainError;
