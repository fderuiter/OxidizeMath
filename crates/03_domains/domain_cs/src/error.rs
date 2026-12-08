// [cite:cs]
//! Typed leaf errors and crate-level umbrella error for `domain_cs`.

use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;
use thiserror::Error;

/// Errors returned by Marching Cubes isosurface mesh extraction.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum IsosurfaceError {
    /// The grid dimensions are too small (must be at least 2x2x2).
    #[error("Invalid isosurface grid: {0}")]
    InvalidGrid(String),
    /// Wrapped centralized mathematical error.
    #[error("{0}")]
    Math(#[from] math_commons::error::MathError),
}

/// Errors returned by `cs::vision` registration, calibration, and epipolar geometry solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum VisionError {
    /// Insufficient correspondences or mismatched point-cloud dimensions.
    #[error("Vision dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected count or length.
        expected: usize,
        /// Actual count or length.
        actual: usize,
    },
    /// Invalid numerical parameter (e.g. non-finite coordinate, non-positive threshold).
    #[error("Invalid vision parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
    },
    /// Degenerate geometric configuration (collinear points, rank deficiency, or no inliers).
    #[error("Degenerate geometry: {reason}")]
    DegenerateGeometry {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Wrapped linear algebra solver error.
    #[error("Vision linear algebra error: {0}")]
    Linalg(#[from] engine_linalg::LinalgError),
    /// Preallocated scratch arena is too small.
    #[error("Vision workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by `cs::dsp` spectral filterbank, IIR/FIR, and LPC solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DspError {
    /// Invalid filter order, sample rate, cutoff frequency, or window length.
    #[error("Invalid DSP parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Input/output buffer length mismatch.
    #[error("DSP buffer mismatch: expected {expected}, got {actual}")]
    BufferMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Singular Toeplitz autocorrelation system or unstable reflection coefficient.
    #[error("Singular or unstable DSP system: {reason}")]
    UnstableSystem {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Wrapped spectral transform error.
    #[error("DSP spectral error: {0}")]
    Spectral(#[from] engine_spectral::SpectralError),
    /// Preallocated scratch arena is too small.
    #[error("DSP workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by `cs::streaming` sublinear sketches and static filters.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum StreamingError {
    /// Invalid sketch precision, compression, width, depth, or quantile parameter.
    #[error("Invalid streaming parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Sketch configuration mismatch during merge or empty sketch query.
    #[error("Incompatible sketch operation: {reason}")]
    IncompatibleSketch {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Static XorFilter construction failed to peel hypergraph within attempt budget.
    #[error("Static filter construction failed after {attempts} attempts")]
    BuildFailed {
        /// Number of hash-seed attempts tried.
        attempts: usize,
    },
    /// Preallocated scratch arena is too small.
    #[error("Streaming workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by `cs::systems` Jackson networks, vector clocks, and quorum analyzers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SystemsError {
    /// Dimension or node-index mismatch.
    #[error("Systems dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected count.
        expected: usize,
        /// Actual count.
        actual: usize,
    },
    /// Invalid rate, probability, or parameter value.
    #[error("Invalid systems parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Queueing network node is unstable ($\rho_i \ge 1$) or routing matrix is non-substochastic.
    #[error("Unstable queueing network at node {node}: utilization = {utilization:.4}")]
    UnstableNetwork {
        /// Unstable station index.
        node: usize,
        /// Station utilization.
        utilization: f64,
    },
    /// Wrapped linear algebra solver error.
    #[error("Systems linear algebra error: {0}")]
    Linalg(#[from] engine_linalg::LinalgError),
    /// Preallocated scratch arena is too small.
    #[error("Systems workspace error: {0}")]
    Arena(#[from] ArenaError),
}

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

impl Diagnostic for IsosurfaceError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Math(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Math(err) = self {
            err.visit_fields(visitor);
        }
        visitor.record_str("error_type", "IsosurfaceError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for VoxelGridError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "VoxelGridError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for VisionError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Linalg(err) => err.severity(),
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::Linalg(err) => err.visit_fields(visitor),
            Self::Arena(err) => err.visit_fields(visitor),
            _ => {}
        }
        visitor.record_str("error_type", "VisionError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for DspError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Spectral(err) => err.severity(),
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::Spectral(err) => err.visit_fields(visitor),
            Self::Arena(err) => err.visit_fields(visitor),
            _ => {}
        }
        visitor.record_str("error_type", "DspError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for StreamingError {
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
        visitor.record_str("error_type", "StreamingError");
        visitor.record_display("description", self);
    }
}

impl Diagnostic for SystemsError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Linalg(err) => err.severity(),
            Self::Arena(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::Linalg(err) => err.visit_fields(visitor),
            Self::Arena(err) => err.visit_fields(visitor),
            _ => {}
        }
        visitor.record_str("error_type", "SystemsError");
        visitor.record_display("description", self);
    }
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
pub use crate::cs::geometry::isosurface::types::VoxelGridError;
pub use umbrella::CsDomainError;
