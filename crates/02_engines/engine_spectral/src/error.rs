// [cite:engine_spectral]
//! Stack-allocated `#![no_std]` diagnostic error type for [`crate`] spectral solvers.

use core::fmt;
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;

/// Stack-allocated `#![no_std]` error enum returned by `engine_spectral` routines.
///
/// ## Mathematical Formulation
/// Encodes domain preconditions on discrete sequence lengths $N \ge 1$, buffer capacities,
/// finite scalar entries $x_n \in \mathbb{C}$, and `SolverWorkspace` byte budgets.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(1)$ formatting and zero-allocation [`DiagnosticVisitor`] traversal.
/// - **Space**: $\mathcal{O}(1)$ stack representation (`Copy`, zero heap indirection).
///
/// ## Error Bounds & Conditioning
/// Fail-closed validation rejects empty, mismatched, non-finite, or overflowing dimensions before
/// mutating output slices.
///
/// # Examples
/// ```rust
/// use engine_spectral::SpectralError;
/// use math_diagnostics::Diagnostic;
///
/// let err = SpectralError::EmptyInput;
/// assert_eq!(err.code(), "SPEC-001");
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SpectralError {
    /// Transform input sequence or grid had zero length.
    EmptyInput,

    /// Radix-2-only kernel received a length that is zero or not a power of two.
    NonPowerOfTwo {
        /// Rejected sequence length.
        length: usize,
    },

    /// Two-dimensional grid width or height was zero or overflowed element indexing.
    InvalidDimension {
        /// Grid width (columns).
        width: usize,
        /// Grid height (rows).
        height: usize,
    },

    /// Caller-supplied input or output slice length did not match required element count.
    BufferLengthMismatch {
        /// Expected element count.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },

    /// STFT or window parameters violated `window_len >= 1` or `hop_size >= 1`.
    InvalidWindowConfig {
        /// Window frame length.
        window_len: usize,
        /// Frame hop stride.
        hop_size: usize,
    },

    /// Discrete wavelet decomposition level was zero or `length` was not divisible by $2^{\text{level}}$.
    InvalidWaveletLevel {
        /// Input signal length.
        length: usize,
        /// Requested decomposition level.
        level: usize,
    },

    /// Sample rate, spiral radius, or bandwidth parameter was non-finite or non-positive.
    InvalidParameter,

    /// Signal or chirp parameter contained `NaN` or `Inf`.
    NonFiniteInput,

    /// Checked index or convolution buffer size calculation overflowed `usize`.
    ArithmeticOverflow,

    /// Underlying `SolverWorkspace` byte-arena allocation failure.
    Workspace(ArenaError),
}

impl SpectralError {
    /// Returns the static type identifier `"SpectralError"`.
    #[inline]
    pub const fn error_type(&self) -> &'static str {
        "SpectralError"
    }

    /// Returns the stable diagnostic error code (`SPEC-001`..`SPEC-010`).
    #[inline]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptyInput => "SPEC-001",
            Self::NonPowerOfTwo { .. } => "SPEC-002",
            Self::InvalidDimension { .. } => "SPEC-003",
            Self::BufferLengthMismatch { .. } => "SPEC-004",
            Self::InvalidWindowConfig { .. } => "SPEC-005",
            Self::InvalidWaveletLevel { .. } => "SPEC-006",
            Self::InvalidParameter => "SPEC-007",
            Self::NonFiniteInput => "SPEC-008",
            Self::ArithmeticOverflow => "SPEC-009",
            Self::Workspace(_) => "SPEC-010",
        }
    }

    /// Maps this [`SpectralError`] into a foundational [`MathError`].
    #[inline]
    #[verified_engine::verified]
    pub fn into_math_error(self) -> MathError {
        match self {
            Self::BufferLengthMismatch { expected, actual } => MathError::DimensionMismatch {
                expected: Dimension(expected),
                actual: Dimension(actual),
            },
            Self::Workspace(err) => MathError::from(err),
            Self::EmptyInput => MathError::NumericalError {
                reason: "Spectral input buffer cannot be empty",
            },
            Self::NonPowerOfTwo { .. } => MathError::NumericalError {
                reason: "Radix-2 spectral transform requires power-of-two length",
            },
            Self::InvalidDimension { .. } => MathError::NumericalError {
                reason: "Spectral 2D grid dimensions must be non-zero",
            },
            Self::InvalidWindowConfig { .. } => MathError::NumericalError {
                reason: "Invalid STFT window length or hop size",
            },
            Self::InvalidWaveletLevel { .. } => MathError::NumericalError {
                reason: "Signal length must be divisible by 2^level for DWT",
            },
            Self::InvalidParameter => MathError::NumericalError {
                reason: "Invalid spectral parameter",
            },
            Self::NonFiniteInput => MathError::NumericalError {
                reason: "Spectral input contains NaN or infinite values",
            },
            Self::ArithmeticOverflow => MathError::NumericalError {
                reason: "Spectral buffer dimension overflowed usize",
            },
        }
    }
}

impl fmt::Display for SpectralError {
    #[verified_engine::verified]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "Spectral input buffer cannot be empty"),
            Self::NonPowerOfTwo { length } => {
                write!(
                    f,
                    "Radix-2 transform length {length} must be a power of two"
                )
            }
            Self::InvalidDimension { width, height } => {
                write!(
                    f,
                    "Invalid 2D spectral grid dimensions ({width} x {height})"
                )
            }
            Self::BufferLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "Spectral buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidWindowConfig {
                window_len,
                hop_size,
            } => write!(
                f,
                "Invalid STFT configuration (window_len={window_len}, hop_size={hop_size})"
            ),
            Self::InvalidWaveletLevel { length, level } => write!(
                f,
                "Invalid wavelet level {level} for signal of length {length}"
            ),
            Self::InvalidParameter => write!(f, "Invalid spectral parameter"),
            Self::NonFiniteInput => write!(f, "Spectral input contains non-finite scalar values"),
            Self::ArithmeticOverflow => write!(f, "Spectral dimension arithmetic overflowed usize"),
            Self::Workspace(inner) => fmt::Display::fmt(inner, f),
        }
    }
}

impl core::error::Error for SpectralError {
    #[verified_engine::verified]
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Workspace(inner) => Some(inner),
            _ => None,
        }
    }
}

impl From<ArenaError> for SpectralError {
    #[inline]
    #[verified_engine::verified]
    fn from(err: ArenaError) -> Self {
        Self::Workspace(err)
    }
}

impl Diagnostic for SpectralError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        debug_assert!(!self.code().is_empty() && !self.error_type().is_empty());
        if let Self::Workspace(inner) = self {
            inner.visit_fields(visitor);
        }
        visitor.record_str("error_type", self.error_type());
        visitor.record_str("code", self.code());
        visitor.record_display("description", self);
        match self {
            Self::NonPowerOfTwo { length } => visitor.record_usize("length", *length),
            Self::InvalidDimension { width, height } => {
                visitor.record_usize("width", *width);
                visitor.record_usize("height", *height);
            }
            Self::BufferLengthMismatch { expected, actual } => {
                visitor.record_usize("expected", *expected);
                visitor.record_usize("actual", *actual);
            }
            Self::InvalidWindowConfig {
                window_len,
                hop_size,
            } => {
                visitor.record_usize("window_len", *window_len);
                visitor.record_usize("hop_size", *hop_size);
            }
            Self::InvalidWaveletLevel { length, level } => {
                visitor.record_usize("length", *length);
                visitor.record_usize("level", *level);
            }
            Self::EmptyInput
            | Self::InvalidParameter
            | Self::NonFiniteInput
            | Self::ArithmeticOverflow
            | Self::Workspace(_) => {}
        }
    }
}
