// [cite:cs]
use super::{
    CodingError, CryptoError, DspError, FormalVerificationError, IsosurfaceError, StreamingError,
    SystemsError, VisionError, VoxelGridError,
};
use engine_linalg::LinalgError;
use engine_spectral::SpectralError;
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::Diagnostic;
use math_rng::RngError;
use pure_math::error::PureMathError;
use thiserror::Error;

/// Extensible crate-level umbrella error for `domain_cs` solvers and upstream math engines.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(umbrella, forward(Math => [&'static str]))]
pub enum CsDomainError {
    /// Marching Cubes isosurface extraction error.
    #[error("{0}")]
    Isosurface(#[from] IsosurfaceError),
    /// Volumetric voxel grid construction error.
    #[error("{0}")]
    VoxelGrid(#[from] VoxelGridError),
    /// Computer vision registration, calibration, or epipolar geometry error.
    #[error("{0}")]
    Vision(#[from] VisionError),
    /// Digital signal processing filterbank, IIR/FIR, or LPC error.
    #[error("{0}")]
    Dsp(#[from] DspError),
    /// Sublinear streaming sketch or static filter error.
    #[error("{0}")]
    Streaming(#[from] StreamingError),
    /// Queueing network, vector clock, or quorum analyzer error.
    #[error("{0}")]
    Systems(#[from] SystemsError),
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
    /// Foundational `#![no_std]` linear algebra engine error.
    #[error("{0}")]
    Linalg(#[from] LinalgError),
    /// Foundational `#![no_std]` spectral and wavelet transform engine error.
    #[error("{0}")]
    Spectral(#[from] SpectralError),
    /// Upstream `pure_math` umbrella error.
    #[error("{0}")]
    PureMath(#[from] PureMathError),
}
