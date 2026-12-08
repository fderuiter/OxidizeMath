// [cite:cs]
use super::{
    CodingError, CryptoError, DspError, FormalVerificationError, IsosurfaceError, StreamingError,
    SystemsError, VisionError, VoxelGridError,
};
use engine_linalg::LinalgError;
use engine_spectral::SpectralError;
use math_commons::error::{ArenaError, MathCommonsError, MathError};
use math_diagnostics::define_umbrella_error;
use math_rng::RngError;
use pure_math::error::PureMathError;

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `domain_cs` solvers and upstream math engines.
    #[derive(Debug)]
    pub enum CsDomainError {
        /// Marching Cubes isosurface extraction error.
        Isosurface(IsosurfaceError),
        /// Volumetric voxel grid construction error.
        VoxelGrid(VoxelGridError),
        /// Computer vision registration, calibration, or epipolar geometry error.
        Vision(VisionError),
        /// Digital signal processing filterbank, IIR/FIR, or LPC error.
        Dsp(DspError),
        /// Sublinear streaming sketch or static filter error.
        Streaming(StreamingError),
        /// Queueing network, vector clock, or quorum analyzer error.
        Systems(SystemsError),
        /// Post-quantum cryptography, signature, or bilinear pairing error.
        Crypto(CryptoError),
        /// Channel error-correction or entropy coding error.
        Coding(CodingError),
        /// SAT, SMT, automata, or temporal model-checking error.
        FormalVerification(FormalVerificationError),
        /// Foundational `#![no_std]` byte-arena workspace error.
        Arena(ArenaError),
        /// Deterministic PRNG stream error.
        Rng(RngError),
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Foundational `#![no_std]` linear algebra engine error.
        Linalg(LinalgError),
        /// Foundational `#![no_std]` spectral and wavelet transform engine error.
        Spectral(SpectralError),
        /// Upstream `pure_math` umbrella error.
        PureMath(PureMathError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        &'static str => Math(MathError),
    }
}
