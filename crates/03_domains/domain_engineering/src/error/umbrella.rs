use super::{BatteryError, HardwareError, RadarError};
use engine_diffeq::KalmanError;
use engine_linalg::LinalgError;
use engine_opt::error::{FitError, OptError};
use engine_spectral::SpectralError;
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::define_umbrella_error;
use pure_math::error::{
    AnalysisError, LinearAlgebraError, OptimizationError, PureMathError, TransformError,
};

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `domain_engineering` solvers and upstream math engines.
    #[derive(Debug)]
    pub enum EngineeringDomainError {
        /// Battery state-of-health and aging calibration error.
        Battery(BatteryError),
        /// CNC machining and UART hardware calculation error.
        Hardware(HardwareError),
        /// Radar array, MUSIC estimation, and tracking error.
        Radar(RadarError),
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Foundational `#![no_std]` curve-fitting solver error.
        Fit(FitError),
        /// Foundational `#![no_std]` optimization, control, DP, MFG, and Nash engine error.
        Opt(OptError),
        /// Foundational `#![no_std]` Kalman filter tracking error.
        Kalman(KalmanError),
        /// Foundational `#![no_std]` linear algebra engine error.
        Linalg(LinalgError),
        /// Foundational `#![no_std]` spectral and wavelet transform engine error.
        Spectral(SpectralError),
        /// Upstream `pure_math` umbrella error.
        PureMath(PureMathError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        AnalysisError => PureMath(PureMathError),
        LinearAlgebraError => PureMath(PureMathError),
        OptimizationError => PureMath(PureMathError),
        TransformError => PureMath(PureMathError),
        ArenaError => MathCommons(MathCommonsError),
        ShaderEmitError => MathCommons(MathCommonsError),
        EvalError => MathCommons(MathCommonsError),
        GlslError => MathCommons(MathCommonsError),
        LexError => MathCommons(MathCommonsError),
        ParseError => MathCommons(MathCommonsError),
        &'static str => Math(MathError),
    }
}
