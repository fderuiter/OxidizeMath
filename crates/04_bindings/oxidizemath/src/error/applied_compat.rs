//! Compatibility umbrella error [`AppliedError`] preserved for `oxidizemath::applied` consumers
//! after retiring the legacy `domain_applied` crate.

use super::impls::{FacadeInnerError, InnerErrorRef, fmt_inner, severity_inner, source_inner};
use super::{
    AnalysisError, ArenaError, DiffeqError, EvalError, EvolutionError, FitError, GameTheoryError,
    GlslError, KalmanError, LexError, LinalgError, LinearAlgebraError, MathCommonsError, MathError,
    MonteCarloError, OptError, OptimizationError, ParseError, PdeError, PureMathError, RiskError,
    ShaderEmitError, SpectralError, StochasticError, TensorError, WardropError,
};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

/// Extensible compatibility umbrella error for `oxidizemath::applied` shims and upstream math errors.
#[non_exhaustive]
#[derive(Debug)]
pub enum AppliedError {
    /// Foundational mathematical kernel error.
    Math(MathError),
    /// Foundational `math_commons` umbrella error.
    MathCommons(MathCommonsError),
    /// Foundational `#![no_std]` curve-fitting solver error.
    Fit(FitError),
    /// Foundational `#![no_std]` optimization, control, DP, MFG, and Nash engine error.
    Opt(OptError),
    /// Foundational `#![no_std]` differential-equation solver error.
    Diffeq(DiffeqError),
    /// Foundational `#![no_std]` Kalman filter state-estimation error.
    Kalman(KalmanError),
    /// Foundational `#![no_std]` linear algebra engine error.
    Linalg(LinalgError),
    /// Foundational `#![no_std]` partial-differential-equation solver error.
    Pde(PdeError),
    /// Foundational `#![no_std]` spectral and wavelet transform engine error.
    Spectral(SpectralError),
    /// Upstream `pure_math` umbrella error.
    PureMath(PureMathError),
}

impl AppliedError {
    #[verified_engine::verified]
    fn as_inner(&self) -> &dyn FacadeInnerError {
        match self {
            Self::Math(e) => e,
            Self::MathCommons(e) => e,
            Self::Fit(e) => e,
            Self::Opt(e) => e,
            Self::Diffeq(e) => e,
            Self::Kalman(e) => e,
            Self::Linalg(e) => e,
            Self::Pde(e) => e,
            Self::Spectral(e) => e,
            Self::PureMath(e) => e,
        }
    }
}

impl core::fmt::Display for AppliedError {
    #[verified_engine::verified]
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        fmt_inner(InnerErrorRef::Domain(self.as_inner()), f)
    }
}

impl core::error::Error for AppliedError {
    #[verified_engine::verified]
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        source_inner(InnerErrorRef::Domain(self.as_inner()))
    }
}

impl Diagnostic for AppliedError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        severity_inner(InnerErrorRef::Domain(self.as_inner()))
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        self.as_inner().as_diagnostic().visit_fields(visitor);
        visitor.record_str("umbrella_type", "AppliedError");
    }
}

macro_rules! impl_applied_from {
    ($($variant:ident($ty:ty)),* $(,)?) => {
        $(
            impl From<$ty> for AppliedError {
                #[verified_engine::verified]
                fn from(err: $ty) -> Self {
                    Self::$variant(err)
                }
            }
        )*
    };
}

macro_rules! impl_applied_forward {
    ($variant:ident => [$($ty:ty),* $(,)?]) => {
        $(
            impl From<$ty> for AppliedError {
                #[verified_engine::verified]
                fn from(err: $ty) -> Self {
                    Self::$variant(err.into())
                }
            }
        )*
    };
}

impl_applied_from!(
    Math(MathError),
    MathCommons(MathCommonsError),
    Fit(FitError),
    Opt(OptError),
    Diffeq(DiffeqError),
    Kalman(KalmanError),
    Linalg(LinalgError),
    Pde(PdeError),
    Spectral(SpectralError),
    PureMath(PureMathError),
);

impl_applied_forward!(PureMath => [
    GameTheoryError,
    AnalysisError,
    EvolutionError,
    OptimizationError,
    LinearAlgebraError,
    StochasticError,
    RiskError,
    MonteCarloError,
    TensorError,
    WardropError,
]);

impl_applied_forward!(MathCommons => [
    ArenaError,
    ShaderEmitError,
    EvalError,
    GlslError,
    LexError,
    ParseError,
]);

impl_applied_forward!(Math => [&'static str]);
