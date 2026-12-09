use super::{
    AmbsError, AnalysisError, BraidError, EllipticCurveError, EvolutionError, FractranError,
    GameTheoryError, GraphTheoryError, HyperbolicError, KellyError, KnotError, LaurentError,
    LinearAlgebraError, MarkovError, MonteCarloError, NumberTheoryError, OptimizationError,
    OuError, PoissonError, QueueingError, RiskError, StochasticError, Su11HyperbolicError,
    TdaError, TensorError, TransformError, WardropError, ZipError,
};
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::Diagnostic;
use math_scalars::{LinalgError, ScalarError};
use thiserror::Error;

/// Extensible crate-level umbrella error for `pure_math` algorithms and foundational math errors.
#[non_exhaustive]
#[derive(Debug, Error, Diagnostic)]
#[diagnostic(
    umbrella,
    forward(
        MathCommons => [EvalError, GlslError, LexError, ParseError, ArenaError, ShaderEmitError],
        LinearAlgebra => [LinalgError],
        Math => [&'static str],
    )
)]
pub enum PureMathError {
    /// Evolutionary and game-theoretic solver error.
    #[error("{0}")]
    GameTheory(#[from] GameTheoryError),
    /// Kelly criterion error.
    #[error("{0}")]
    Kelly(#[from] KellyError),
    /// Markov process error.
    #[error("{0}")]
    Markov(#[from] MarkovError),
    /// Monte Carlo, quasi-Monte Carlo, and bootstrap estimation error.
    #[error("{0}")]
    MonteCarlo(#[from] MonteCarloError),
    /// Number theory error.
    #[error("{0}")]
    NumberTheory(#[from] NumberTheoryError),
    /// Ornstein-Uhlenbeck process error.
    #[error("{0}")]
    Ou(#[from] OuError),
    /// Homogeneous or inhomogeneous Poisson process error.
    #[error("{0}")]
    Poisson(#[from] PoissonError),
    /// Birth-death queueing model error.
    #[error("{0}")]
    Queueing(#[from] QueueingError),
    /// Statistical tail-risk, drawdown, and return-ratio error.
    #[error("{0}")]
    Risk(#[from] RiskError),
    /// Topological data analysis error.
    #[error("{0}")]
    Tda(#[from] TdaError),
    /// Zero-inflated Poisson regression error.
    #[error("{0}")]
    Zip(#[from] ZipError),
    /// Amicable/sociable number theory error.
    #[error("{0}")]
    Ambs(#[from] AmbsError),
    /// Numerical root-finding and analysis error.
    #[error("{0}")]
    Analysis(#[from] AnalysisError),
    /// Artin braid group error.
    #[error("{0}")]
    Braid(#[from] BraidError),
    /// Elliptic curve error.
    #[error("{0}")]
    EllipticCurve(#[from] EllipticCurveError),
    /// Knot theory and skein invariant error.
    #[error("{0}")]
    Knot(#[from] KnotError),
    /// Laurent polynomial exponent, span, or integer coefficient error.
    #[error("{0}")]
    Laurent(#[from] LaurentError),
    /// Unified numerical evolution engine error.
    #[error("{0}")]
    Evolution(#[from] EvolutionError),
    /// Prime-exponent FRACTRAN register machine error.
    #[error("{0}")]
    Fractran(#[from] FractranError),
    /// Graph theory solver or interchange error.
    #[error("{0}")]
    GraphTheory(#[from] GraphTheoryError),
    /// Wardrop congestion routing equilibrium error.
    #[error("{0}")]
    Wardrop(#[from] WardropError),
    /// Hyperbolic geometry and geodesic billiard error.
    #[error("{0}")]
    Hyperbolic(#[from] HyperbolicError),
    /// Intrinsic `SU(1,1)` hyperbolic geometry error.
    #[error("{0}")]
    Su11Hyperbolic(#[from] Su11HyperbolicError),
    /// Numerical linear algebra error.
    #[error("{0}")]
    LinearAlgebra(#[from] LinearAlgebraError),
    /// Mathematical optimization error.
    #[error("{0}")]
    Optimization(#[from] OptimizationError),
    /// Stochastic simulation error.
    #[error("{0}")]
    Stochastic(#[from] StochasticError),
    /// Tensor calculus error.
    #[error("{0}")]
    Tensor(#[from] TensorError),
    /// Spectral transform error.
    #[error("{0}")]
    Transform(#[from] TransformError),
    /// Foundational mathematical kernel error.
    #[error("{0}")]
    Math(#[from] MathError),
    /// Foundational `math_commons` umbrella error.
    #[error("{0}")]
    MathCommons(#[from] MathCommonsError),
    /// Foundational `math_scalars` error.
    #[error("{0}")]
    Scalar(#[from] ScalarError),
}
