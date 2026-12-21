#[cfg(feature = "topology")]
use super::KnotError;
#[cfg(feature = "algebra")]
use super::{AmbsError, BraidError, EllipticCurveError, LaurentError};
#[cfg(feature = "analysis")]
use super::{
    AnalysisError, EvolutionError, GameTheoryError, OptimizationError, StochasticError,
    TransformError,
};
#[cfg(feature = "discrete")]
use super::{FractranError, GraphTheoryError, WardropError};
#[cfg(feature = "geometry")]
use super::{HyperbolicError, MeshExportError, Su11HyperbolicError, TensorError};
use super::{
    KellyError, LinearAlgebraError, MarkovError, NumberTheoryError, OuError, TdaError, ZipError,
};
#[cfg(feature = "statistics")]
use super::{
    MarkovIoError, MonteCarloError, PointCloudIoError, PoissonError, QueueingError, RiskError,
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
    #[cfg(feature = "analysis")]
    #[error("{0}")]
    GameTheory(#[from] GameTheoryError),
    /// Kelly criterion error.
    #[error("{0}")]
    Kelly(#[from] KellyError),
    /// Markov process error.
    #[error("{0}")]
    Markov(#[from] MarkovError),
    /// Markov CSV/JSON interchange import error.
    #[cfg(feature = "statistics")]
    #[error("{0}")]
    MarkovIo(#[from] MarkovIoError),
    /// Watertight parametric surface manifold mesh export error.
    #[cfg(feature = "geometry")]
    #[error("{0}")]
    MeshExport(#[from] MeshExportError),
    /// Monte Carlo, quasi-Monte Carlo, and bootstrap estimation error.
    #[cfg(feature = "statistics")]
    #[error("{0}")]
    MonteCarlo(#[from] MonteCarloError),
    /// Point-cloud CSV/TSV/JSON import or persistence export error.
    #[cfg(feature = "statistics")]
    #[error("{0}")]
    PointCloudIo(#[from] PointCloudIoError),
    /// Number theory error.
    #[error("{0}")]
    NumberTheory(#[from] NumberTheoryError),
    /// Ornstein-Uhlenbeck process error.
    #[error("{0}")]
    Ou(#[from] OuError),
    /// Homogeneous or inhomogeneous Poisson process error.
    #[cfg(feature = "statistics")]
    #[error("{0}")]
    Poisson(#[from] PoissonError),
    /// Birth-death queueing model error.
    #[cfg(feature = "statistics")]
    #[error("{0}")]
    Queueing(#[from] QueueingError),
    /// Statistical tail-risk, drawdown, and return-ratio error.
    #[cfg(feature = "statistics")]
    #[error("{0}")]
    Risk(#[from] RiskError),
    /// Topological data analysis error.
    #[error("{0}")]
    Tda(#[from] TdaError),
    /// Zero-inflated Poisson regression error.
    #[error("{0}")]
    Zip(#[from] ZipError),
    /// Amicable/sociable number theory error.
    #[cfg(feature = "algebra")]
    #[error("{0}")]
    Ambs(#[from] AmbsError),
    /// Numerical root-finding and analysis error.
    #[cfg(feature = "analysis")]
    #[error("{0}")]
    Analysis(#[from] AnalysisError),
    /// Artin braid group error.
    #[cfg(feature = "algebra")]
    #[error("{0}")]
    Braid(#[from] BraidError),
    /// Elliptic curve error.
    #[cfg(feature = "algebra")]
    #[error("{0}")]
    EllipticCurve(#[from] EllipticCurveError),
    /// Knot theory and skein invariant error.
    #[cfg(feature = "topology")]
    #[error("{0}")]
    Knot(#[from] KnotError),
    /// Laurent polynomial exponent, span, or integer coefficient error.
    #[cfg(feature = "algebra")]
    #[error("{0}")]
    Laurent(#[from] LaurentError),
    /// Unified numerical evolution engine error.
    #[cfg(feature = "analysis")]
    #[error("{0}")]
    Evolution(#[from] EvolutionError),
    /// Prime-exponent FRACTRAN register machine error.
    #[cfg(feature = "discrete")]
    #[error("{0}")]
    Fractran(#[from] FractranError),
    /// Graph theory solver or interchange error.
    #[cfg(feature = "discrete")]
    #[error("{0}")]
    GraphTheory(#[from] GraphTheoryError),
    /// Wardrop congestion routing equilibrium error.
    #[cfg(feature = "discrete")]
    #[error("{0}")]
    Wardrop(#[from] WardropError),
    /// Hyperbolic geometry and geodesic billiard error.
    #[cfg(feature = "geometry")]
    #[error("{0}")]
    Hyperbolic(#[from] HyperbolicError),
    /// Intrinsic `SU(1,1)` hyperbolic geometry error.
    #[cfg(feature = "geometry")]
    #[error("{0}")]
    Su11Hyperbolic(#[from] Su11HyperbolicError),
    /// Numerical linear algebra error.
    #[error("{0}")]
    LinearAlgebra(#[from] LinearAlgebraError),
    /// Mathematical optimization error.
    #[cfg(feature = "analysis")]
    #[error("{0}")]
    Optimization(#[from] OptimizationError),
    /// Stochastic simulation error.
    #[cfg(feature = "analysis")]
    #[error("{0}")]
    Stochastic(#[from] StochasticError),
    /// Tensor calculus error.
    #[cfg(feature = "geometry")]
    #[error("{0}")]
    Tensor(#[from] TensorError),
    /// Spectral transform error.
    #[cfg(feature = "analysis")]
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

#[cfg(feature = "analysis")]
impl From<engine_opt::OptError> for PureMathError {
    #[verified_engine::verified]
    fn from(err: engine_opt::OptError) -> Self {
        Self::Optimization(OptimizationError::from(err))
    }
}

#[cfg(feature = "discrete")]
impl From<engine_graph::GraphError> for PureMathError {
    fn from(err: engine_graph::GraphError) -> Self {
        Self::GraphTheory(GraphTheoryError::from(err))
    }
}
