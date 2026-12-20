use thiserror::Error;

/// Type alias `Result` used across this module.
pub type Result<T> = math_commons::error::MathResult<T>;

/// Enumeration `NumberTheoryError` classifying NumberTheoryError variants.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NumberTheoryError {
    /// Variant `ParseError` (ParseError).
    #[error("Failed to parse integer from string: {0}")]
    ParseError(String),
    /// Radix supplied to `Integer::from_str_radix` was outside `2..=36`.
    #[error("Invalid integer radix {radix} (must be between 2 and 36)")]
    InvalidRadix {
        /// Invalid numeric base.
        radix: u32,
    },
    /// String literal could not be parsed as an integer in the given radix.
    #[error("Failed to parse integer literal in base {radix}")]
    InvalidIntegerLiteral {
        /// Numeric base used during parsing.
        radix: u32,
    },
    /// Modular arithmetic operation received a zero modulus.
    #[error("Modulus must be non-zero")]
    ZeroModulus,
    /// Prime-field modulus `P` was less than `2` or composite.
    #[error("Modulus {modulus} must be a prime integer greater than 1")]
    InvalidPrimeModulus {
        /// Rejected prime-field modulus.
        modulus: i64,
    },
    /// Integer element is not coprime to the modulus and has no multiplicative inverse.
    #[error("Element has no multiplicative inverse for the given modulus")]
    NoModularInverse,
    /// Attempted to invert the additive identity (`0`) in a finite field.
    #[error("Cannot invert zero element in finite field")]
    DivisionByZeroFieldElement,
    /// Variant `ModuloError` (ModuloError).
    #[error("Modulo operation failed")]
    ModuloError,
    /// Variant `ConversionError` (ConversionError).
    #[error("Conversion to usize failed")]
    ConversionError,
    /// Variant `DivisionByZeroQSeries` (DivisionByZeroQSeries).
    #[error("Division by zero QSeries")]
    DivisionByZeroQSeries,
    /// Divisor `QSeries` had a zero constant term `b_0 == 0`.
    #[error("Division by a QSeries with zero constant term")]
    DivisionByZeroConstantTerm,
}

/// Enumeration `KellyError` classifying KellyError variants.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum KellyError {
    /// Invalid probability (must be between 0 and 1).
    #[error("Invalid probability: {value} (must be between 0 and 1)")]
    InvalidProbability {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid odds (must be greater than 1.0 for decimal odds).
    #[error("Invalid odds: {value} (must be > 1.0)")]
    InvalidOdds {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid net profit multiplier (must be finite and strictly positive).
    #[error("Invalid net odds: {value} (must be finite and > 0.0)")]
    InvalidNetOdds {
        /// Rejected net profit multiplier `b`.
        value: f64,
    },
    /// Invalid American odds (must be finite with magnitude at least 100).
    #[error("Invalid American odds: {value} (must be finite with |odds| >= 100.0)")]
    InvalidAmericanOdds {
        /// Rejected American odds input.
        value: f64,
    },
    /// Invalid fractional odds (numerator and denominator must both be finite and strictly positive).
    #[error(
        "Invalid fractional odds: {numerator}/{denominator} (numerator and denominator must be finite and > 0.0)"
    )]
    InvalidFractionalOdds {
        /// Rejected fractional profit numerator.
        numerator: f64,
        /// Rejected fractional stake denominator.
        denominator: f64,
    },
    /// Invalid implied probability (must be finite and strictly inside `(0.0, 1.0)`).
    #[error(
        "Invalid implied probability: {value} (must be finite and strictly between 0.0 and 1.0)"
    )]
    InvalidImpliedProbability {
        /// Rejected implied probability input.
        value: f64,
    },
    /// Invalid fraction (must be between 0 and 1).
    #[error("Invalid fraction: {value} (must be between 0 and 1)")]
    InvalidFraction {
        /// Value for `value` (value).
        value: f64,
    },
    /// No edge (negative expected value - should not bet).
    #[error("No edge: p={probability}, odds={odds} results in negative expectation")]
    NoEdge {
        /// Value for `probability` (probability).
        probability: f64,
        /// Value for `odds` (odds).
        odds: f64,
    },
    /// Invalid bankroll amount (must be positive).
    #[error("Invalid bankroll: {value} (must be positive)")]
    InvalidBankroll {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid stake or portfolio weight (must be finite and strictly positive).
    #[error("Invalid stake or weight: {value} (must be finite and > 0)")]
    InvalidStake {
        /// Rejected stake or portfolio weight value.
        value: f64,
    },
    /// Invalid drawdown floor, target barrier, or confidence level.
    #[error("Invalid barrier configuration: floor={floor}, initial_wealth={initial_wealth}")]
    InvalidBarrier {
        /// Configured wealth floor or barrier threshold.
        floor: f64,
        /// Initial bankroll wealth.
        initial_wealth: f64,
    },
    /// Empty or insufficient bet ledger for statistical estimation.
    #[error("Insufficient bets: required at least {required}, got {actual}")]
    InsufficientBets {
        /// Minimum required number of bets.
        required: usize,
        /// Actual number of bets provided.
        actual: usize,
    },
    /// Mismatched slice or matrix dimensions across probabilities, odds, stakes, or covariances.
    #[error("Slice length mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected slice or matrix dimension.
        expected: usize,
        /// Actual slice or matrix dimension provided.
        actual: usize,
    },
    /// Covariance matrix is not symmetric positive-definite.
    #[error("Covariance matrix is not positive definite")]
    NotPositiveDefinite,
    /// Insufficient observations or assets for portfolio estimation.
    #[error("Insufficient data: required at least {required}, got {actual}")]
    InsufficientData {
        /// Minimum required observation or asset count.
        required: usize,
        /// Actual observation or asset count provided.
        actual: usize,
    },
    /// Confidence level for VaR/CVaR must lie strictly inside `(0, 1)`.
    #[error("Invalid confidence level: {value} (must be in (0, 1))")]
    InvalidConfidenceLevel {
        /// Rejected confidence level input.
        value: f64,
    },
    /// Non-finite or out-of-range portfolio / horizon parameter.
    #[error("Invalid portfolio parameter: {reason}")]
    InvalidParameter {
        /// Static diagnostic describing the invalid parameter.
        reason: &'static str,
    },
    /// Root-finding or adjustment-coefficient solver failed to bracket or converge.
    #[error("Solvency root solver failed to converge: {reason}")]
    ConvergenceFailed {
        /// Static diagnostic describing why convergence failed.
        reason: &'static str,
    },
    /// Outcome probabilities for a complete multi-state wager do not sum to 1.0.
    #[error("Invalid probability distribution: sum={sum} (must equal 1.0)")]
    InvalidProbabilityDistribution {
        /// Observed sum of state probabilities.
        sum: f64,
    },
    /// Mutually exclusive market outcome probabilities exceed 1.0.
    #[error("Invalid mutually exclusive market probabilities: sum={sum} (must be <= 1.0)")]
    InvalidMarketProbabilitySum {
        /// Observed sum of market outcome probabilities.
        sum: f64,
    },
    /// Empty market or simultaneous slate provided.
    #[error("Portfolio or market must contain at least one wager")]
    EmptyPortfolio,
    /// Market or simultaneous slate exceeds preallocated scratch capacity.
    #[error("Portfolio size {count} exceeds maximum supported capacity {max}")]
    PortfolioTooLarge {
        /// Requested portfolio wager or outcome count.
        count: usize,
        /// Maximum supported preallocated capacity.
        max: usize,
    },
    /// Invalid Busseti-Ryu-Boyd drawdown floor `alpha` or risk tolerance `beta`.
    #[error(
        "Invalid drawdown bounds: alpha={alpha}, beta={beta} (both must lie strictly in (0, 1))"
    )]
    InvalidDrawdownBounds {
        /// Drawdown fraction floor `alpha`.
        alpha: f64,
        /// Maximum tolerated drawdown probability `beta`.
        beta: f64,
    },
    /// Numerical root or convex Kelly solver failed to reach target residual within iteration cap.
    #[error("Kelly solver failed to converge after {iterations} iterations (residual={residual})")]
    SolverConvergenceFailed {
        /// Iterations executed before stopping.
        iterations: usize,
        /// Final KKT or root residual magnitude.
        residual: f64,
    },
}

#[cfg(feature = "analysis")]
mod helpers;
mod stochastic;
mod submodule_diagnostics;
mod umbrella;
#[cfg(feature = "analysis")]
pub(crate) use helpers::ensure_math;

#[cfg(feature = "algebra")]
pub use crate::pure_math::algebra::{BraidError, LaurentError};
#[cfg(feature = "discrete")]
pub use crate::pure_math::algorithmic_information::FractranError;
#[cfg(feature = "analysis")]
pub use crate::pure_math::analysis::{
    evolution::EvolutionError, evolutionary::GameTheoryError, optimization::OptimizationError,
    roots::AnalysisError, stochastic::StochasticError, transforms::TransformError,
};
#[cfg(feature = "geometry")]
pub use crate::pure_math::differential_geometry::{
    hyperbolic::Su11HyperbolicError, mesh_export::MeshExportError,
};
#[cfg(feature = "algebra")]
pub use crate::pure_math::elliptic_curves::EllipticCurveError;
#[cfg(feature = "discrete")]
pub use crate::pure_math::graph_theory::{GraphTheoryError, wardrop::WardropError};
#[cfg(feature = "geometry")]
pub use crate::pure_math::hyperbolic::HyperbolicError;
#[cfg(feature = "topology")]
pub use crate::pure_math::knot_theory::KnotError;
#[cfg(feature = "algebra")]
pub use crate::pure_math::number_theory::ambs::AmbsError;
#[cfg(feature = "statistics")]
pub use crate::pure_math::statistics::{
    markov::MarkovIoError, monte_carlo::MonteCarloError, poisson::PoissonError,
    queueing::QueueingError, risk::RiskError, tda::PointCloudIoError,
};
#[cfg(feature = "geometry")]
pub use crate::pure_math::tensor::types::TensorError;
pub use math_scalars::{LinalgError, LinearAlgebraError, ScalarError};
pub use stochastic::{MarkovError, OuError, TdaError, ZipError};
pub use umbrella::PureMathError;

#[cfg(all(
    test,
    feature = "algebra",
    feature = "analysis",
    feature = "geometry",
    feature = "topology",
    feature = "discrete",
    feature = "statistics"
))]
mod tests;
