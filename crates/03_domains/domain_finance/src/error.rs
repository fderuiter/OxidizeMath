// [cite:clinical_trials_statistics]
//! Typed leaf errors and crate-level umbrella error for `domain_finance`.

use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use pure_math::error::AnalysisError;
use thiserror::Error;

/// Errors returned by bookmaker devigging, `+EV`, arbitrage, Dutching, middle, and hedge calculators.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum MarketPricingError {
    /// Fewer outcomes were supplied than required by the market or calculator.
    #[error("Insufficient outcomes: got {count}, require at least {min_required}")]
    InsufficientOutcomes {
        /// Supplied outcome count.
        count: usize,
        /// Minimum required outcome count.
        min_required: usize,
    },
    /// Supplied outcome slice exceeds fixed stack capacity `MAX_MARKET_OUTCOMES`.
    #[error("Too many outcomes: got {count}, maximum zero-allocation capacity is {max_supported}")]
    TooManyOutcomes {
        /// Supplied outcome count.
        count: usize,
        /// Maximum supported stack outcome count.
        max_supported: usize,
    },
    /// Input and output slices do not have matching lengths.
    #[error("Slice length mismatch: expected {expected}, got {actual}")]
    SliceLengthMismatch {
        /// Expected slice length.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// Outcome index exceeds the market slice length.
    #[error("Outcome index {index} is out of bounds for market of {outcome_count} outcomes")]
    OutcomeIndexOutOfBounds {
        /// Requested zero-based outcome index.
        index: usize,
        /// Total outcomes in the market slice.
        outcome_count: usize,
    },
    /// Duplicate outcome index supplied in a Dutching subset selection.
    #[error("Duplicate outcome index {index} in subset selection")]
    DuplicateOutcomeIndex {
        /// Repeated zero-based outcome index.
        index: usize,
    },
    /// Non-finite or non-playable decimal odds (`<= 1.0`).
    #[error("Invalid decimal odds: {value} (must be finite and > 1.0)")]
    InvalidOdds {
        /// Invalid decimal odds value.
        value: f64,
    },
    /// Non-positive or non-finite market booksum (`sum(1 / O_i)`).
    #[error("Market booksum must be finite and positive (got {booksum})")]
    NonPositiveOverround {
        /// Computed raw booksum.
        booksum: f64,
    },
    /// Cross-book reciprocal odds sum is `>= 1.0`, leaving no risk-free arbitrage.
    #[error("No arbitrage opportunity: reciprocal sum {reciprocal_sum} >= 1.0")]
    NoArbitrage {
        /// Combined implied probability sum `sum(1 / O_i)`.
        reciprocal_sum: f64,
    },
    /// Positive target profit cannot be locked when selected reciprocal sum is `>= 1.0`.
    #[error("Target profit is infeasible when reciprocal sum {reciprocal_sum} >= 1.0")]
    InfeasibleTargetProfit {
        /// Combined implied probability sum across selected contenders.
        reciprocal_sum: f64,
    },
    /// Non-finite or non-positive stake, budget, or target profit parameter.
    #[error("Stake or budget must be finite and positive (got {value})")]
    InvalidStakeOrBudget {
        /// Invalid stake or budget scalar.
        value: f64,
    },
    /// Requested downside profit floor exceeds the equal-profit hedge ceiling.
    #[error(
        "Target profit floor {floor} exceeds maximum attainable guaranteed profit {max_guaranteed_profit}"
    )]
    UnattainableFloor {
        /// Requested minimum profit floor.
        floor: f64,
        /// Maximum equalized profit attainable at current hedge odds.
        max_guaranteed_profit: f64,
    },
    /// Probability value is non-finite or outside `[0.0, 1.0]`.
    #[error("Invalid probability: {value} (must be finite and in [0.0, 1.0])")]
    InvalidProbability {
        /// Invalid probability scalar.
        value: f64,
    },
    /// Numerical root-finding failure during `Power` or `Shin` calibration.
    #[error("Root-finding solver failed during devigging: {0}")]
    Solver(#[from] AnalysisError),
}

/// Enumeration `Glicko2Error` classifying Glicko2Error variants.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum Glicko2Error {
    /// Invalid rating value.
    #[error("rating must be finite (got {value})")]
    InvalidRating {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid rating deviation (must be positive).
    #[error("rating deviation must be positive and finite (got {value})")]
    InvalidRatingDeviation {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid volatility (must be positive).
    #[error("volatility must be positive and finite (got {value})")]
    InvalidVolatility {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid system constant tau (must be between 0.3 and 1.2).
    #[error("system constant tau must be in [0.3, 1.2] and finite (got {value})")]
    InvalidSystemConstant {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid opponent count (must be at least 1).
    #[error("invalid opponent count ({count})")]
    InvalidOpponentCount {
        /// Value for `count` (count).
        count: usize,
    },
    /// Volatility convergence failed after maximum iterations.
    #[error("volatility iteration failed to converge after {iterations} steps")]
    VolatilityConvergenceFailed {
        /// Value for `iterations` (iterations).
        iterations: usize,
    },
    /// Invalid score (must be between 0 and 1).
    #[error("match score must be in [0.0, 1.0] and finite (got {value})")]
    InvalidScore {
        /// Value for `value` (value).
        value: f64,
    },
    /// Empty match results provided.
    #[error("match results cannot be empty")]
    EmptyMatchResults,
    /// Roster index referenced by a tournament match or pairing is out of bounds.
    #[error("player index {index} is out of bounds for roster of length {roster_len}")]
    PlayerIndexOutOfBounds {
        /// Value for `index` (index).
        index: usize,
        /// Value for `roster_len` (roster len).
        roster_len: usize,
    },
    /// A tournament match or pairing pitted a player against themselves.
    #[error("self-match is not permitted for player index {player_index}")]
    SelfMatch {
        /// Value for `player_index` (player index).
        player_index: usize,
    },
    /// Tournament schedule or pairing requires at least two players.
    #[error("at least 2 players are required for tournament pairings (got {count})")]
    InsufficientPlayers {
        /// Value for `count` (count).
        count: usize,
    },
    /// Slice dimensions passed to a batch tournament routine did not match.
    #[error("buffer length mismatch (expected {expected}, got {actual})")]
    DimensionMismatch {
        /// Value for `expected` (expected).
        expected: usize,
        /// Value for `actual` (actual).
        actual: usize,
    },
}

/// Errors returned by sports Elo rating updates, batch schedules, and line converters.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum EloError {
    /// Elo rating is non-finite (`NaN` or infinite).
    #[error("Elo rating must be finite (got {value})")]
    InvalidRating {
        /// Value for `value` (value).
        value: f64,
    },
    /// Logistic scale parameter is non-positive or non-finite.
    #[error("Elo logistic scale must be positive and finite (got {value})")]
    InvalidScale {
        /// Value for `value` (value).
        value: f64,
    },
    /// Elo update factor `K` is non-positive or non-finite.
    #[error("Elo K-factor must be positive and finite (got {value})")]
    InvalidKFactor {
        /// Value for `value` (value).
        value: f64,
    },
    /// Home-advantage rating offset is non-finite.
    #[error("Elo home-advantage offset must be finite (got {value})")]
    InvalidHomeAdvantage {
        /// Value for `value` (value).
        value: f64,
    },
    /// Match outcome score lies outside `[0.0, 1.0]` or is non-finite.
    #[error("match score must be in [0.0, 1.0] and finite (got {value})")]
    InvalidScore {
        /// Value for `value` (value).
        value: f64,
    },
    /// Seasonal mean-regression weight `theta` lies outside `[0.0, 1.0]` or is non-finite.
    #[error("regression factor theta must be in [0.0, 1.0] and finite (got {value})")]
    InvalidRegressionFactor {
        /// Value for `value` (value).
        value: f64,
    },
    /// Elo-points-per-goal spread conversion factor is non-positive or non-finite.
    #[error("Elo points-per-goal scale must be positive and finite (got {value})")]
    InvalidPointsPerElo {
        /// Value for `value` (value).
        value: f64,
    },
    /// Win probability is `0.0` or `1.0` and cannot produce finite two-way moneyline odds.
    #[error(
        "win probability must lie strictly in (0.0, 1.0) to quote moneyline odds (got {value})"
    )]
    DegenerateProbability {
        /// Value for `value` (value).
        value: f64,
    },
    /// Team roster index is out of bounds for the supplied roster slice.
    #[error("team index {index} is out of bounds for roster of length {roster_len}")]
    PlayerIndexOutOfBounds {
        /// Value for `index` (index).
        index: usize,
        /// Value for `roster_len` (roster len).
        roster_len: usize,
    },
    /// Match schedule attempted to pair a team against itself.
    #[error("self-match is not permitted for team index {team_index}")]
    SelfMatch {
        /// Value for `team_index` (team index).
        team_index: usize,
    },
    /// Output or scratch slice length did not match the roster length.
    #[error("buffer length mismatch (expected {expected}, got {actual})")]
    DimensionMismatch {
        /// Value for `expected` (expected).
        expected: usize,
        /// Value for `actual` (actual).
        actual: usize,
    },
}

/// Enumeration `CopulaError` classifying CopulaError variants.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum CopulaError {
    /// Invalid probability (must be in [0, 1]).
    #[error("Invalid copula probability {value} (must be in [0, 1])")]
    InvalidProbability {
        /// Value for `value` (value).
        value: f64,
    },
    /// Invalid correlation (must be in [-1, 1]).
    #[error("Invalid correlation coefficient {value} (must be in [-1, 1])")]
    InvalidCorrelation {
        /// Value for `value` (value).
        value: f64,
    },
    /// Matrix is not positive definite.
    #[error("Correlation matrix is not positive definite")]
    NotPositiveDefinite,
    /// Matrix is not symmetric.
    #[error("Correlation matrix is not symmetric")]
    NotSymmetric,
    /// Variant `Math` (Math).
    #[error("Mathematical error: {0}")]
    Math(#[from] math_commons::error::MathError),
}

#[verified_engine::verified]
fn visit_named_error<D: core::fmt::Display>(
    visitor: &mut dyn DiagnosticVisitor,
    error_type: &'static str,
    err: &D,
) {
    visitor.record_str("error_type", error_type);
    visitor.record_display("description", err);
}

impl Diagnostic for MarketPricingError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "MarketPricingError", self);
    }
}

impl Diagnostic for Glicko2Error {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "Glicko2Error", self);
    }
}

impl Diagnostic for EloError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "EloError", self);
    }
}

impl Diagnostic for CopulaError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Math(math_err) = self {
            math_err.visit_fields(visitor);
        }
        visit_named_error(visitor, "CopulaError", self);
    }
}

impl Diagnostic for crate::finance::black_scholes::OptionPricingError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "OptionPricingError", self);
    }
}

impl Diagnostic for crate::finance::implied_vol::ImpliedVolError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "ImpliedVolError", self);
    }
}

impl Diagnostic for crate::finance::rough_vol::RoughVolError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "RoughVolError", self);
    }
}

impl Diagnostic for crate::finance::vol_surface::VolSurfaceError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "VolSurfaceError", self);
    }
}

impl Diagnostic for crate::finance::yield_curves::YieldCurveError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "YieldCurveError", self);
    }
}

impl Diagnostic for crate::finance::microstructure::MicrostructureError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "MicrostructureError", self);
    }
}

mod umbrella;

pub use crate::finance::{
    black_scholes::OptionPricingError, implied_vol::ImpliedVolError,
    microstructure::MicrostructureError, portfolio::PortfolioError, rough_vol::RoughVolError,
    vol_surface::VolSurfaceError, yield_curves::YieldCurveError,
};
pub use pure_math::error::KellyError;
pub use umbrella::FinanceError;
