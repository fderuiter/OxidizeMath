//! Leaf error types for rankings, psychometrics, demography, stylometry, and music theory.

use super::sports::visit_named_error;
use engine_linalg::LinalgError;
use engine_opt::error::FitError;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;
use thiserror::Error;

/// Errors returned by Plackett-Luce and Bradley-Terry multi-competitor ranking models.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum RankingError {
    /// Fewer than two competitors were supplied.
    #[error("at least 2 competitors are required (got {count})")]
    InsufficientCompetitors {
        /// Supplied competitor count.
        count: usize,
    },
    /// Ranking or comparison list is empty or has fewer than 2 items.
    #[error("ranking observation requires at least 2 competitors (got {len})")]
    InvalidRankingLength {
        /// Observation length.
        len: usize,
    },
    /// Competitor index exceeds `0..num_competitors`.
    #[error("competitor index {index} out of bounds for {num_competitors} competitors")]
    CompetitorOutOfBounds {
        /// Out-of-bounds index.
        index: usize,
        /// Total competitor count.
        num_competitors: usize,
    },
    /// Duplicate competitor appeared within the same ranking order.
    #[error("duplicate competitor index {index} in ranking observation")]
    DuplicateCompetitor {
        /// Repeated competitor index.
        index: usize,
    },
    /// Worth parameter must be strictly positive and finite.
    #[error("competitor worth must be finite and > 0 (got {value})")]
    InvalidWorth {
        /// Invalid worth value.
        value: f64,
    },
    /// Slice length or matrix dimension mismatch.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Invalid solver configuration parameter.
    #[error("invalid ranking fit configuration: {reason}")]
    InvalidConfig {
        /// Diagnostic message.
        reason: &'static str,
    },
    /// Iterative estimation failed to converge within `max_iterations`.
    #[error("ranking estimator failed to converge after {iterations} iterations")]
    ConvergenceFailed {
        /// Iterations executed.
        iterations: usize,
    },
    /// Linear algebra error during Newton step.
    #[error("linear algebra failure during ranking Newton step: {0}")]
    Linalg(#[from] LinalgError),
    /// Byte-arena workspace error.
    #[error("arena workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by IRT, Samejima GRM, EAP/MAP scoring, CAT, and reliability solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum PsychometricsError {
    /// Item parameter (discrimination, difficulty, or guessing) is invalid.
    #[error("invalid IRT item parameter `{name}`: {value}")]
    InvalidItemParameter {
        /// Parameter name.
        name: &'static str,
        /// Invalid scalar value.
        value: f64,
    },
    /// Graded-response category thresholds are not strictly increasing.
    #[error("GRM category thresholds must be non-empty, finite, and strictly increasing")]
    InvalidThresholds,
    /// Observed response category is out of bounds for the item.
    #[error("response category {category} out of bounds for {num_categories} categories")]
    CategoryOutOfBounds {
        /// Observed category index.
        category: usize,
        /// Available category count.
        num_categories: usize,
    },
    /// Input slices have mismatched lengths or are empty.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Insufficient items or examinees for scoring or reliability estimation.
    #[error("insufficient observations: {reason}")]
    InsufficientData {
        /// Diagnostic reason.
        reason: &'static str,
    },
    /// Invalid numerical parameter (prior SD, quadrature points, or target SE).
    #[error("invalid psychometric configuration: {reason}")]
    InvalidConfig {
        /// Diagnostic reason.
        reason: &'static str,
    },
    /// Byte-arena workspace error.
    #[error("arena workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by Leslie/Lefkovitch matrices, Euler-Lotka solvers, and Lee-Carter models.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DemographyError {
    /// Matrix or age/stage dimension is invalid or mismatched.
    #[error("demography dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Fertility, survival, or mortality rate is non-finite or out of valid range.
    #[error("invalid demographic rate `{name}`: {value}")]
    InvalidRate {
        /// Rate name.
        name: &'static str,
        /// Invalid scalar value.
        value: f64,
    },
    /// Fertility schedule has zero reproductive mass (`R_0 <= 0`).
    #[error("net reproductive rate must be strictly positive (got {r0})")]
    NonPositiveReproduction {
        /// Computed $R_0$.
        r0: f64,
    },
    /// Insufficient age groups or time periods for Lee-Carter decomposition.
    #[error("insufficient demographic table dimensions: ages={ages}, years={years}")]
    InsufficientTable {
        /// Number of age groups.
        ages: usize,
        /// Number of calendar years.
        years: usize,
    },
    /// Root finder or SVD failed to converge.
    #[error("demographic solver failed to converge: {reason}")]
    ConvergenceFailed {
        /// Diagnostic reason.
        reason: &'static str,
    },
    /// Linear algebra error during Lee-Carter SVD.
    #[error("linear algebra failure during Lee-Carter SVD: {0}")]
    Linalg(#[from] LinalgError),
    /// Byte-arena workspace error.
    #[error("arena workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by Burrows's Delta, Yule's K, Zipf-Mandelbrot, and n-gram attribution.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum StylometryError {
    /// Empty corpus, feature slice, or rank table.
    #[error("empty stylometry input: {reason}")]
    EmptyInput {
        /// Diagnostic reason.
        reason: &'static str,
    },
    /// Feature vector or corpus matrix length mismatch.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Non-finite or negative frequency/count parameter.
    #[error("invalid stylometric value `{name}`: {value}")]
    InvalidValue {
        /// Parameter name.
        name: &'static str,
        /// Invalid scalar value.
        value: f64,
    },
    /// Invalid n-gram order or buffer capacity.
    #[error("invalid n-gram configuration: {reason}")]
    InvalidNgramConfig {
        /// Diagnostic reason.
        reason: &'static str,
    },
    /// Curve-fitting failure in Zipf-Mandelbrot Levenberg-Marquardt solver.
    #[error("Zipf-Mandelbrot fit error: {0}")]
    Fit(#[from] FitError),
    /// Byte-arena workspace error.
    #[error("arena workspace error: {0}")]
    Arena(#[from] ArenaError),
}

/// Errors returned by prime-limit tuning, Tonnetz operators, Bjorklund rhythms, and roughness.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MusicTheoryError {
    /// Rational frequency ratio has zero numerator or denominator.
    #[error("frequency ratio must have positive numerator and denominator (got {num}/{den})")]
    InvalidRatio {
        /// Numerator.
        num: u128,
        /// Denominator.
        den: u128,
    },
    /// Rational arithmetic overflowed `u128`.
    #[error("rational frequency ratio overflowed u128 arithmetic")]
    Overflow,
    /// Invalid prime limit or frequency/amplitude value.
    #[error("invalid acoustic parameter `{name}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Invalid value.
        value: f64,
    },
    /// Invalid Euclidean rhythm `(pulses, steps)` specification.
    #[error("invalid Euclidean rhythm E({pulses}, {steps}): require steps > 0 and pulses <= steps")]
    InvalidEuclideanRhythm {
        /// Number of pulses.
        pulses: usize,
        /// Number of steps.
        steps: usize,
    },
    /// Output slice length mismatch.
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Byte-arena workspace error.
    #[error("arena workspace error: {0}")]
    Arena(#[from] ArenaError),
}

impl Diagnostic for RankingError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "RankingError", self);
    }
}

impl Diagnostic for PsychometricsError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "PsychometricsError", self);
    }
}

impl Diagnostic for DemographyError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "DemographyError", self);
    }
}

impl Diagnostic for StylometryError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "StylometryError", self);
    }
}

impl Diagnostic for MusicTheoryError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "MusicTheoryError", self);
    }
}
