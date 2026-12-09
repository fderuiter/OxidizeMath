// [cite:analytics]
//! Crate-level umbrella error for `domain_analytics`.

use super::{
    DemographyError, EloError, Glicko2Error, MarketPricingError, MatchModelError, MusicTheoryError,
    PsychometricsError, RankingError, StylometryError,
};
use engine_linalg::LinalgError;
use engine_opt::error::FitError;
use math_diagnostics::Diagnostic;
use math_memory::ArenaError;
use pure_math::error::{AnalysisError, KellyError};
use thiserror::Error;

/// Crate-level umbrella error aggregating all `domain_analytics` module errors.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error, Diagnostic)]
#[diagnostic(umbrella)]
pub enum AnalyticsError {
    /// Multi-competitor Plackett-Luce / Bradley-Terry ranking error.
    #[error("{0}")]
    Ranking(#[from] RankingError),
    /// Psychometrics (IRT, GRM, CAT, reliability) error.
    #[error("{0}")]
    Psychometrics(#[from] PsychometricsError),
    /// Demography (Leslie, Lefkovitch, Euler-Lotka, Lee-Carter) error.
    #[error("{0}")]
    Demography(#[from] DemographyError),
    /// Stylometry (Burrows's Delta, Yule's K, Zipf-Mandelbrot, n-grams) error.
    #[error("{0}")]
    Stylometry(#[from] StylometryError),
    /// Mathematical music theory (tuning, Tonnetz, Bjorklund, roughness) error.
    #[error("{0}")]
    MusicTheory(#[from] MusicTheoryError),
    /// Match-model (Poisson, bivariate Poisson, Dixon-Coles) error.
    #[error("{0}")]
    MatchModel(#[from] MatchModelError),
    /// Sports Elo rating error.
    #[error("{0}")]
    Elo(#[from] EloError),
    /// Glicko-2 rating system error.
    #[error("{0}")]
    Glicko2(#[from] Glicko2Error),
    /// Bookmaker market pricing / devigging error.
    #[error("{0}")]
    MarketPricing(#[from] MarketPricingError),
    /// Pre-allocated `#![no_std]` byte-arena workspace error.
    #[error("{0}")]
    Arena(#[from] ArenaError),
    /// Foundational linear algebra engine error.
    #[error("{0}")]
    Linalg(#[from] LinalgError),
    /// Foundational curve-fitting engine error.
    #[error("{0}")]
    Fit(#[from] FitError),
    /// Upstream numerical analysis root-finding error.
    #[error("{0}")]
    Analysis(#[from] AnalysisError),
    /// Upstream Kelly wager-type validation error.
    #[error("{0}")]
    Kelly(#[from] KellyError),
}
