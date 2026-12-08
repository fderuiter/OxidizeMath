// [cite:analytics]
//! Crate-level umbrella error for `domain_analytics`.

use super::{
    DemographyError, EloError, Glicko2Error, MarketPricingError, MatchModelError, MusicTheoryError,
    PsychometricsError, RankingError, StylometryError,
};
use engine_linalg::LinalgError;
use engine_opt::error::FitError;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ArenaError;
use pure_math::error::{AnalysisError, KellyError};
use thiserror::Error;

/// Crate-level umbrella error aggregating all `domain_analytics` module errors.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error)]
pub enum AnalyticsError {
    /// Multi-competitor Plackett-Luce / Bradley-Terry ranking error.
    #[error(transparent)]
    Ranking(#[from] RankingError),
    /// Psychometrics (IRT, GRM, CAT, reliability) error.
    #[error(transparent)]
    Psychometrics(#[from] PsychometricsError),
    /// Demography (Leslie, Lefkovitch, Euler-Lotka, Lee-Carter) error.
    #[error(transparent)]
    Demography(#[from] DemographyError),
    /// Stylometry (Burrows's Delta, Yule's K, Zipf-Mandelbrot, n-grams) error.
    #[error(transparent)]
    Stylometry(#[from] StylometryError),
    /// Mathematical music theory (tuning, Tonnetz, Bjorklund, roughness) error.
    #[error(transparent)]
    MusicTheory(#[from] MusicTheoryError),
    /// Match-model (Poisson, bivariate Poisson, Dixon-Coles) error.
    #[error(transparent)]
    MatchModel(#[from] MatchModelError),
    /// Sports Elo rating error.
    #[error(transparent)]
    Elo(#[from] EloError),
    /// Glicko-2 rating system error.
    #[error(transparent)]
    Glicko2(#[from] Glicko2Error),
    /// Bookmaker market pricing / devigging error.
    #[error(transparent)]
    MarketPricing(#[from] MarketPricingError),
    /// Pre-allocated `#![no_std]` byte-arena workspace error.
    #[error(transparent)]
    Arena(#[from] ArenaError),
    /// Foundational linear algebra engine error.
    #[error(transparent)]
    Linalg(#[from] LinalgError),
    /// Foundational curve-fitting engine error.
    #[error(transparent)]
    Fit(#[from] FitError),
    /// Upstream numerical analysis root-finding error.
    #[error(transparent)]
    Analysis(#[from] AnalysisError),
    /// Upstream Kelly wager-type validation error.
    #[error(transparent)]
    Kelly(#[from] KellyError),
}

impl AnalyticsError {
    #[verified_engine::verified]
    fn as_diagnostic(&self) -> &dyn Diagnostic {
        match self {
            Self::Ranking(err) => err,
            Self::Psychometrics(err) => err,
            Self::Demography(err) => err,
            Self::Stylometry(err) => err,
            Self::MusicTheory(err) => err,
            Self::MatchModel(err) => err,
            Self::Elo(err) => err,
            Self::Glicko2(err) => err,
            Self::MarketPricing(err) => err,
            Self::Arena(err) => err,
            Self::Linalg(err) => err,
            Self::Fit(err) => err,
            Self::Analysis(err) => err,
            Self::Kelly(err) => err,
        }
    }
}

impl Diagnostic for AnalyticsError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        self.as_diagnostic().severity()
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        self.as_diagnostic().visit_fields(visitor);
        visitor.record_str("domain", "domain_analytics");
    }
}
