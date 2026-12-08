// [cite:analytics]
//! Crate-level umbrella error for `domain_analytics`.

use super::{
    DemographyError, EloError, Glicko2Error, MarketPricingError, MatchModelError, MusicTheoryError,
    PsychometricsError, RankingError, StylometryError,
};
use engine_linalg::LinalgError;
use engine_opt::error::FitError;
use math_diagnostics::define_umbrella_error;
use math_memory::ArenaError;
use pure_math::error::{AnalysisError, KellyError};

define_umbrella_error! {
    /// Crate-level umbrella error aggregating all `domain_analytics` module errors.
    #[derive(Debug, Clone, PartialEq)]
    pub enum AnalyticsError {
        /// Multi-competitor Plackett-Luce / Bradley-Terry ranking error.
        Ranking(RankingError),
        /// Psychometrics (IRT, GRM, CAT, reliability) error.
        Psychometrics(PsychometricsError),
        /// Demography (Leslie, Lefkovitch, Euler-Lotka, Lee-Carter) error.
        Demography(DemographyError),
        /// Stylometry (Burrows's Delta, Yule's K, Zipf-Mandelbrot, n-grams) error.
        Stylometry(StylometryError),
        /// Mathematical music theory (tuning, Tonnetz, Bjorklund, roughness) error.
        MusicTheory(MusicTheoryError),
        /// Match-model (Poisson, bivariate Poisson, Dixon-Coles) error.
        MatchModel(MatchModelError),
        /// Sports Elo rating error.
        Elo(EloError),
        /// Glicko-2 rating system error.
        Glicko2(Glicko2Error),
        /// Bookmaker market pricing / devigging error.
        MarketPricing(MarketPricingError),
        /// Pre-allocated `#![no_std]` byte-arena workspace error.
        Arena(ArenaError),
        /// Foundational linear algebra engine error.
        Linalg(LinalgError),
        /// Foundational curve-fitting engine error.
        Fit(FitError),
        /// Upstream numerical analysis root-finding error.
        Analysis(AnalysisError),
        /// Upstream Kelly wager-type validation error.
        Kelly(KellyError),
    }
    method_attrs: [#[verified_engine::verified]],
}
