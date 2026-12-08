// [cite:analytics]
//! Typed leaf errors and crate-level umbrella error for `domain_analytics`.

mod domains;
mod sports;
mod umbrella;

pub use domains::{
    DemographyError, MusicTheoryError, PsychometricsError, RankingError, StylometryError,
};
pub use pure_math::error::KellyError;
pub use sports::{EloError, Glicko2Error, MarketPricingError, MatchModelError};
pub use umbrella::AnalyticsError;
