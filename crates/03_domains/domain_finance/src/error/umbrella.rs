// [cite:clinical_trials_statistics]
//! Crate-level umbrella error for `domain_finance`.

use super::{
    CopulaError, EloError, Glicko2Error, KellyError, MarketPricingError, OptionPricingError,
    PortfolioError,
};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use thiserror::Error;

/// Crate-level umbrella error aggregating all `domain_finance` module errors.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FinanceError {
    /// Black-Scholes option pricing error.
    #[error(transparent)]
    OptionPricing(#[from] OptionPricingError),
    /// Gaussian copula or parlay pricing error.
    #[error(transparent)]
    Copula(#[from] CopulaError),
    /// Sports Elo rating error.
    #[error(transparent)]
    Elo(#[from] EloError),
    /// Glicko-2 rating system error.
    #[error(transparent)]
    Glicko2(#[from] Glicko2Error),
    /// Kelly criterion or multi-state wager sizing error.
    #[error(transparent)]
    Kelly(#[from] KellyError),
    /// Bookmaker market pricing / devigging error.
    #[error(transparent)]
    MarketPricing(#[from] MarketPricingError),
    /// Markowitz mean-variance portfolio optimization error.
    #[error(transparent)]
    Portfolio(#[from] PortfolioError),
    /// Pre-allocated `#![no_std]` byte-arena workspace error.
    #[error(transparent)]
    Arena(#[from] math_memory::ArenaError),
}

impl Diagnostic for FinanceError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::OptionPricing(err) => err.severity(),
            Self::Copula(err) => err.severity(),
            Self::Elo(err) => err.severity(),
            Self::Glicko2(err) => err.severity(),
            Self::Kelly(err) => err.severity(),
            Self::MarketPricing(err) => err.severity(),
            Self::Portfolio(err) => err.severity(),
            Self::Arena(err) => err.severity(),
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::OptionPricing(err) => err.visit_fields(visitor),
            Self::Copula(err) => err.visit_fields(visitor),
            Self::Elo(err) => err.visit_fields(visitor),
            Self::Glicko2(err) => err.visit_fields(visitor),
            Self::Kelly(err) => err.visit_fields(visitor),
            Self::MarketPricing(err) => err.visit_fields(visitor),
            Self::Portfolio(err) => err.visit_fields(visitor),
            Self::Arena(err) => err.visit_fields(visitor),
        }
        visitor.record_str("domain", "domain_finance");
    }
}
