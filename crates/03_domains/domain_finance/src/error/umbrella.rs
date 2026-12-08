// [cite:quantitative_finance]
//! Crate-level umbrella error for `domain_finance`.

use super::{
    CopulaError, EloError, Glicko2Error, ImpliedVolError, KellyError, MarketPricingError,
    MicrostructureError, OptionPricingError, PortfolioError, RoughVolError, VolSurfaceError,
    YieldCurveError,
};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use thiserror::Error;

/// Crate-level umbrella error aggregating all `domain_finance` module errors.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FinanceError {
    /// Black-Scholes option pricing error.
    #[error(transparent)]
    OptionPricing(#[from] OptionPricingError),
    /// Implied volatility inversion error.
    #[error(transparent)]
    ImpliedVol(#[from] ImpliedVolError),
    /// Rough volatility Volterra kernel error.
    #[error(transparent)]
    RoughVol(#[from] RoughVolError),
    /// Fourier or SABR volatility surface error.
    #[error(transparent)]
    VolSurface(#[from] VolSurfaceError),
    /// Affine yield curve or short-rate model error.
    #[error(transparent)]
    YieldCurve(#[from] YieldCurveError),
    /// Limit order book or market microstructure error.
    #[error(transparent)]
    Microstructure(#[from] MicrostructureError),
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
    /// Differential-equation and stochastic integrator engine error.
    #[error(transparent)]
    Diffeq(#[from] engine_diffeq::DiffeqError),
    /// Optimal-control and execution engine error.
    #[error(transparent)]
    Opt(#[from] engine_opt::error::OptError),
    /// Partial differential equation and FFT engine error.
    #[error(transparent)]
    Pde(#[from] engine_pde::PdeError),
}

impl Diagnostic for FinanceError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::OptionPricing(err) => err.severity(),
            Self::ImpliedVol(err) => err.severity(),
            Self::RoughVol(err) => err.severity(),
            Self::VolSurface(err) => err.severity(),
            Self::YieldCurve(err) => err.severity(),
            Self::Microstructure(err) => err.severity(),
            Self::Copula(err) => err.severity(),
            Self::Elo(err) => err.severity(),
            Self::Glicko2(err) => err.severity(),
            Self::Kelly(err) => err.severity(),
            Self::MarketPricing(err) => err.severity(),
            Self::Portfolio(err) => err.severity(),
            Self::Arena(err) => err.severity(),
            Self::Diffeq(err) => err.severity(),
            Self::Opt(err) => err.severity(),
            Self::Pde(err) => err.severity(),
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::OptionPricing(err) => err.visit_fields(visitor),
            Self::ImpliedVol(err) => err.visit_fields(visitor),
            Self::RoughVol(err) => err.visit_fields(visitor),
            Self::VolSurface(err) => err.visit_fields(visitor),
            Self::YieldCurve(err) => err.visit_fields(visitor),
            Self::Microstructure(err) => err.visit_fields(visitor),
            Self::Copula(err) => err.visit_fields(visitor),
            Self::Elo(err) => err.visit_fields(visitor),
            Self::Glicko2(err) => err.visit_fields(visitor),
            Self::Kelly(err) => err.visit_fields(visitor),
            Self::MarketPricing(err) => err.visit_fields(visitor),
            Self::Portfolio(err) => err.visit_fields(visitor),
            Self::Arena(err) => err.visit_fields(visitor),
            Self::Diffeq(err) => err.visit_fields(visitor),
            Self::Opt(err) => err.visit_fields(visitor),
            Self::Pde(err) => err.visit_fields(visitor),
        }
        visitor.record_str("domain", "domain_finance");
    }
}
