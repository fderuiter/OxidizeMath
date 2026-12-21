// [cite:quantitative_finance]
//! Crate-level umbrella error for `domain_finance`.

use super::{
    CopulaError, ImpliedVolError, KellyError, MicrostructureError, OptionPricingError,
    PortfolioError, PortfolioIoError, RoughVolError, VolSurfaceError, YieldCurveError,
};
use math_diagnostics::Diagnostic;
use thiserror::Error;

/// Crate-level umbrella error aggregating all `domain_finance` module errors.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error, Diagnostic)]
#[diagnostic(umbrella)]
pub enum FinanceError {
    /// Black-Scholes option pricing error.
    #[error("{0}")]
    OptionPricing(#[from] OptionPricingError),
    /// Implied volatility inversion error.
    #[error("{0}")]
    ImpliedVol(#[from] ImpliedVolError),
    /// Rough volatility Volterra kernel error.
    #[error("{0}")]
    RoughVol(#[from] RoughVolError),
    /// Fourier or SABR volatility surface error.
    #[error("{0}")]
    VolSurface(#[from] VolSurfaceError),
    /// Affine yield curve or short-rate model error.
    #[error("{0}")]
    YieldCurve(#[from] YieldCurveError),
    /// Limit order book or market microstructure error.
    #[error("{0}")]
    Microstructure(#[from] MicrostructureError),
    /// Gaussian copula or parlay pricing error.
    #[error("{0}")]
    Copula(#[from] CopulaError),
    /// Kelly criterion or multi-state wager sizing error.
    #[error("{0}")]
    Kelly(#[from] KellyError),
    /// Markowitz mean-variance portfolio optimization error.
    #[error("{0}")]
    Portfolio(#[from] PortfolioError),
    /// Empirical return-series CSV/JSON import and calibration error.
    #[error("{0}")]
    PortfolioIo(#[from] PortfolioIoError),
    /// Pre-allocated `#![no_std]` byte-arena workspace error.
    #[error("{0}")]
    Arena(#[from] math_memory::ArenaError),
    /// Differential-equation and stochastic integrator engine error.
    #[error("{0}")]
    Diffeq(#[from] engine_diffeq::DiffeqError),
    /// Optimal-control and execution engine error.
    #[error("{0}")]
    Opt(#[from] engine_opt::error::OptError),
    /// Partial differential equation and FFT engine error.
    #[error("{0}")]
    Pde(#[from] engine_pde::PdeError),
}
