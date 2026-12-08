// [cite:quantitative_finance]
//! Crate-level umbrella error for `domain_finance`.

use super::{
    CopulaError, ImpliedVolError, KellyError, MicrostructureError, OptionPricingError,
    PortfolioError, RoughVolError, VolSurfaceError, YieldCurveError,
};
use math_diagnostics::define_umbrella_error;

define_umbrella_error! {
    /// Crate-level umbrella error aggregating all `domain_finance` module errors.
    #[derive(Debug, Clone, PartialEq)]
    pub enum FinanceError {
        /// Black-Scholes option pricing error.
        OptionPricing(OptionPricingError),
        /// Implied volatility inversion error.
        ImpliedVol(ImpliedVolError),
        /// Rough volatility Volterra kernel error.
        RoughVol(RoughVolError),
        /// Fourier or SABR volatility surface error.
        VolSurface(VolSurfaceError),
        /// Affine yield curve or short-rate model error.
        YieldCurve(YieldCurveError),
        /// Limit order book or market microstructure error.
        Microstructure(MicrostructureError),
        /// Gaussian copula or parlay pricing error.
        Copula(CopulaError),
        /// Kelly criterion or multi-state wager sizing error.
        Kelly(KellyError),
        /// Markowitz mean-variance portfolio optimization error.
        Portfolio(PortfolioError),
        /// Pre-allocated `#![no_std]` byte-arena workspace error.
        Arena(math_memory::ArenaError),
        /// Differential-equation and stochastic integrator engine error.
        Diffeq(engine_diffeq::DiffeqError),
        /// Optimal-control and execution engine error.
        Opt(engine_opt::error::OptError),
        /// Partial differential equation and FFT engine error.
        Pde(engine_pde::PdeError),
    }
    method_attrs: [#[verified_engine::verified]],
}
