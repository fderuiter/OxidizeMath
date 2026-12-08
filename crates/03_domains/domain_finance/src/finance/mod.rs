//! # Quantitative Finance, Portfolio & Competitive Market Modeling
//!
//! Vertical Tier 3 domain crate hosting portfolio optimization, Kelly criterion sizing,
//! Black-Scholes-Merton option pricing, Gaussian copulas, market pricing/devigging,
//! and Elo / Glicko-2 competitive rating systems.

pub mod black_scholes;
pub mod copula;
pub mod elo;
pub mod glicko2;
pub mod implied_vol;
pub mod kelly;
pub mod market_pricing;
pub mod microstructure;
pub mod options;
pub mod portfolio;
pub mod rough_vol;
pub mod vol_surface;
pub mod yield_curves;

/// Error types for `domain_finance` modules.
pub use crate::error;

// [cite:quantitative_finance]
