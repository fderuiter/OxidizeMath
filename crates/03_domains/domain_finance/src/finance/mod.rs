//! # Quantitative Finance, Portfolio & Competitive Market Modeling
//!
//! Vertical Tier 3 domain crate hosting portfolio optimization, Kelly criterion sizing,
//! Black-Scholes-Merton option pricing, Gaussian copulas, market pricing/devigging,
//! and Elo / Glicko-2 competitive rating systems.

/// Closed-form Black-Scholes-Merton European option pricing and analytical Greeks.
pub mod black_scholes;
pub mod copula;
pub mod elo;
/// Glicko-2 rating system with rating deviation and volatility tracking.
pub mod glicko2;
/// Safeguarded rational Halley-Brent implied volatility inversion.
pub mod implied_vol;
pub mod kelly;
pub mod market_pricing;
/// Discrete limit order books, Avellaneda-Stoikov quoting, and Hawkes Almgren-Chriss execution.
pub mod microstructure;
/// Cox-Ross-Rubinstein American trees, Reiner-Rubinstein barriers, and Kemna-Vorst geometric Asians.
pub mod options;
/// Constrained Markowitz mean-variance portfolio optimization.
pub mod portfolio;
/// Zero-allocation hybrid Volterra FFT convolution and Rough Bergomi ($H < 0.5$) smiles.
pub mod rough_vol;
/// Carr-Madan FFT Heston smiles, quadrature benchmarks, and Hagan SABR implied volatility.
pub mod vol_surface;
/// Affine Vasicek, CIR, and Hull-White short-rate bond pricing, spot yields, and forward curves.
pub mod yield_curves;

/// Error types for `domain_finance` modules.
pub use crate::error;

// [cite:quantitative_finance]
