//! # Quantitative Finance, Portfolio & Competitive Market Modeling
//!
//! Vertical Tier 3 domain crate hosting portfolio optimization, Kelly criterion sizing,
//! Black-Scholes-Merton option pricing, Gaussian copulas, market pricing/devigging,
//! and Elo / Glicko-2 competitive rating systems.

/// Closed-form Black-Scholes-Merton European option pricing and analytical Greeks.
pub mod black_scholes;
/// Gaussian copula pricing and zero-allocation correlated parlay simulation.
pub mod copula;
/// Venue-adjusted Elo ratings, batch schedules, and fair market converters.
pub mod elo;
/// Glicko-2 rating system with rating deviation and volatility tracking.
pub mod glicko2;
/// Kelly criterion and multi-state convex bankroll allocation.
pub mod kelly;
/// Bookmaker overround removal, `+EV`, arbitrage, Dutching, middling, and hedging.
pub mod market_pricing;
/// Constrained Markowitz mean-variance portfolio optimization.
pub mod portfolio;

/// Error types for `domain_finance` modules.
pub use crate::error;

// [cite:clinical_trials_statistics]
