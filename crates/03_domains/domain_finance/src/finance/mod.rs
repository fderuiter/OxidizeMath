//! # Quantitative Finance & Portfolio Optimization
//!
//! Vertical Tier 3 domain crate hosting portfolio optimization, Kelly criterion sizing,
//! Black-Scholes-Merton option pricing, and Gaussian copulas.

/// Closed-form Black-Scholes-Merton European option pricing and analytical Greeks.
pub mod black_scholes;
/// Gaussian copula pricing and zero-allocation correlated parlay simulation.
pub mod copula;
/// Kelly criterion and multi-state convex bankroll allocation.
pub mod kelly;
/// Constrained Markowitz mean-variance portfolio optimization.
pub mod portfolio;

/// Error types for `domain_finance` modules.
pub use crate::error;

// [cite:clinical_trials_statistics]
