//! # Scientific Analytics, Competitive Ratings & Quantitative Humanities
//!
//! Vertical Tier 3 domain crate hosting multi-competitor rankings (`Plackett-Luce`,
//! `Bradley-Terry`), psychometrics (`1PL`/`2PL`/`3PL` IRT, Samejima GRM, `EAP`/`MAP`, `CAT`),
//! demography (`Leslie`, `Lefkovitch`, Euler-Lotka, SVD `Lee-Carter`), stylometry (`Burrows's Delta`,
//! Yule's $K$, `Zipf-Mandelbrot`, n-grams), mathematical music theory (`Tonnetz`, prime-limit
//! tuning, Bjorklund rhythms, Plomp-Levelt roughness), and relocated sports/wagering/favoritism
//! solvers (`elo`, `glicko2`, `market_pricing`, `match_models`, `favoritism`).
// [cite:analytics]

/// Leslie/Lefkovitch projection matrices, Euler-Lotka solvers, and SVD Lee-Carter mortality.
pub mod demography;
/// Venue-adjusted Elo ratings, batch schedules, and fair market converters.
pub mod elo;
/// Satirical Unified Favoritism Theory (`Experimental`) socio-mathematical model.
pub mod favoritism;
/// Glicko-2 rating system with rating deviation and volatility tracking.
pub mod glicko2;
/// Bookmaker overround removal, `+EV`, arbitrage, Dutching, middling, and hedging.
pub mod market_pricing;
/// 2D score grids, Poisson/bivariate-Poisson/Dixon-Coles match models, and MLE calibration.
pub mod match_models;
/// Prime-limit tuning lattices, Tonnetz operators, Bjorklund rhythms, and Plomp-Levelt roughness.
pub mod music_theory;
/// 1PL/2PL/3PL IRT, Samejima GRM, EAP/MAP scoring, Fisher CAT, and Cronbach/McDonald reliability.
pub mod psychometrics;
/// Stagewise Plackett-Luce and Bradley-Terry multi-competitor ranking estimators.
pub mod rankings;
/// Burrows's Delta, Yule's K, Zipf-Mandelbrot fitting, and preallocated n-gram attribution.
pub mod stylometry;

/// Error types for `domain_analytics` modules.
pub use crate::error;
