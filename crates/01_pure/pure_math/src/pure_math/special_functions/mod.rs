//! Special Functions.
//!
//! Solutions to specific differential equations often encountered in physics and engineering.
//! This module provides implementations for Bessel functions, Legendre polynomials,
//! and other orthogonal polynomials.

/// Submodule providing `bessel` types, traits, and algorithms.
pub mod bessel;
/// Pure-Rust continuous probability distribution evaluators (`Normal`, `ChiSquared`, `StudentsT`).
pub mod distributions;
/// Submodule providing `gamma_beta` types, traits, and algorithms.
pub mod gamma_beta;
/// Submodule providing `legendre` types, traits, and algorithms.
pub mod legendre;
/// Submodule providing `polynomials` types, traits, and algorithms.
pub mod polynomials;

// [cite:attention_is_all_you_need_rust]
