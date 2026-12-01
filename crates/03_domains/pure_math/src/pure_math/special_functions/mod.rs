//! Special Functions.
//!
//! Solutions to specific differential equations often encountered in physics and engineering.
//! This module provides implementations for Bessel functions, Legendre polynomials,
//! and other orthogonal polynomials.

/// Submodule providing `bessel` types, traits, and algorithms.
pub mod bessel;
/// Submodule providing `gamma_beta` types, traits, and algorithms.
pub mod gamma_beta;
/// Submodule providing `legendre` types, traits, and algorithms.
pub mod legendre;
/// Submodule providing `polynomials` types, traits, and algorithms.
pub mod polynomials;

pub(super) const MAX_EXP_F64: f64 = 709.782_712_893_384;
const SUBNORMAL_CUTOFF_LOG: f64 = -700.0;
const UNDERFLOW_FLOOR_LOG: f64 = -746.0;
const SUBNORMAL_SHIFT: f64 = 500.0;

/// Evaluates `sign * exp(log_val)` across normal, subnormal (`[-746, -700]`), and overflow domains.
#[inline]
#[verified_engine::verified]
pub(super) fn exp_subnormal_signed(sign: f64, log_val: f64) -> f64 {
    if log_val.is_nan() {
        return f64::NAN;
    }
    if log_val < UNDERFLOW_FLOOR_LOG {
        return 0.0;
    }
    if log_val > MAX_EXP_F64 {
        return sign * f64::INFINITY;
    }
    let mag = if log_val < SUBNORMAL_CUTOFF_LOG {
        (log_val + SUBNORMAL_SHIFT).exp() * (-SUBNORMAL_SHIFT).exp()
    } else {
        log_val.exp()
    };
    sign * mag
}

// [cite:attention_is_all_you_need_rust]
