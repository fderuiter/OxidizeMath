//! # Hurwitz-Kronecker Class Number
//!
//! This module implements the Hurwitz-Kronecker class number and related formulas.

use super::class_number::{MAX_DISCRIMINANT_MAGNITUDE, checked_class_number};
use crate::error::NumberTheoryError;

/// Maximum prime modulus `p` accepted by Hurwitz-Kronecker trace summation formulas.
pub const MAX_HURWITZ_SUM_PRIME: u64 = 100_000;

/// Fallibly calculates the weighted class number $h_w(d)$ for negative discriminant $d$.
///
/// # Errors
///
/// Returns [`NumberTheoryError::DiscriminantMagnitudeExceedsCap`] when $|d| >$ [`MAX_DISCRIMINANT_MAGNITUDE`].
#[verified_engine::verified]
pub fn checked_weighted_class_number(d: i64) -> Result<f64, NumberTheoryError> {
    if d >= 0 {
        return Ok(0.0);
    }
    let d_i128 = i128::from(d);
    if (-d_i128) as u128 > MAX_DISCRIMINANT_MAGNITUDE {
        return Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap);
    }
    if d == -3 {
        return Ok(1.0 / 3.0);
    }
    if d == -4 {
        return Ok(1.0 / 2.0);
    }
    let rem4 = d_i128.rem_euclid(4);
    if rem4 != 0 && rem4 != 1 {
        return Ok(0.0);
    }
    Ok(checked_class_number(d)? as f64)
}

/// Calculates the weighted class number $h_w(d)$ as defined in the paper (`0.0` above cap or for non-discriminants).
#[must_use]
#[verified_engine::verified]
pub fn weighted_class_number(d: i64) -> f64 {
    checked_weighted_class_number(d).unwrap_or(0.0)
}

/// Fallibly calculates the Hurwitz-Kronecker class number $H(D) = \sum_{f^2 \mid D} h_w(D / f^2)$.
///
/// # Errors
///
/// Returns [`NumberTheoryError::DiscriminantMagnitudeExceedsCap`] when $|D| >$ [`MAX_DISCRIMINANT_MAGNITUDE`].
#[verified_engine::verified]
pub fn checked_hurwitz_class_number(d: i64) -> Result<f64, NumberTheoryError> {
    if d > 0 {
        return Ok(0.0);
    }
    if d == 0 {
        return Ok(-1.0 / 12.0);
    }
    let d_i128 = i128::from(d);
    let abs_d = (-d_i128) as u128;
    if abs_d > MAX_DISCRIMINANT_MAGNITUDE {
        return Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap);
    }

    let mut sum = 0.0;
    let limit = abs_d.isqrt() as i128;
    for f in 1..=limit {
        let f_sq = f * f;
        if d_i128 % f_sq == 0 {
            sum += checked_weighted_class_number((d_i128 / f_sq) as i64)?;
        }
    }
    Ok(sum)
}

/// Calculates the Hurwitz-Kronecker class number $H(D)$ (`0.0` when $D > 0$ or $|D|$ exceeds cap).
#[must_use]
#[verified_engine::verified]
pub fn hurwitz_class_number(d: i64) -> f64 {
    checked_hurwitz_class_number(d).unwrap_or(0.0)
}

/// Fallibly verifies the Hurwitz-Kronecker summation formula $\sum_{t^2 < p} H(t^2 - p) = (p - 2) / 3$.
///
/// # Errors
///
/// Returns [`NumberTheoryError::DiscriminantMagnitudeExceedsCap`] when $p >$ [`MAX_HURWITZ_SUM_PRIME`].
#[verified_engine::verified]
pub fn checked_verify_summation_formula(p: u64) -> Result<bool, NumberTheoryError> {
    if p < 2 {
        return Ok(false);
    }
    if p > MAX_HURWITZ_SUM_PRIME {
        return Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap);
    }
    let p_i128 = i128::from(p);
    let limit = (u128::from(p) - 1).isqrt() as i128;
    let mut sum = 0.0;

    for t in -limit..=limit {
        sum += checked_hurwitz_class_number((t * t - p_i128) as i64)?;
    }

    let expected = (p_i128 - 2) as f64 / 3.0;
    Ok((sum - expected).abs() < math_commons::registry::TOLERANCE_STANDARD)
}

/// Verifies the summation formula $\sum_{t^2 < p} H(t^2 - p) = (p - 2) / 3$ (`false` when $p < 2$ or above cap).
#[must_use]
#[verified_engine::verified]
pub fn verify_summation_formula(p: u64) -> bool {
    checked_verify_summation_formula(p).unwrap_or(false)
}
