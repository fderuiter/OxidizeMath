// [cite:hurwitz_kronecker]
//! # Class Number
//!
//! This module provides functions for calculating the class number of imaginary quadratic orders.

use crate::error::NumberTheoryError;

/// Maximum negative discriminant magnitude `|D|` accepted by deterministic class-number enumeration.
pub const MAX_DISCRIMINANT_MAGNITUDE: u128 = 4_000_000;

/// Represents a binary quadratic form $ax^2 + bxy + cy^2$.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BQF {
    /// Value for `a` (a).
    pub a: i64,
    /// Value for `b` (b).
    pub b: i64,
    /// Value for `c` (c).
    pub c: i64,
}

impl BQF {
    /// Creates a new BQF.
    #[must_use]
    #[verified_engine::verified]
    pub fn new(a: i64, b: i64, c: i64) -> Self {
        Self { a, b, c }
    }

    /// Fallibly computes the exact discriminant $D = b^2 - 4ac$ in `i128`.
    ///
    /// # Errors
    ///
    /// Returns [`NumberTheoryError::ArithmeticOverflow`] when $b^2 - 4ac$ overflows `i128`.
    #[verified_engine::verified]
    pub fn checked_discriminant(&self) -> Result<i128, NumberTheoryError> {
        let b_sq = u128::from(self.b.unsigned_abs()).pow(2);
        if self.a == 0 || self.c == 0 {
            return Ok(b_sq as i128);
        }
        let ac_mag = u128::from(self.a.unsigned_abs()) * u128::from(self.c.unsigned_abs());
        let four_ac = ac_mag
            .checked_mul(4)
            .ok_or(NumberTheoryError::ArithmeticOverflow)?;

        if (self.a > 0) == (self.c > 0) {
            if b_sq >= four_ac {
                Ok((b_sq - four_ac) as i128)
            } else {
                let diff = four_ac - b_sq;
                if diff == (i128::MAX as u128) + 1 {
                    Ok(i128::MIN)
                } else {
                    i128::try_from(diff)
                        .map(|v| -v)
                        .map_err(|_| NumberTheoryError::ArithmeticOverflow)
                }
            }
        } else {
            let sum = b_sq
                .checked_add(four_ac)
                .ok_or(NumberTheoryError::ArithmeticOverflow)?;
            i128::try_from(sum).map_err(|_| NumberTheoryError::ArithmeticOverflow)
        }
    }

    /// Returns the discriminant $D = b^2 - 4ac$ widened to `i128` (saturating at `i128` bounds).
    #[must_use]
    #[verified_engine::verified]
    pub fn discriminant(&self) -> i128 {
        let fallback = if (self.a > 0) == (self.c > 0) {
            i128::MIN
        } else {
            i128::MAX
        };
        self.checked_discriminant().unwrap_or(fallback)
    }

    /// Checks whether the form is positive-definite ($a > 0$, $b^2 - 4ac < 0$) and Gauss-reduced
    /// ($|b| \le a \le c$, with $b \ge 0$ when $|b| = a$ or $a = c$).
    #[must_use]
    #[verified_engine::verified]
    pub fn is_reduced(&self) -> bool {
        if self.a <= 0 || self.c <= 0 {
            return false;
        }
        let Some(b_abs) = self.b.checked_abs() else {
            return false;
        };
        let b_sq = u128::from(b_abs as u64) * u128::from(b_abs as u64);
        let four_ac = 4_u128 * u128::from(self.a as u64) * u128::from(self.c as u64);
        if b_sq >= four_ac || b_abs > self.a || self.a > self.c {
            return false;
        }
        if (b_abs == self.a || self.a == self.c) && self.b < 0 {
            return false;
        }
        true
    }
}

/// Fallibly computes the class number $h(d)$ of primitive reduced positive-definite forms of discriminant $d < 0$.
///
/// # Errors
///
/// Returns [`NumberTheoryError::DiscriminantMagnitudeExceedsCap`] when $|d| >$ [`MAX_DISCRIMINANT_MAGNITUDE`].
#[verified_engine::verified]
pub fn checked_class_number(d: i64) -> Result<u64, NumberTheoryError> {
    if d >= 0 {
        return Ok(0);
    }
    let d_i128 = i128::from(d);
    let abs_d = (-d_i128) as u128;
    if abs_d > MAX_DISCRIMINANT_MAGNITUDE {
        return Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap);
    }
    let rem4 = d_i128.rem_euclid(4);
    if rem4 != 0 && rem4 != 1 {
        return Ok(0);
    }

    let mut count = 0_u64;
    let limit_a = (abs_d / 3).isqrt() as i64;
    for a in 1..=limit_a {
        let four_a = 4 * i128::from(a);
        for b in -a..=a {
            let num = i128::from(b) * i128::from(b) - d_i128;
            if num <= 0 || num % four_a != 0 {
                continue;
            }
            let Ok(c) = i64::try_from(num / four_a) else {
                continue;
            };
            if c >= a {
                let form = BQF::new(a, b, c);
                if form.discriminant() == d_i128
                    && form.is_reduced()
                    && gcd(a, gcd(b.abs(), c)) == 1
                {
                    count += 1;
                }
            }
        }
    }
    Ok(count)
}

/// Calculates the class number $h(d)$ for a negative discriminant $d$ (`0` when non-negative, non-discriminant, or above cap).
#[must_use]
#[verified_engine::verified]
pub fn class_number(d: i64) -> u64 {
    checked_class_number(d).unwrap_or(0)
}

/// Computes the greatest common divisor of two numbers.
#[verified_engine::verified]
fn gcd(a: i64, b: i64) -> i64 {
    let mut a = a;
    let mut b = b;
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}
