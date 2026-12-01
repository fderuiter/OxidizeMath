//! # Finite Fields
//!
//! Implementation of Finite Fields (Integers Modulo Prime P).

use crate::error::NumberTheoryError;
use crate::pure_math::algebra::traits::{Field, Ring};
use crate::pure_math::number_theory::primes::is_prime;
use std::fmt;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

// ============================================================================
// Finite Fields (Integers Modulo Prime P)
// ============================================================================

/// A generic prime finite field $\mathbb{F}_P$ with canonical residues in `0..P`.
///
/// The modulus `P` must be a prime integer greater than `1`. Use [`Fp::try_new`]
/// for fallible validation or [`Fp::new`] when `P` is a known compile-time prime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fp<const P: i64> {
    value: i64,
}

impl<const P: i64> Fp<P> {
    const IS_PRIME_MODULUS: bool = P > 1 && is_prime(P as u64);

    #[inline]
    #[verified_engine::verified]
    const fn reduce_i128(val: i128) -> i64 {
        assert!(
            Self::IS_PRIME_MODULUS,
            "Fp<P> modulus P must be a prime integer greater than 1"
        );
        val.rem_euclid(P as i128) as i64
    }

    /// Returns the canonical residue representative in `0..P`.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub const fn value(&self) -> i64 {
        self.value
    }

    /// Validates that `P > 1` is prime and reduces `value` into `0..P` via `i128` Euclidean remainder.
    ///
    /// # Errors
    ///
    /// Returns [`NumberTheoryError::InvalidPrimeModulus`] if `P <= 1` or `P` is composite.
    #[verified_engine::verified]
    pub fn try_new(value: i64) -> Result<Self, NumberTheoryError> {
        if !Self::IS_PRIME_MODULUS {
            return Err(NumberTheoryError::InvalidPrimeModulus { modulus: P });
        }
        Ok(Self {
            value: Self::reduce_i128(i128::from(value)),
        })
    }

    /// Reduces `value` into the canonical residue representative in `0..P` via Euclidean remainder.
    ///
    /// # Panics
    ///
    /// Panics if `P <= 1` or `P` is composite. Prefer [`Self::try_new`] for untrusted moduli.
    #[verified_engine::verified]
    pub fn new(value: i64) -> Self {
        Self::try_new(value).expect("Fp<P> modulus P must be a prime integer greater than 1")
    }

    /// Computes the multiplicative inverse of `self` modulo `P` without panicking.
    ///
    /// # Errors
    ///
    /// Returns [`NumberTheoryError::ZeroModulus`] if `P <= 0`,
    /// [`NumberTheoryError::InvalidPrimeModulus`] if `P <= 1` or `P` is composite,
    /// [`NumberTheoryError::DivisionByZeroFieldElement`] if `self` is zero, or
    /// [`NumberTheoryError::NoModularInverse`] if `gcd(self.value(), P) != 1`.
    #[verified_engine::verified]
    pub fn checked_inverse(&self) -> Result<Self, NumberTheoryError> {
        if P <= 0 {
            return Err(NumberTheoryError::ZeroModulus);
        }
        if !Self::IS_PRIME_MODULUS {
            return Err(NumberTheoryError::InvalidPrimeModulus { modulus: P });
        }
        if self.value == 0 {
            return Err(NumberTheoryError::DivisionByZeroFieldElement);
        }
        let (g, x, _) = extended_gcd(i128::from(self.value), i128::from(P));
        if g != 1 {
            return Err(NumberTheoryError::NoModularInverse);
        }
        Ok(Fp {
            value: Self::reduce_i128(x),
        })
    }
}

// Implement Operations
impl<const P: i64> Add for Fp<P> {
    type Output = Self;
    #[verified_engine::verified]
    fn add(self, other: Self) -> Self {
        Fp {
            value: Self::reduce_i128(i128::from(self.value) + i128::from(other.value)),
        }
    }
}

impl<const P: i64> AddAssign for Fp<P> {
    #[verified_engine::verified]
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl<const P: i64> Sub for Fp<P> {
    type Output = Self;
    #[verified_engine::verified]
    fn sub(self, other: Self) -> Self {
        Fp {
            value: Self::reduce_i128(i128::from(self.value) - i128::from(other.value)),
        }
    }
}

impl<const P: i64> SubAssign for Fp<P> {
    #[verified_engine::verified]
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

impl<const P: i64> Mul for Fp<P> {
    type Output = Self;
    #[verified_engine::verified]
    fn mul(self, other: Self) -> Self {
        Fp {
            value: Self::reduce_i128(i128::from(self.value) * i128::from(other.value)),
        }
    }
}

impl<const P: i64> MulAssign for Fp<P> {
    #[verified_engine::verified]
    fn mul_assign(&mut self, other: Self) {
        *self = *self * other;
    }
}

impl<const P: i64> Neg for Fp<P> {
    type Output = Self;
    #[verified_engine::verified]
    fn neg(self) -> Self {
        Fp {
            value: Self::reduce_i128(-i128::from(self.value)),
        }
    }
}

impl<const P: i64> Ring for Fp<P> {
    #[verified_engine::verified]
    fn zero() -> Self {
        Fp {
            value: Self::reduce_i128(0),
        }
    }

    #[verified_engine::verified]
    fn one() -> Self {
        Fp {
            value: Self::reduce_i128(1),
        }
    }

    #[inline]
    fn ring_ref_add(&self, rhs: &Self) -> Self {
        *self + *rhs
    }

    #[inline]
    fn ring_ref_sub(&self, rhs: &Self) -> Self {
        *self - *rhs
    }

    #[inline]
    fn ring_ref_mul(&self, rhs: &Self) -> Self {
        *self * *rhs
    }

    #[inline]
    fn ring_ref_neg(&self) -> Self {
        -*self
    }
}

impl<const P: i64> Fp<P> {
    /// Fallibly divides `self` by `other` in $\mathbb{F}_p$, returning an error when `other` is not invertible.
    #[verified_engine::verified]
    pub fn checked_div(self, other: Self) -> Result<Self, NumberTheoryError> {
        Ok(self * other.checked_inverse()?)
    }
}

impl<const P: i64> Div for Fp<P> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    #[verified_engine::verified]
    fn div(self, other: Self) -> Self {
        match self.checked_div(other) {
            Ok(q) => q,
            Err(NumberTheoryError::DivisionByZeroFieldElement) => {
                panic!("Division by zero in Fp")
            }
            Err(_) => panic!("Element has no inverse (P might not be prime)"),
        }
    }
}

impl<const P: i64> Field for Fp<P> {
    #[inline]
    fn ref_div(&self, rhs: &Self) -> Self {
        *self / *rhs
    }

    #[inline]
    fn try_inv(&self) -> Option<Self> {
        self.checked_inverse().ok()
    }

    #[verified_engine::verified]
    fn inv(&self) -> Self {
        match self.checked_inverse() {
            Ok(inv) => inv,
            Err(NumberTheoryError::DivisionByZeroFieldElement) => {
                panic!("Division by zero in Fp")
            }
            Err(_) => panic!("Element has no inverse (P might not be prime)"),
        }
    }
}

// Helper for Extended Euclidean Algorithm over i128
#[verified_engine::verified]
fn extended_gcd(a: i128, b: i128) -> (i128, i128, i128) {
    let mut s = 0_i128;
    let mut old_s = 1_i128;
    let mut t = 1_i128;
    let mut old_t = 0_i128;
    let mut r = b;
    let mut old_r = a;

    while r != 0 {
        let quotient = old_r / r;

        let temp_r = r;
        r = old_r - quotient * r;
        old_r = temp_r;

        let temp_s = s;
        s = old_s - quotient * s;
        old_s = temp_s;

        let temp_t = t;
        t = old_t - quotient * t;
        old_t = temp_t;
    }

    (old_r, old_s, old_t)
}

impl<const P: i64> fmt::Display for Fp<P> {
    #[verified_engine::verified]
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.value)
    }
}
