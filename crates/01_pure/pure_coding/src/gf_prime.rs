// [cite:pure_coding]
//! Finite field trait [`FiniteField`] and prime field $\mathbb{F}_p$ (`GfPrime<P>`) arithmetic.

use crate::error::{CodingError, CodingResult};
use core::fmt;
use core::ops::{Add, Mul, Neg, Sub};

/// Copyable scalar element of a finite field $\mathbb{F}_q$.
pub trait FiniteField: Copy + Clone + Eq + PartialEq + fmt::Debug {
    /// Additive identity $0 \in \mathbb{F}_q$.
    const ZERO: Self;
    /// Multiplicative identity $1 \in \mathbb{F}_q$.
    const ONE: Self;
    /// Prime characteristic $p$ of $\mathbb{F}_q$ ($q = p^m$).
    const CHARACTERISTIC: usize;

    /// Field addition $a + b$.
    #[must_use]
    fn gf_add(self, rhs: Self) -> Self;

    /// Field subtraction $a - b$.
    #[must_use]
    fn gf_sub(self, rhs: Self) -> Self;

    /// Additive inverse $-a$.
    #[must_use]
    fn gf_neg(self) -> Self;

    /// Field multiplication $a \cdot b$.
    #[must_use]
    fn gf_mul(self, rhs: Self) -> Self;

    /// Multiplicative inverse $a^{-1}$ for $a \ne 0$.
    fn gf_inv(self) -> CodingResult<Self>;

    /// Checked field division $a \cdot b^{-1}$.
    fn gf_div(self, rhs: Self) -> CodingResult<Self> {
        Ok(self.gf_mul(rhs.gf_inv()?))
    }

    /// Binary exponentiation $a^e$ in $\mathbb{F}_q$ ($0^0 = 1$).
    #[must_use]
    fn gf_pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = acc.gf_mul(base);
            }
            base = base.gf_mul(base);
            exp >>= 1;
        }
        acc
    }

    /// Returns `true` iff `self == Self::ZERO`.
    #[must_use]
    fn is_zero(self) -> bool {
        self == Self::ZERO
    }
}

/// Prime finite field element in $\mathbb{F}_p = \mathbb{Z}/p\mathbb{Z}$ for prime $P \ge 2$.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GfPrime<const P: u32>(u32);

/// Binary prime field $\mathbb{F}_2$.
pub type F2 = GfPrime<2>;
/// Ternary prime field $\mathbb{F}_3$.
pub type F3 = GfPrime<3>;
/// Prime field $\mathbb{F}_5$.
pub type F5 = GfPrime<5>;
/// Prime field $\mathbb{F}_7$.
pub type F7 = GfPrime<7>;

impl<const P: u32> fmt::Debug for GfPrime<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} mod {}", self.0, P)
    }
}

impl<const P: u32> GfPrime<P> {
    /// Reduces `val` modulo `P` (returns `0` if `P == 0`).
    #[must_use]
    pub const fn new(val: u32) -> Self {
        if P == 0 { Self(0) } else { Self(val % P) }
    }

    /// Validates `val < P` without silent modular wraparound.
    pub const fn try_new(val: u32) -> CodingResult<Self> {
        if P < 2 || val >= P {
            Err(CodingError::InvalidFieldElement {
                value: val,
                modulus: P,
            })
        } else {
            Ok(Self(val))
        }
    }

    /// Canonical representative in `0..P`.
    #[must_use]
    pub const fn value(self) -> u32 {
        self.0
    }
}

impl<const P: u32> FiniteField for GfPrime<P> {
    const ZERO: Self = Self(0);
    const ONE: Self = Self(if P > 1 { 1 } else { 0 });
    const CHARACTERISTIC: usize = P as usize;

    #[inline]
    fn gf_add(self, rhs: Self) -> Self {
        if P == 0 {
            return Self(0);
        }
        Self(((u64::from(self.0) + u64::from(rhs.0)) % u64::from(P)) as u32)
    }

    #[inline]
    fn gf_sub(self, rhs: Self) -> Self {
        if P == 0 {
            return Self(0);
        }
        Self(((u64::from(self.0) + u64::from(P) - u64::from(rhs.0)) % u64::from(P)) as u32)
    }

    #[inline]
    fn gf_neg(self) -> Self {
        if self.0 == 0 || P == 0 {
            Self(0)
        } else {
            Self(P - self.0)
        }
    }

    #[inline]
    fn gf_mul(self, rhs: Self) -> Self {
        if P == 0 {
            return Self(0);
        }
        Self(((u64::from(self.0) * u64::from(rhs.0)) % u64::from(P)) as u32)
    }

    fn gf_inv(self) -> CodingResult<Self> {
        if self.0 == 0 || P < 2 {
            return Err(CodingError::DivisionByZero);
        }
        let m = i64::from(P);
        let (mut old_r, mut r) = (i64::from(self.0), m);
        let (mut old_s, mut s) = (1i64, 0i64);
        while r != 0 {
            let q = old_r / r;
            (old_r, r) = (r, old_r - q * r);
            (old_s, s) = (s, old_s - q * s);
        }
        if old_r != 1 {
            return Err(CodingError::DivisionByZero);
        }
        Ok(Self(old_s.rem_euclid(m) as u32))
    }
}

impl<const P: u32> Add for GfPrime<P> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.gf_add(rhs)
    }
}

impl<const P: u32> Sub for GfPrime<P> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.gf_sub(rhs)
    }
}

impl<const P: u32> Mul for GfPrime<P> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.gf_mul(rhs)
    }
}

impl<const P: u32> Neg for GfPrime<P> {
    type Output = Self;
    fn neg(self) -> Self {
        self.gf_neg()
    }
}
