// [cite:math_scalars]
//! Stack-allocated Neumaier [`CompensatedSum`] and exponent-rescaled Ogita-Rump-Oishi [`CompensatedDot`].

use crate::traits::RealField;
use core::iter::Sum;
use core::ops::AddAssign;

/// Stack-allocated Neumaier compensated running sum over [`RealField`] scalars.
///
/// Reference: Neumaier (1974), *Z. Angew. Math. Mech.* 54(1), 39–51, DOI: 10.1002/zamm.19740540106.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CompensatedSum<T> {
    sum: T,
    comp: T,
}

impl<T: RealField> CompensatedSum<T> {
    /// Creates an empty zero-initialized compensated accumulator.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: T::ZERO,
            comp: T::ZERO,
        }
    }

    /// Creates a compensated accumulator initialized with `initial`.
    #[inline(always)]
    #[must_use]
    pub const fn with_initial(initial: T) -> Self {
        Self {
            sum: initial,
            comp: T::ZERO,
        }
    }

    /// Resets both running sum and compensation term to `0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.sum = T::ZERO;
        self.comp = T::ZERO;
    }

    /// Accumulates `value` using Neumaier's magnitude-ordered error compensation.
    #[inline(always)]
    pub fn push(&mut self, value: T) {
        T::neumaier_push(&mut self.sum, &mut self.comp, value);
    }

    /// Merges another [`CompensatedSum`] into `self`.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.push(other.sum);
        self.push(other.comp);
    }

    /// Scales both running sum and compensation by `factor` (e.g. dyadic rescaling).
    #[inline]
    pub fn scale(&mut self, factor: T) {
        self.sum *= factor;
        self.comp *= factor;
    }

    /// Evaluates the compensated total `sum + comp`.
    #[inline(always)]
    #[must_use]
    pub fn total(&self) -> T {
        self.sum + self.comp
    }

    /// Returns the raw `(sum, comp)` pair.
    #[inline]
    #[must_use]
    pub const fn parts(&self) -> (T, T) {
        (self.sum, self.comp)
    }
}

impl<T: RealField> AddAssign<T> for CompensatedSum<T> {
    #[inline]
    fn add_assign(&mut self, rhs: T) {
        self.push(rhs);
    }
}

impl<T: RealField> Sum<T> for CompensatedSum<T> {
    #[inline]
    fn sum<I: Iterator<Item = T>>(iter: I) -> Self {
        let mut acc = Self::new();
        for val in iter {
            acc.push(val);
        }
        acc
    }
}

/// Stack-allocated exponent-rescaled Ogita-Rump-Oishi `Dot2` inner-product accumulator.
///
/// Reference: Ogita, Rump, & Oishi (2005), *SIAM J. Sci. Comput.* 26(6), 1955–1988,
/// DOI: 10.1137/030601818.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CompensatedDot<T> {
    sum: T,
    comp: T,
    scale_exp: i32,
}

impl<T: RealField> CompensatedDot<T> {
    /// Creates an empty zero-initialized compensated dot-product accumulator.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: T::ZERO,
            comp: T::ZERO,
            scale_exp: 0,
        }
    }

    /// Accumulates the inner product $\sum_i a_i b_i$ of two slices up to `min(a.len(), b.len())`.
    #[inline]
    #[must_use]
    pub fn from_slices(a: &[T], b: &[T]) -> Self {
        let mut acc = Self::new();
        for (&x, &y) in a.iter().zip(b.iter()) {
            acc.push(x, y);
        }
        acc
    }

    /// Resets the accumulator to zero.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.sum = T::ZERO;
        self.comp = T::ZERO;
        self.scale_exp = 0;
    }

    /// Accumulates one product pair `a * b` with `Dot2` error-free compensation and dyadic rescaling.
    #[inline(always)]
    pub fn push(&mut self, a: T, b: T) {
        if T::dot2_push_fast(&mut self.sum, &mut self.comp, self.scale_exp, a, b) {
            return;
        }
        self.push_slow(a, b);
    }

    #[cold]
    fn push_slow(&mut self, a: T, b: T) {
        if !a.is_finite() || !b.is_finite() || !self.sum.is_finite() {
            self.sum += a * b;
            self.comp = if self.sum.is_nan() { T::NAN } else { T::ZERO };
            self.scale_exp = 0;
            return;
        }
        if a == T::ZERO || b == T::ZERO {
            return;
        }
        let half_max = (T::MAX_VALUE.ilogb_exp() / 2) - 16;
        let ea = a.ilogb_exp();
        let eb = b.ilogb_exp();
        let e_ab = ea + eb;
        if self.scale_exp == 0
            && e_ab.abs() <= half_max
            && (self.sum == T::ZERO || self.sum.ilogb_exp() <= 2 * half_max - 16)
        {
            let (h, r) = a.two_prod(b);
            let (p, q) = self.sum.two_sum(h);
            self.comp += q + r;
            self.sum = p;
            return;
        }
        self.push_rescaled(a, b, ea, e_ab, half_max);
    }

    fn push_rescaled(&mut self, a: T, b: T, ea: i32, e_ab: i32, half_max: i32) {
        let target_exp = e_ab & !1;
        let ma = a.ldexp(-ea);
        let mb = b.ldexp(-(target_exp - ea));
        let (h_u, r_u) = ma.two_prod(mb);
        if self.sum == T::ZERO && self.comp == T::ZERO {
            self.sum = h_u;
            self.comp = r_u;
            self.scale_exp = target_exp;
            return;
        }
        let mut diff = target_exp - self.scale_exp;
        if diff > half_max {
            self.sum = self.sum.ldexp(-diff);
            self.comp = self.comp.ldexp(-diff);
            self.scale_exp = target_exp;
            diff = 0;
        } else if diff < -half_max {
            let (s_norm, c_norm) = self.sum.two_sum(self.comp);
            if s_norm == T::ZERO {
                self.sum = h_u;
                self.comp = r_u;
                self.scale_exp = target_exp;
                return;
            }
            let s_exp = s_norm.ilogb_exp();
            if s_exp < -32 {
                let lift = -(s_exp & !1);
                self.sum = s_norm.ldexp(lift);
                self.comp = c_norm.ldexp(lift);
                self.scale_exp -= lift;
                diff = target_exp - self.scale_exp;
            }
        }
        let (p, q) = self.sum.two_sum(h_u.ldexp(diff));
        self.comp += q + r_u.ldexp(diff);
        self.sum = p;
        if self.sum != T::ZERO {
            let sum_exp = self.sum.ilogb_exp();
            if sum_exp > half_max {
                let shift = sum_exp & !1;
                if shift > 0 {
                    self.sum = self.sum.ldexp(-shift);
                    self.comp = self.comp.ldexp(-shift);
                    self.scale_exp += shift;
                }
            }
        }
    }

    /// Returns `(mantissa, scale_exp)` such that the true value equals `mantissa * 2^scale_exp`.
    #[inline]
    #[must_use]
    pub fn scaled_parts(&self) -> (T, i32) {
        (self.sum + self.comp, self.scale_exp)
    }

    /// Evaluates the unscaled inner product in `T`.
    #[inline]
    #[must_use]
    pub fn total(&self) -> T {
        let (s, e) = self.scaled_parts();
        if e == 0 || s == T::ZERO || !s.is_finite() {
            s
        } else {
            s.ldexp(e)
        }
    }

    /// Returns `true` when the accumulated inner product is finite and strictly positive (`> 0`).
    #[inline]
    #[must_use]
    pub fn is_positive(&self) -> bool {
        let s = self.sum + self.comp;
        s.is_finite() && s > T::ZERO
    }

    /// Evaluates $\sqrt{\max(0, \text{dot})}$ without intermediate `T` overflow or underflow.
    #[inline]
    #[must_use]
    pub fn sqrt_nonneg(&self) -> T {
        let (s, e) = self.scaled_parts();
        if !s.is_finite() {
            return if s.is_nan() || s < T::ZERO {
                T::NAN
            } else {
                T::INFINITY
            };
        }
        if s <= T::ZERO {
            return T::ZERO;
        }
        let half_e = e.div_euclid(2);
        let rem = e.rem_euclid(2);
        let adj = if rem == 0 { s } else { s * T::TWO };
        adj.sqrt().ldexp(half_e)
    }

    /// Evaluates `numerator / denominator` across arbitrary rescaled exponents without overflow.
    #[inline]
    #[must_use]
    pub fn ratio(numerator: Self, denominator: Self) -> T {
        let (sn, en) = numerator.scaled_parts();
        let (sd, ed) = denominator.scaled_parts();
        if sd == T::ZERO || !sn.is_finite() || !sd.is_finite() {
            return sn / sd;
        }
        if sn == T::ZERO {
            return T::ZERO;
        }
        let rn = sn.ilogb_exp();
        let rd = sd.ilogb_exp();
        let q = sn.ldexp(-rn) / sd.ldexp(-rd);
        q.ldexp((rn + en) - (rd + ed))
    }
}
