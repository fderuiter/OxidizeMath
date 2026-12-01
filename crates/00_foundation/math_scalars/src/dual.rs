// [cite:math_scalars]
//! Forward-mode dual number $a + b\varepsilon$ ($\varepsilon^2 = 0$) for exact automatic differentiation.

use crate::traits::{Field, RefOps, Ring};
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Forward-mode dual number $a + b\varepsilon$ satisfying $\varepsilon^2 = 0$.
///
/// Evaluating any generic [`crate::ComplexField`] expression at `Dual::variable(x)` propagates
/// both the primal value $f(x)$ in `re` and the exact first derivative $f'(x)$ in `eps`
/// with zero truncation error and zero heap allocations.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dual<T = f64> {
    /// Primal value $f(x)$.
    pub re: T,
    /// Infinitesimal tangent / directional derivative $f'(x)$.
    pub eps: T,
}

// SAFETY: `Dual<T>` is `#[repr(C)]` containing solely two `T` fields (`re`, `eps`) with zero
// padding between or after identical `T` fields; when `T: Zeroable`, all-zero bytes are valid.
unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Dual<T> {}

// SAFETY: `Dual<T>` is `#[repr(C)]` with two contiguous `T` fields and zero uninitialized
// padding whenever `T: Pod`, and satisfies `Copy + 'static`.
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Dual<T> {}

impl<T> Dual<T> {
    /// Constructs a dual number `re + eps * ε`.
    #[inline]
    pub const fn new(re: T, eps: T) -> Self {
        Self { re, eps }
    }
}

impl<T: Ring> Dual<T> {
    /// Embeds a constant scalar `re + 0 * ε` with zero derivative.
    #[inline]
    pub fn constant(re: T) -> Self {
        Self { re, eps: T::zero() }
    }

    /// Seeds an active differentiation variable `re + 1 * ε`.
    #[inline]
    pub fn variable(re: T) -> Self {
        Self { re, eps: T::one() }
    }
}

impl<T: fmt::Display> fmt::Display for Dual<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} + {}ε", self.re, self.eps)
    }
}

impl<T: Ring> Add for Dual<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.eps + rhs.eps)
    }
}

impl<T: Ring> Add<&Dual<T>> for &Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn add(self, rhs: &Dual<T>) -> Dual<T> {
        Dual::new(self.re.ref_add(&rhs.re), self.eps.ref_add(&rhs.eps))
    }
}

impl<T: Ring> Add<&Dual<T>> for Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn add(self, rhs: &Dual<T>) -> Dual<T> {
        Dual::new(self.re.ref_add(&rhs.re), self.eps.ref_add(&rhs.eps))
    }
}

impl<T: Ring> Add<Dual<T>> for &Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn add(self, rhs: Dual<T>) -> Dual<T> {
        Dual::new(self.re.ref_add(&rhs.re), self.eps.ref_add(&rhs.eps))
    }
}

impl<T: Ring> Sub for Dual<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.eps - rhs.eps)
    }
}

impl<T: Ring> Sub<&Dual<T>> for &Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn sub(self, rhs: &Dual<T>) -> Dual<T> {
        Dual::new(self.re.ref_sub(&rhs.re), self.eps.ref_sub(&rhs.eps))
    }
}

impl<T: Ring> Sub<&Dual<T>> for Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn sub(self, rhs: &Dual<T>) -> Dual<T> {
        Dual::new(self.re.ref_sub(&rhs.re), self.eps.ref_sub(&rhs.eps))
    }
}

impl<T: Ring> Sub<Dual<T>> for &Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn sub(self, rhs: Dual<T>) -> Dual<T> {
        Dual::new(self.re.ref_sub(&rhs.re), self.eps.ref_sub(&rhs.eps))
    }
}

impl<T: Ring> Mul for Dual<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.ref_mul(&rhs)
    }
}

impl<T: Ring> Mul<&Dual<T>> for &Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn mul(self, rhs: &Dual<T>) -> Dual<T> {
        self.ref_mul(rhs)
    }
}

impl<T: Ring> Mul<&Dual<T>> for Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn mul(self, rhs: &Dual<T>) -> Dual<T> {
        self.ref_mul(rhs)
    }
}

impl<T: Ring> Mul<Dual<T>> for &Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn mul(self, rhs: Dual<T>) -> Dual<T> {
        self.ref_mul(&rhs)
    }
}

impl<T: Field> Div for Dual<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.ref_div(&rhs)
    }
}

impl<T: Field> Div<&Dual<T>> for &Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn div(self, rhs: &Dual<T>) -> Dual<T> {
        self.ref_div(rhs)
    }
}

impl<T: Ring> Neg for Dual<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.eps)
    }
}

impl<T: Ring> Neg for &Dual<T> {
    type Output = Dual<T>;
    #[inline]
    fn neg(self) -> Dual<T> {
        self.ref_neg()
    }
}

impl<T: Ring> AddAssign for Dual<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.ref_add(&rhs);
    }
}

impl<T: Ring> SubAssign for Dual<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.ref_sub(&rhs);
    }
}

impl<T: Ring> MulAssign for Dual<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.ref_mul(&rhs);
    }
}

impl<T: Field> DivAssign for Dual<T> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = self.ref_div(&rhs);
    }
}

impl<T: Ring> Ring for Dual<T> {
    #[inline]
    fn zero() -> Self {
        Self::new(T::zero(), T::zero())
    }
    #[inline]
    fn one() -> Self {
        Self::new(T::one(), T::zero())
    }
    #[inline]
    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.eps.is_zero()
    }
    #[inline]
    fn ring_ref_add(&self, rhs: &Self) -> Self {
        Self::new(self.re.ref_add(&rhs.re), self.eps.ref_add(&rhs.eps))
    }
    #[inline]
    fn ring_ref_sub(&self, rhs: &Self) -> Self {
        Self::new(self.re.ref_sub(&rhs.re), self.eps.ref_sub(&rhs.eps))
    }
    #[inline]
    fn ring_ref_mul(&self, rhs: &Self) -> Self {
        let p = self.re.ref_mul(&rhs.re);
        let d = self.re.ref_mul(&rhs.eps) + self.eps.ref_mul(&rhs.re);
        Self::new(p, d)
    }
    #[inline]
    fn ring_ref_neg(&self) -> Self {
        Self::new(self.re.ref_neg(), self.eps.ref_neg())
    }
}

impl<T: Field> Field for Dual<T> {
    #[inline]
    fn ref_div(&self, rhs: &Self) -> Self {
        let q = self.re.ref_div(&rhs.re);
        if rhs.eps.is_zero() {
            let d = if self.eps.is_zero() {
                T::zero()
            } else {
                self.eps.ref_div(&rhs.re)
            };
            return Self::new(q, d);
        }
        let q_rhs = q.ref_mul(&rhs.eps);
        let num = if self.eps.is_zero() {
            q_rhs.ref_neg()
        } else {
            self.eps.ref_sub(&q_rhs)
        };
        Self::new(q, num.ref_div(&rhs.re))
    }
    #[inline]
    fn try_inv(&self) -> Option<Self> {
        let inv_re = self.re.try_inv()?;
        if self.eps.is_zero() {
            return Some(Self::new(inv_re, T::zero()));
        }
        let scaled = self.eps.ref_mul(&inv_re);
        let d = inv_re.ref_neg().ref_mul(&scaled);
        Some(Self::new(inv_re, d))
    }
}

#[path = "dual_elementary.rs"]
mod dual_elementary;
