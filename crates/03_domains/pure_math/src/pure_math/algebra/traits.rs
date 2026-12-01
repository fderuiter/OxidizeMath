// [cite:advanced_linear_algebra]
use std::fmt::Debug;
use std::ops::{Div, Rem};

pub use math_scalars::{Field, RefOps, Ring, Scalar};

/// A set with an associative binary operation.
pub trait Semigroup: Clone + PartialEq + Debug {
    /// The binary operation (e.g., addition or multiplication).
    #[verified_engine::verified]
    fn operate(a: &Self, b: &Self) -> Self;
}

/// A Semigroup with an identity element.
pub trait Monoid: Semigroup {
    /// The identity element.
    #[verified_engine::verified]
    fn identity() -> Self;
}

/// A Monoid where every element has an inverse.
pub trait Group: Monoid {
    /// The inverse of the element.
    #[verified_engine::verified]
    fn inverse(&self) -> Self;
}

/// A Group where the operation is commutative.
pub trait AbelianGroup: Group {}

/// A Ring that supports Euclidean division (division with remainder) and checked scalar operations.
pub trait EuclideanDomain: Ring + Div<Output = Self> + Rem<Output = Self> {
    /// Checked addition returning `None` on scalar overflow.
    #[inline]
    fn checked_add(&self, rhs: &Self) -> Option<Self> {
        Some(self.ring_ref_add(rhs))
    }
    /// Checked subtraction returning `None` on scalar overflow.
    #[inline]
    fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        Some(self.ring_ref_sub(rhs))
    }
    /// Checked multiplication returning `None` on scalar overflow.
    #[inline]
    fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        Some(self.ring_ref_mul(rhs))
    }
    /// Checked Euclidean quotient returning `None` on zero divisor or scalar overflow.
    #[inline]
    fn checked_div(&self, rhs: &Self) -> Option<Self> {
        (*rhs != Self::zero()).then(|| self.clone() / rhs.clone())
    }
    /// Checked Euclidean remainder returning `None` on zero divisor or scalar overflow.
    #[inline]
    fn checked_rem(&self, rhs: &Self) -> Option<Self> {
        (*rhs != Self::zero()).then(|| self.clone() % rhs.clone())
    }
}

macro_rules! impl_checked_euclidean_int {
    ($($ty:ty),* $(,)?) => {
        $(
            impl EuclideanDomain for $ty {
                #[inline]
                fn checked_add(&self, rhs: &Self) -> Option<Self> {
                    (*self).checked_add(*rhs)
                }

                #[inline]
                fn checked_sub(&self, rhs: &Self) -> Option<Self> {
                    (*self).checked_sub(*rhs)
                }

                #[inline]
                fn checked_mul(&self, rhs: &Self) -> Option<Self> {
                    (*self).checked_mul(*rhs)
                }

                #[inline]
                fn checked_div(&self, rhs: &Self) -> Option<Self> {
                    (*self).checked_div(*rhs)
                }

                #[inline]
                fn checked_rem(&self, rhs: &Self) -> Option<Self> {
                    (*self).checked_rem(*rhs)
                }
            }
        )*
    };
}

impl_checked_euclidean_int!(i32, i64, i128, isize);

impl EuclideanDomain for dashu::integer::IBig {
    #[inline]
    fn checked_add(&self, rhs: &Self) -> Option<Self> {
        Some(self + rhs)
    }

    #[inline]
    fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        Some(self - rhs)
    }

    #[inline]
    fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        Some(self * rhs)
    }

    #[inline]
    fn checked_div(&self, rhs: &Self) -> Option<Self> {
        (!rhs.is_zero()).then(|| self / rhs)
    }

    #[inline]
    fn checked_rem(&self, rhs: &Self) -> Option<Self> {
        (!rhs.is_zero()).then(|| self % rhs)
    }
}
