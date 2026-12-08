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

/// A Ring that supports Euclidean division (division with remainder).
pub trait EuclideanDomain: Ring + Div<Output = Self> + Rem<Output = Self> {
    /// Optionally lifts this Euclidean domain element into arbitrary-precision [`dashu::integer::IBig`].
    #[verified_engine::verified]
    fn to_ibig(&self) -> Option<dashu::integer::IBig> {
        None
    }

    /// Optionally narrows an arbitrary-precision [`dashu::integer::IBig`] back into `Self`.
    #[verified_engine::verified]
    fn from_ibig(_value: &dashu::integer::IBig) -> Option<Self> {
        None
    }

    /// Returns a canonical non-negative associate of `self` when the domain is ordered.
    #[verified_engine::verified]
    fn abs_canonical(&self) -> Self {
        self.clone()
    }
}

impl EuclideanDomain for i32 {
    #[verified_engine::verified]
    fn to_ibig(&self) -> Option<dashu::integer::IBig> {
        Some(dashu::integer::IBig::from(*self))
    }

    #[verified_engine::verified]
    fn from_ibig(value: &dashu::integer::IBig) -> Option<Self> {
        Self::try_from(value).ok()
    }

    #[verified_engine::verified]
    fn abs_canonical(&self) -> Self {
        self.wrapping_abs()
    }
}

impl EuclideanDomain for i64 {
    #[verified_engine::verified]
    fn to_ibig(&self) -> Option<dashu::integer::IBig> {
        Some(dashu::integer::IBig::from(*self))
    }

    #[verified_engine::verified]
    fn from_ibig(value: &dashu::integer::IBig) -> Option<Self> {
        Self::try_from(value).ok()
    }

    #[verified_engine::verified]
    fn abs_canonical(&self) -> Self {
        self.wrapping_abs()
    }
}

impl EuclideanDomain for i128 {
    #[verified_engine::verified]
    fn to_ibig(&self) -> Option<dashu::integer::IBig> {
        Some(dashu::integer::IBig::from(*self))
    }

    #[verified_engine::verified]
    fn from_ibig(value: &dashu::integer::IBig) -> Option<Self> {
        Self::try_from(value).ok()
    }

    #[verified_engine::verified]
    fn abs_canonical(&self) -> Self {
        self.wrapping_abs()
    }
}

impl EuclideanDomain for isize {
    #[verified_engine::verified]
    fn to_ibig(&self) -> Option<dashu::integer::IBig> {
        Some(dashu::integer::IBig::from(*self))
    }

    #[verified_engine::verified]
    fn from_ibig(value: &dashu::integer::IBig) -> Option<Self> {
        Self::try_from(value).ok()
    }

    #[verified_engine::verified]
    fn abs_canonical(&self) -> Self {
        self.wrapping_abs()
    }
}

impl EuclideanDomain for dashu::integer::IBig {
    #[verified_engine::verified]
    fn to_ibig(&self) -> Option<dashu::integer::IBig> {
        Some(self.clone())
    }

    #[verified_engine::verified]
    fn from_ibig(value: &dashu::integer::IBig) -> Option<Self> {
        Some(value.clone())
    }

    #[verified_engine::verified]
    fn abs_canonical(&self) -> Self {
        if *self < dashu::integer::IBig::ZERO {
            -self.clone()
        } else {
            self.clone()
        }
    }
}
