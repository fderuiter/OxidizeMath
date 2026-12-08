// [cite:math_scalars]
//! Arithmetic and indexing trait implementations for [`Vec2`], [`Vec3`], and [`Vec4`].

use crate::geometry::vec::{Vec2, Vec3, Vec4};
use crate::traits::{RealField, Ring};
use core::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
};

impl<T> Vec4<T> {
    /// Constructs a 4D vector from `(x, y, z, w)`.
    #[inline]
    #[must_use]
    pub const fn new(x: T, y: T, z: T, w: T) -> Self {
        Self { x, y, z, w }
    }

    /// Returns the number of components (`4`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        4
    }

    /// Returns `false` since a 4D vector always has 4 components.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Converts into `[x, y, z, w]`.
    #[inline]
    #[must_use]
    pub fn to_array(self) -> [T; 4] {
        [self.x, self.y, self.z, self.w]
    }
}

impl<T: Copy> Vec4<T> {
    /// Constructs a 4D vector with all entries equal to `val`.
    #[inline]
    #[must_use]
    pub const fn splat(val: T) -> Self {
        Self {
            x: val,
            y: val,
            z: val,
            w: val,
        }
    }

    /// Returns `[x, y, z, w]`.
    #[inline]
    #[must_use]
    pub const fn as_array(&self) -> [T; 4] {
        [self.x, self.y, self.z, self.w]
    }
}

impl<T: Ring + Copy> Vec4<T> {
    /// Returns the zero vector $(0, 0, 0, 0)$.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self::new(T::zero(), T::zero(), T::zero(), T::zero())
    }

    /// Euclidean dot product $u \cdot v$.
    #[inline]
    #[must_use]
    pub fn dot(&self, rhs: &Self) -> T {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    /// Squared Euclidean norm $\|v\|_2^2$.
    #[inline]
    #[must_use]
    pub fn norm_squared(&self) -> T {
        self.dot(self)
    }

    /// Scales each component by `s`.
    #[inline]
    #[must_use]
    pub fn scale(&self, s: T) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s, self.w * s)
    }

    /// Component-wise (Hadamard) product.
    #[inline]
    #[must_use]
    pub fn component_mul(&self, rhs: &Self) -> Self {
        Self::new(
            self.x * rhs.x,
            self.y * rhs.y,
            self.z * rhs.z,
            self.w * rhs.w,
        )
    }
}

impl<T: RealField + Copy> Vec4<T> {
    /// Euclidean norm $\|v\|_2$.
    #[inline]
    #[must_use]
    pub fn norm(&self) -> T {
        self.norm_squared().sqrt()
    }

    /// Returns a unit vector in the same direction, or `None` if `norm <= eps`.
    #[inline]
    #[must_use]
    pub fn try_normalize(&self, eps: T) -> Option<Self> {
        let n = self.norm();
        if n > eps {
            Some(Self::new(self.x / n, self.y / n, self.z / n, self.w / n))
        } else {
            None
        }
    }

    /// Returns a unit vector in the same direction, or the zero vector if norm is zero.
    #[inline]
    #[must_use]
    pub fn normalize(&self) -> Self {
        self.try_normalize(T::zero()).unwrap_or_else(Self::zeros)
    }
}

macro_rules! impl_vec_ops {
    ($name:ident, [$($field:ident),+], $n:literal) => {
        impl<T> From<[T; $n]> for $name<T> {
            #[inline]
            fn from([$($field),+]: [T; $n]) -> Self {
                Self { $($field),+ }
            }
        }
        impl<T> From<$name<T>> for [T; $n] {
            #[inline]
            fn from(v: $name<T>) -> Self {
                [$(v.$field),+]
            }
        }
        impl<T: Add<Output = T>> Add for $name<T> {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self {
                Self { $($field: self.$field + rhs.$field),+ }
            }
        }
        impl<T: AddAssign> AddAssign for $name<T> {
            #[inline]
            fn add_assign(&mut self, rhs: Self) {
                $(self.$field += rhs.$field;)+
            }
        }
        impl<T: Sub<Output = T>> Sub for $name<T> {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self { $($field: self.$field - rhs.$field),+ }
            }
        }
        impl<T: SubAssign> SubAssign for $name<T> {
            #[inline]
            fn sub_assign(&mut self, rhs: Self) {
                $(self.$field -= rhs.$field;)+
            }
        }
        impl<T: Neg<Output = T>> Neg for $name<T> {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                Self { $($field: -self.$field),+ }
            }
        }
        impl<T: Mul<Output = T> + Copy> Mul<T> for $name<T> {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: T) -> Self {
                Self { $($field: self.$field * rhs),+ }
            }
        }
        impl<T: MulAssign + Copy> MulAssign<T> for $name<T> {
            #[inline]
            fn mul_assign(&mut self, rhs: T) {
                $(self.$field *= rhs;)+
            }
        }
        impl<T: Div<Output = T> + Copy> Div<T> for $name<T> {
            type Output = Self;
            #[inline]
            fn div(self, rhs: T) -> Self {
                Self { $($field: self.$field / rhs),+ }
            }
        }
        impl<T: DivAssign + Copy> DivAssign<T> for $name<T> {
            #[inline]
            fn div_assign(&mut self, rhs: T) {
                $(self.$field /= rhs;)+
            }
        }
        impl<T> $name<T> {
            /// Returns an iterator over component references.
            #[inline]
            pub fn iter(&self) -> core::array::IntoIter<&T, $n> {
                [$(&self.$field),+].into_iter()
            }
        }
        impl<T: Add<Output = T> + Copy> Add<&$name<T>> for &$name<T> {
            type Output = $name<T>;
            #[inline]
            fn add(self, rhs: &$name<T>) -> $name<T> {
                *self + *rhs
            }
        }
        impl<T: Add<Output = T> + Copy> Add<$name<T>> for &$name<T> {
            type Output = $name<T>;
            #[inline]
            fn add(self, rhs: $name<T>) -> $name<T> {
                *self + rhs
            }
        }
        impl<T: Add<Output = T> + Copy> Add<&$name<T>> for $name<T> {
            type Output = $name<T>;
            #[inline]
            fn add(self, rhs: &$name<T>) -> $name<T> {
                self + *rhs
            }
        }
        impl<T: Sub<Output = T> + Copy> Sub<&$name<T>> for &$name<T> {
            type Output = $name<T>;
            #[inline]
            fn sub(self, rhs: &$name<T>) -> $name<T> {
                *self - *rhs
            }
        }
        impl<T: Sub<Output = T> + Copy> Sub<$name<T>> for &$name<T> {
            type Output = $name<T>;
            #[inline]
            fn sub(self, rhs: $name<T>) -> $name<T> {
                *self - rhs
            }
        }
        impl<T: Sub<Output = T> + Copy> Sub<&$name<T>> for $name<T> {
            type Output = $name<T>;
            #[inline]
            fn sub(self, rhs: &$name<T>) -> $name<T> {
                self - *rhs
            }
        }
        impl<T: Mul<Output = T> + Copy> Mul<T> for &$name<T> {
            type Output = $name<T>;
            #[inline]
            fn mul(self, rhs: T) -> $name<T> {
                *self * rhs
            }
        }
        impl<T: Div<Output = T> + Copy> Div<T> for &$name<T> {
            type Output = $name<T>;
            #[inline]
            fn div(self, rhs: T) -> $name<T> {
                *self / rhs
            }
        }
        impl Mul<$name<f64>> for f64 {
            type Output = $name<f64>;
            #[inline]
            fn mul(self, rhs: $name<f64>) -> $name<f64> {
                rhs * self
            }
        }
        impl Mul<&$name<f64>> for f64 {
            type Output = $name<f64>;
            #[inline]
            fn mul(self, rhs: &$name<f64>) -> $name<f64> {
                *rhs * self
            }
        }
        impl Mul<$name<f32>> for f32 {
            type Output = $name<f32>;
            #[inline]
            fn mul(self, rhs: $name<f32>) -> $name<f32> {
                rhs * self
            }
        }
        impl Mul<&$name<f32>> for f32 {
            type Output = $name<f32>;
            #[inline]
            fn mul(self, rhs: &$name<f32>) -> $name<f32> {
                *rhs * self
            }
        }
    };
}

impl_vec_ops!(Vec2, [x, y], 2);
impl_vec_ops!(Vec3, [x, y, z], 3);
impl_vec_ops!(Vec4, [x, y, z, w], 4);

impl<T> Index<usize> for Vec2<T> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        match idx {
            0 => &self.x,
            1 => &self.y,
            _ => panic!("Vec2 index out of bounds"),
        }
    }
}

impl<T> IndexMut<usize> for Vec2<T> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        match idx {
            0 => &mut self.x,
            1 => &mut self.y,
            _ => panic!("Vec2 index out of bounds"),
        }
    }
}

impl<T> Index<usize> for Vec3<T> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        match idx {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => panic!("Vec3 index out of bounds"),
        }
    }
}

impl<T> IndexMut<usize> for Vec3<T> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        match idx {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => panic!("Vec3 index out of bounds"),
        }
    }
}

impl<T> Index<usize> for Vec4<T> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        match idx {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            3 => &self.w,
            _ => panic!("Vec4 index out of bounds"),
        }
    }
}

impl<T> IndexMut<usize> for Vec4<T> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        match idx {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            3 => &mut self.w,
            _ => panic!("Vec4 index out of bounds"),
        }
    }
}
