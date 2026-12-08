// [cite:math_scalars]
//! `#![no_std]` 2D and 3D affine point primitives [`Point2`] and [`Point3`].

use crate::geometry::vec::{Vec2, Vec3};
use crate::traits::{RealField, Ring};
use core::ops::{Add, AddAssign, Deref, DerefMut, Index, IndexMut, Sub, SubAssign};

/// Stack-allocated 2D affine point $(x, y)$.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Point2<T> {
    /// Underlying coordinate vector.
    pub coords: Vec2<T>,
}

/// Stack-allocated 3D affine point $(x, y, z)$.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Point3<T> {
    /// Underlying coordinate vector.
    pub coords: Vec3<T>,
}

unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Point2<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Point2<T> {}
unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Point3<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Point3<T> {}

impl<T> Point2<T> {
    /// Constructs a 2D point from `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn new(x: T, y: T) -> Self {
        Self {
            coords: Vec2::new(x, y),
        }
    }

    /// Constructs a 2D point from its coordinate vector.
    #[inline]
    #[must_use]
    pub const fn from_coords(coords: Vec2<T>) -> Self {
        Self { coords }
    }
}

impl<T: Ring + Copy> Point2<T> {
    /// Returns the origin $(0, 0)$.
    #[inline]
    #[must_use]
    pub fn origin() -> Self {
        Self {
            coords: Vec2::zeros(),
        }
    }

    /// Squared Euclidean distance $\|p - q\|_2^2$.
    #[inline]
    #[must_use]
    pub fn distance_squared(&self, other: &Self) -> T {
        (*self - *other).norm_squared()
    }
}

impl<T: RealField + Copy> Point2<T> {
    /// Euclidean distance $\|p - q\|_2$.
    #[inline]
    #[must_use]
    pub fn distance(&self, other: &Self) -> T {
        self.distance_squared(other).sqrt()
    }
}

impl<T> Point3<T> {
    /// Constructs a 3D point from `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self {
            coords: Vec3::new(x, y, z),
        }
    }

    /// Constructs a 3D point from its coordinate vector.
    #[inline]
    #[must_use]
    pub const fn from_coords(coords: Vec3<T>) -> Self {
        Self { coords }
    }
}

impl<T: Ring + Copy> Point3<T> {
    /// Returns the origin $(0, 0, 0)$.
    #[inline]
    #[must_use]
    pub fn origin() -> Self {
        Self {
            coords: Vec3::zeros(),
        }
    }

    /// Squared Euclidean distance $\|p - q\|_2^2$.
    #[inline]
    #[must_use]
    pub fn distance_squared(&self, other: &Self) -> T {
        (*self - *other).norm_squared()
    }
}

impl<T: RealField + Copy> Point3<T> {
    /// Euclidean distance $\|p - q\|_2$.
    #[inline]
    #[must_use]
    pub fn distance(&self, other: &Self) -> T {
        self.distance_squared(other).sqrt()
    }
}

macro_rules! impl_point_ops {
    ($pt:ident, $vec:ident, $n:literal) => {
        impl<T> Deref for $pt<T> {
            type Target = $vec<T>;
            #[inline]
            fn deref(&self) -> &Self::Target {
                &self.coords
            }
        }
        impl<T> DerefMut for $pt<T> {
            #[inline]
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.coords
            }
        }
        impl<T> From<$vec<T>> for $pt<T> {
            #[inline]
            fn from(coords: $vec<T>) -> Self {
                Self { coords }
            }
        }
        impl<T> From<[T; $n]> for $pt<T> {
            #[inline]
            fn from(arr: [T; $n]) -> Self {
                Self {
                    coords: $vec::from(arr),
                }
            }
        }
        impl<T: Sub<Output = T>> Sub for $pt<T> {
            type Output = $vec<T>;
            #[inline]
            fn sub(self, rhs: Self) -> $vec<T> {
                self.coords - rhs.coords
            }
        }
        impl<T: Sub<Output = T> + Copy> Sub<&$pt<T>> for &$pt<T> {
            type Output = $vec<T>;
            #[inline]
            fn sub(self, rhs: &$pt<T>) -> $vec<T> {
                self.coords - rhs.coords
            }
        }
        impl<T: Sub<Output = T> + Copy> Sub<$pt<T>> for &$pt<T> {
            type Output = $vec<T>;
            #[inline]
            fn sub(self, rhs: $pt<T>) -> $vec<T> {
                self.coords - rhs.coords
            }
        }
        impl<T: Sub<Output = T> + Copy> Sub<&$pt<T>> for $pt<T> {
            type Output = $vec<T>;
            #[inline]
            fn sub(self, rhs: &$pt<T>) -> $vec<T> {
                self.coords - rhs.coords
            }
        }
        impl<T: Add<Output = T>> Add<$vec<T>> for $pt<T> {
            type Output = Self;
            #[inline]
            fn add(self, rhs: $vec<T>) -> Self {
                Self {
                    coords: self.coords + rhs,
                }
            }
        }
        impl<T: Add<Output = T> + Copy> Add<$vec<T>> for &$pt<T> {
            type Output = $pt<T>;
            #[inline]
            fn add(self, rhs: $vec<T>) -> $pt<T> {
                $pt {
                    coords: self.coords + rhs,
                }
            }
        }
        impl<T: Add<Output = T> + Copy> Add<&$vec<T>> for &$pt<T> {
            type Output = $pt<T>;
            #[inline]
            fn add(self, rhs: &$vec<T>) -> $pt<T> {
                $pt {
                    coords: self.coords + *rhs,
                }
            }
        }
        impl<T: AddAssign> AddAssign<$vec<T>> for $pt<T> {
            #[inline]
            fn add_assign(&mut self, rhs: $vec<T>) {
                self.coords += rhs;
            }
        }
        impl<T: Sub<Output = T>> Sub<$vec<T>> for $pt<T> {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: $vec<T>) -> Self {
                Self {
                    coords: self.coords - rhs,
                }
            }
        }
        impl<T: SubAssign> SubAssign<$vec<T>> for $pt<T> {
            #[inline]
            fn sub_assign(&mut self, rhs: $vec<T>) {
                self.coords -= rhs;
            }
        }
        impl<T> Index<usize> for $pt<T> {
            type Output = T;
            #[inline]
            fn index(&self, idx: usize) -> &Self::Output {
                &self.coords[idx]
            }
        }
        impl<T> IndexMut<usize> for $pt<T> {
            #[inline]
            fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
                &mut self.coords[idx]
            }
        }
    };
}

impl_point_ops!(Point2, Vec2, 2);
impl_point_ops!(Point3, Vec3, 3);
