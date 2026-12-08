// [cite:math_scalars]
//! `#![no_std]` fixed-size Euclidean vectors [`Vec2`], [`Vec3`], and [`Vec4`].

use crate::traits::{RealField, Ring};

/// Stack-allocated 2D Euclidean vector $(x, y)$.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vec2<T> {
    /// First coordinate $x$.
    pub x: T,
    /// Second coordinate $y$.
    pub y: T,
}

/// Stack-allocated 3D Euclidean vector $(x, y, z)$.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vec3<T> {
    /// First coordinate $x$.
    pub x: T,
    /// Second coordinate $y$.
    pub y: T,
    /// Third coordinate $z$.
    pub z: T,
}

/// Stack-allocated 4D Euclidean vector $(x, y, z, w)$.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vec4<T> {
    /// First coordinate $x$.
    pub x: T,
    /// Second coordinate $y$.
    pub y: T,
    /// Third coordinate $z$.
    pub z: T,
    /// Fourth coordinate $w$.
    pub w: T,
}

unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Vec2<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Vec2<T> {}
unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Vec3<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Vec3<T> {}
unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Vec4<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Vec4<T> {}

impl<T: bytemuck::Pod> Vec2<T> {
    /// Returns a contiguous slice `&[T]` of length 2.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        bytemuck::cast_slice(core::slice::from_ref(self))
    }

    /// Returns a contiguous mutable slice `&mut [T]` of length 2.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        bytemuck::cast_slice_mut(core::slice::from_mut(self))
    }
}

impl<T: bytemuck::Pod> Vec3<T> {
    /// Returns a contiguous slice `&[T]` of length 3.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        bytemuck::cast_slice(core::slice::from_ref(self))
    }

    /// Returns a contiguous mutable slice `&mut [T]` of length 3.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        bytemuck::cast_slice_mut(core::slice::from_mut(self))
    }
}

impl<T: bytemuck::Pod> Vec4<T> {
    /// Returns a contiguous slice `&[T]` of length 4.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        bytemuck::cast_slice(core::slice::from_ref(self))
    }

    /// Returns a contiguous mutable slice `&mut [T]` of length 4.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        bytemuck::cast_slice_mut(core::slice::from_mut(self))
    }
}

impl<T> Vec2<T> {
    /// Constructs a 2D vector from `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn new(x: T, y: T) -> Self {
        Self { x, y }
    }

    /// Returns the number of components (`2`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        2
    }

    /// Returns `false` since a 2D vector always has 2 components.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Converts into `[x, y]`.
    #[inline]
    #[must_use]
    pub fn to_array(self) -> [T; 2] {
        [self.x, self.y]
    }
}

impl<T: Copy> Vec2<T> {
    /// Constructs a 2D vector with both entries equal to `val`.
    #[inline]
    #[must_use]
    pub const fn splat(val: T) -> Self {
        Self { x: val, y: val }
    }

    /// Returns `[x, y]`.
    #[inline]
    #[must_use]
    pub const fn as_array(&self) -> [T; 2] {
        [self.x, self.y]
    }
}

impl<T: Ring + Copy> Vec2<T> {
    /// Returns the zero vector $(0, 0)$.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self::new(T::zero(), T::zero())
    }

    /// Returns the unit basis vector $(1, 0)$.
    #[inline]
    #[must_use]
    pub fn x() -> Self {
        Self::new(T::one(), T::zero())
    }

    /// Returns the unit basis vector $(0, 1)$.
    #[inline]
    #[must_use]
    pub fn y() -> Self {
        Self::new(T::zero(), T::one())
    }

    /// Euclidean dot product $u \cdot v = u_x v_x + u_y v_y$.
    #[inline]
    #[must_use]
    pub fn dot(&self, rhs: &Self) -> T {
        self.x * rhs.x + self.y * rhs.y
    }

    /// 2D perpendicular dot product $u_x v_y - u_y v_x$.
    #[inline]
    #[must_use]
    pub fn perp_dot(&self, rhs: &Self) -> T {
        self.x * rhs.y - self.y * rhs.x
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
        Self::new(self.x * s, self.y * s)
    }

    /// Component-wise (Hadamard) product.
    #[inline]
    #[must_use]
    pub fn component_mul(&self, rhs: &Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y)
    }
}

impl<T: RealField + Copy> Vec2<T> {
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
            Some(Self::new(self.x / n, self.y / n))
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

    /// Linearly interpolates between `self` and `other` by factor `t`.
    #[inline]
    #[must_use]
    pub fn lerp(&self, other: &Self, t: T) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
        )
    }
}

impl<T> Vec3<T> {
    /// Constructs a 3D vector from `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self { x, y, z }
    }

    /// Returns the number of components (`3`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        3
    }

    /// Returns `false` since a 3D vector always has 3 components.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Converts into `[x, y, z]`.
    #[inline]
    #[must_use]
    pub fn to_array(self) -> [T; 3] {
        [self.x, self.y, self.z]
    }
}

impl<T: Copy> Vec3<T> {
    /// Constructs a 3D vector with all entries equal to `val`.
    #[inline]
    #[must_use]
    pub const fn splat(val: T) -> Self {
        Self {
            x: val,
            y: val,
            z: val,
        }
    }

    /// Returns `[x, y, z]`.
    #[inline]
    #[must_use]
    pub const fn as_array(&self) -> [T; 3] {
        [self.x, self.y, self.z]
    }
}

impl<T: Ring + Copy> Vec3<T> {
    /// Returns the zero vector $(0, 0, 0)$.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self::new(T::zero(), T::zero(), T::zero())
    }

    /// Returns the unit basis vector $(1, 0, 0)$.
    #[inline]
    #[must_use]
    pub fn x() -> Self {
        Self::new(T::one(), T::zero(), T::zero())
    }

    /// Returns the unit basis vector $(0, 1, 0)$.
    #[inline]
    #[must_use]
    pub fn y() -> Self {
        Self::new(T::zero(), T::one(), T::zero())
    }

    /// Returns the unit basis vector $(0, 0, 1)$.
    #[inline]
    #[must_use]
    pub fn z() -> Self {
        Self::new(T::zero(), T::zero(), T::one())
    }

    /// Euclidean dot product $u \cdot v$.
    #[inline]
    #[must_use]
    pub fn dot(&self, rhs: &Self) -> T {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    /// 3D cross product $u \times v$.
    #[inline]
    #[must_use]
    pub fn cross(&self, rhs: &Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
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
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    /// Component-wise (Hadamard) product.
    #[inline]
    #[must_use]
    pub fn component_mul(&self, rhs: &Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }
}

impl<T: RealField + Copy> Vec3<T> {
    /// Euclidean norm $\|v\|_2$.
    #[inline]
    #[must_use]
    pub fn norm(&self) -> T {
        if self.x.is_nan() || self.y.is_nan() || self.z.is_nan() {
            return T::NAN;
        }
        if !self.x.is_finite() || !self.y.is_finite() || !self.z.is_finite() {
            return T::INFINITY;
        }
        let ax = self.x.abs();
        let ay = self.y.abs();
        let az = self.z.abs();
        let m = ax.max(ay).max(az);
        if m == T::zero() {
            return T::zero();
        }
        let sx = ax / m;
        let sy = ay / m;
        let sz = az / m;
        m * (sx * sx + sy * sy + sz * sz).sqrt()
    }

    /// Returns a unit vector in the same direction, or `None` if `norm` is non-finite or `<= eps`.
    #[inline]
    #[must_use]
    pub fn try_normalize(&self, eps: T) -> Option<Self> {
        let n = self.norm();
        if n.is_finite() && n > eps {
            Some(Self::new(self.x / n, self.y / n, self.z / n))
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

    /// Linearly interpolates between `self` and `other` by factor `t`.
    #[inline]
    #[must_use]
    pub fn lerp(&self, other: &Self, t: T) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
            self.z + (other.z - self.z) * t,
        )
    }
}
