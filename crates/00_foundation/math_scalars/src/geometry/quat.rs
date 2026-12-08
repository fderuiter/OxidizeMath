// [cite:math_scalars]
//! `#![no_std]` quaternion [`Quat`] for 3D rotations and orientation interpolation.

use crate::geometry::mat3::Mat3;
use crate::geometry::mat4::Mat4;
use crate::geometry::point::Point3;
use crate::geometry::vec::Vec3;
use crate::traits::{ComplexField, RealField, Ring};
use core::ops::{Add, Mul, Neg, Sub};

/// Stack-allocated quaternion $q = w + x\mathbf{i} + y\mathbf{j} + z\mathbf{k}$.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Quat<T> {
    /// Scalar (real) component $w$.
    pub w: T,
    /// First imaginary component $x$ ($\mathbf{i}$).
    pub x: T,
    /// Second imaginary component $y$ ($\mathbf{j}$).
    pub y: T,
    /// Third imaginary component $z$ ($\mathbf{k}$).
    pub z: T,
}

unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Quat<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Quat<T> {}

impl<T> Quat<T> {
    /// Constructs a quaternion from `(w, x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn new(w: T, x: T, y: T, z: T) -> Self {
        Self { w, x, y, z }
    }

    /// Constructs a quaternion from scalar `w` and imaginary vector `(x, y, z)`.
    #[inline]
    #[must_use]
    pub fn from_parts(w: T, v: Vec3<T>) -> Self {
        Self {
            w,
            x: v.x,
            y: v.y,
            z: v.z,
        }
    }

    /// Returns the imaginary vector part $(x, y, z)$.
    #[inline]
    #[must_use]
    pub fn imag_vec(self) -> Vec3<T> {
        Vec3::new(self.x, self.y, self.z)
    }
}

impl<T: Ring + Copy> Default for Quat<T> {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl<T: Ring + Copy> Quat<T> {
    /// Returns the identity rotation quaternion $(1, 0, 0, 0)$.
    #[inline]
    #[must_use]
    pub fn identity() -> Self {
        Self::new(T::one(), T::zero(), T::zero(), T::zero())
    }

    /// Returns the conjugate $q^* = w - x\mathbf{i} - y\mathbf{j} - z\mathbf{k}$.
    #[inline]
    #[must_use]
    pub fn conjugate(&self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// Four-dimensional dot product $q_1 \cdot q_2$.
    #[inline]
    #[must_use]
    pub fn dot(&self, rhs: &Self) -> T {
        self.w * rhs.w + self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    /// Squared norm $|q|^2 = w^2 + x^2 + y^2 + z^2$.
    #[inline]
    #[must_use]
    pub fn norm_squared(&self) -> T {
        self.dot(self)
    }

    /// Scales every component by `s`.
    #[inline]
    #[must_use]
    pub fn scale(&self, s: T) -> Self {
        Self::new(self.w * s, self.x * s, self.y * s, self.z * s)
    }
}

impl<T: RealField + Copy> Quat<T> {
    /// Euclidean norm $|q|$.
    #[inline]
    #[must_use]
    pub fn norm(&self) -> T {
        self.norm_squared().sqrt()
    }

    /// Returns a unit quaternion, or `None` if `norm <= eps`.
    #[inline]
    #[must_use]
    pub fn try_normalize(&self, eps: T) -> Option<Self> {
        let n = self.norm();
        if n > eps {
            Some(Self::new(self.w / n, self.x / n, self.y / n, self.z / n))
        } else {
            None
        }
    }

    /// Returns a unit quaternion, falling back to [`Self::identity`] when norm is zero.
    #[inline]
    #[must_use]
    pub fn normalize(&self) -> Self {
        self.try_normalize(T::zero()).unwrap_or_else(Self::identity)
    }

    /// Returns the multiplicative inverse $q^{-1} = q^* / |q|^2$, or identity if zero.
    #[inline]
    #[must_use]
    pub fn inverse(&self) -> Self {
        let n2 = self.norm_squared();
        if n2 > T::zero() {
            self.conjugate().scale(T::one() / n2)
        } else {
            Self::identity()
        }
    }

    /// Constructs a unit quaternion from rotation `axis` and `angle` (radians).
    #[inline]
    #[must_use]
    pub fn from_axis_angle(axis: Vec3<T>, angle: T) -> Self {
        let Some(u) = axis.try_normalize(T::zero()) else {
            return Self::identity();
        };
        let half = angle * <T as ComplexField>::from_f64(0.5);
        let (s, c) = half.sin_cos();
        Self::new(c, u.x * s, u.y * s, u.z * s)
    }

    /// Constructs a unit quaternion from a scaled axis vector $\theta \hat{u}$.
    #[inline]
    #[must_use]
    pub fn from_scaled_axis(axis_angle: Vec3<T>) -> Self {
        let angle = axis_angle.norm();
        if angle == T::zero() {
            Self::identity()
        } else {
            Self::from_axis_angle(axis_angle, angle)
        }
    }

    /// Constructs a unit quaternion from intrinsic XYZ (roll, pitch, yaw) Euler angles in radians.
    #[inline]
    #[must_use]
    pub fn from_euler_angles(roll: T, pitch: T, yaw: T) -> Self {
        let half = <T as ComplexField>::from_f64(0.5);
        let (sr, cr) = (roll * half).sin_cos();
        let (sp, cp) = (pitch * half).sin_cos();
        let (sy, cy) = (yaw * half).sin_cos();
        Self::new(
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )
    }

    /// Rotates a 3D vector $v$ by this unit quaternion: $q v q^*$.
    #[inline]
    #[must_use]
    pub fn rotate_vector(&self, v: Vec3<T>) -> Vec3<T> {
        let two = <T as ComplexField>::from_f64(2.0);
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(&v).scale(two);
        v + t.scale(self.w) + qv.cross(&t)
    }

    /// Alias for [`Self::rotate_vector`].
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, v: Vec3<T>) -> Vec3<T> {
        self.rotate_vector(v)
    }

    /// Rotates a 3D point about the origin.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p: Point3<T>) -> Point3<T> {
        Point3::from_coords(self.rotate_vector(p.coords))
    }

    /// Converts this unit quaternion to a $3 \times 3$ rotation matrix.
    #[inline]
    #[must_use]
    pub fn to_rotation_matrix(&self) -> Mat3<T> {
        let q = self.normalize();
        let one = T::one();
        let two = <T as ComplexField>::from_f64(2.0);
        let (xx, yy, zz) = (q.x * q.x, q.y * q.y, q.z * q.z);
        let (xy, xz, yz) = (q.x * q.y, q.x * q.z, q.y * q.z);
        let (wx, wy, wz) = (q.w * q.x, q.w * q.y, q.w * q.z);
        Mat3::new(
            one - two * (yy + zz),
            two * (xy - wz),
            two * (xz + wy),
            two * (xy + wz),
            one - two * (xx + zz),
            two * (yz - wx),
            two * (xz - wy),
            two * (yz + wx),
            one - two * (xx + yy),
        )
    }

    /// Converts this unit quaternion to a $4 \times 4$ homogeneous rotation matrix.
    #[inline]
    #[must_use]
    pub fn to_homogeneous(&self) -> Mat4<T> {
        let r = self.to_rotation_matrix().data;
        let z = T::zero();
        let o = T::one();
        Mat4::new(
            r[0][0], r[0][1], r[0][2], z, r[1][0], r[1][1], r[1][2], z, r[2][0], r[2][1], r[2][2],
            z, z, z, z, o,
        )
    }

    /// Spherical linear interpolation (SLERP) between `self` and `other` at `t` in `[0, 1]`.
    #[inline]
    #[must_use]
    pub fn slerp(&self, other: &Self, t: T) -> Self {
        let mut dot = self.dot(other);
        let mut target = *other;
        if dot < T::zero() {
            dot = -dot;
            target = -target;
        }
        let threshold = <T as ComplexField>::from_f64(0.9995);
        if dot > threshold {
            let res = *self + (target - *self).scale(t);
            return res.normalize();
        }
        let theta_0 = dot.acos();
        let theta = theta_0 * t;
        let sin_theta = theta.sin();
        let sin_theta_0 = theta_0.sin();
        let s0 = theta.cos() - dot * sin_theta / sin_theta_0;
        let s1 = sin_theta / sin_theta_0;
        (self.scale(s0) + target.scale(s1)).normalize()
    }
}

impl<T: Ring + Copy> Add for Quat<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.w + rhs.w,
            self.x + rhs.x,
            self.y + rhs.y,
            self.z + rhs.z,
        )
    }
}

impl<T: Ring + Copy> Sub for Quat<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.w - rhs.w,
            self.x - rhs.x,
            self.y - rhs.y,
            self.z - rhs.z,
        )
    }
}

impl<T: Ring + Copy> Neg for Quat<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.w, -self.x, -self.y, -self.z)
    }
}

impl<T: Ring + Copy> Mul for Quat<T> {
    type Output = Self;
    #[inline]
    fn mul(self, r: Self) -> Self {
        Self::new(
            self.w * r.w - self.x * r.x - self.y * r.y - self.z * r.z,
            self.w * r.x + self.x * r.w + self.y * r.z - self.z * r.y,
            self.w * r.y - self.x * r.z + self.y * r.w + self.z * r.x,
            self.w * r.z + self.x * r.y - self.y * r.x + self.z * r.w,
        )
    }
}

impl<T: RealField + Copy> Mul<Vec3<T>> for Quat<T> {
    type Output = Vec3<T>;
    #[inline]
    fn mul(self, v: Vec3<T>) -> Vec3<T> {
        self.rotate_vector(v)
    }
}

impl<T: RealField + Copy> Mul<Point3<T>> for Quat<T> {
    type Output = Point3<T>;
    #[inline]
    fn mul(self, p: Point3<T>) -> Point3<T> {
        self.transform_point(p)
    }
}
