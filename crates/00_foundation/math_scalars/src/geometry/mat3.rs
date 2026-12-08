// [cite:math_scalars]
//! `#![no_std]` fixed-size $3 \times 3$ row-major matrix [`Mat3`].

use crate::geometry::vec::Vec3;
use crate::traits::{RealField, Ring};
use core::ops::{Add, Index, IndexMut, Mul, Neg, Sub};

/// Stack-allocated $3 \times 3$ row-major matrix.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mat3<T> {
    /// Row-major entries `data[row][col]`.
    pub data: [[T; 3]; 3],
}

unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Mat3<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Mat3<T> {}

impl<T> Mat3<T> {
    /// Constructs a $3 \times 3$ matrix in row-major order.
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        m00: T,
        m01: T,
        m02: T,
        m10: T,
        m11: T,
        m12: T,
        m20: T,
        m21: T,
        m22: T,
    ) -> Self {
        Self {
            data: [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]],
        }
    }

    /// Constructs a $3 \times 3$ matrix from rows.
    #[inline]
    #[must_use]
    pub const fn from_rows(rows: [[T; 3]; 3]) -> Self {
        Self { data: rows }
    }

    /// Returns the number of rows (`3`).
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        3
    }

    /// Returns the number of columns (`3`).
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        3
    }

    /// Returns a flat row-major slice of length `9`.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.data.as_flattened()
    }

    /// Returns a flat mutable row-major slice of length `9`.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data.as_flattened_mut()
    }
}

impl<T: Ring + Copy> Mat3<T> {
    /// Returns the zero matrix.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            data: [[T::zero(); 3]; 3],
        }
    }

    /// Returns the identity matrix $I_3$.
    #[inline]
    #[must_use]
    pub fn identity() -> Self {
        let z = T::zero();
        let o = T::one();
        Self::new(o, z, z, z, o, z, z, z, o)
    }

    /// Returns a diagonal matrix with `d` along the main diagonal.
    #[inline]
    #[must_use]
    pub fn from_diagonal_element(d: T) -> Self {
        let z = T::zero();
        Self::new(d, z, z, z, d, z, z, z, d)
    }

    /// Returns a diagonal matrix from `diag`.
    #[inline]
    #[must_use]
    pub fn from_diagonal(diag: &Vec3<T>) -> Self {
        let z = T::zero();
        Self::new(diag.x, z, z, z, diag.y, z, z, z, diag.z)
    }

    /// Returns the transpose $A^T$.
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros();
        for r in 0..3 {
            for c in 0..3 {
                out.data[r][c] = self.data[c][r];
            }
        }
        out
    }

    /// Returns the trace $a_{00} + a_{11} + a_{22}$.
    #[inline]
    #[must_use]
    pub fn trace(&self) -> T {
        self.data[0][0] + self.data[1][1] + self.data[2][2]
    }

    /// Returns the determinant $\det(A)$.
    #[inline]
    #[must_use]
    pub fn determinant(&self) -> T {
        let a = &self.data;
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    }

    /// Scales every entry by `s`.
    #[inline]
    #[must_use]
    pub fn scale(&self, s: T) -> Self {
        let mut out = Self::zeros();
        for r in 0..3 {
            for c in 0..3 {
                out.data[r][c] = self.data[r][c] * s;
            }
        }
        out
    }
}

impl<T: RealField + Copy> Mat3<T> {
    /// Returns the matrix inverse $A^{-1}$, or `None` if singular or non-finite.
    #[inline]
    #[must_use]
    pub fn try_inverse(&self) -> Option<Self> {
        let mut scale = T::zero();
        for &v in self.as_slice() {
            if !v.is_finite() {
                return None;
            }
            scale = scale.max(v.abs());
        }
        if scale == T::zero() {
            return None;
        }
        let a = [
            [
                self.data[0][0] / scale,
                self.data[0][1] / scale,
                self.data[0][2] / scale,
            ],
            [
                self.data[1][0] / scale,
                self.data[1][1] / scale,
                self.data[1][2] / scale,
            ],
            [
                self.data[2][0] / scale,
                self.data[2][1] / scale,
                self.data[2][2] / scale,
            ],
        ];
        let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
        let c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2];
        let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
        let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
        if det == T::zero() || !det.is_finite() {
            return None;
        }
        let inv = T::one() / det;
        if !inv.is_finite() {
            return None;
        }
        let out = Self::new(
            (c00 * inv) / scale,
            ((a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv) / scale,
            ((a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv) / scale,
            (c01 * inv) / scale,
            ((a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv) / scale,
            ((a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv) / scale,
            (c02 * inv) / scale,
            ((a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv) / scale,
            ((a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv) / scale,
        );
        if out.as_slice().iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(out)
    }

    /// Builds a 3D rotation matrix from `axis` (normalized internally) and `angle` in radians.
    #[inline]
    #[must_use]
    pub fn from_axis_angle(axis: Vec3<T>, angle: T) -> Self {
        let Some(u) = axis.try_normalize(T::zero()) else {
            return Self::identity();
        };
        let (s, c) = angle.sin_cos();
        let omc = T::one() - c;
        Self::new(
            c + u.x * u.x * omc,
            u.x * u.y * omc - u.z * s,
            u.x * u.z * omc + u.y * s,
            u.y * u.x * omc + u.z * s,
            c + u.y * u.y * omc,
            u.y * u.z * omc - u.x * s,
            u.z * u.x * omc - u.y * s,
            u.z * u.y * omc + u.x * s,
            c + u.z * u.z * omc,
        )
    }

    /// Builds a 3D rotation matrix from intrinsic XYZ (roll, pitch, yaw) Euler angles in radians.
    #[inline]
    #[must_use]
    pub fn from_euler_angles(roll: T, pitch: T, yaw: T) -> Self {
        let (sr, cr) = roll.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let (sy, cy) = yaw.sin_cos();
        Self::new(
            cy * cp,
            cy * sp * sr - sy * cr,
            cy * sp * cr + sy * sr,
            sy * cp,
            sy * sp * sr + cy * cr,
            sy * sp * cr - cy * sr,
            -sp,
            cp * sr,
            cp * cr,
        )
    }
}

impl<T> Index<(usize, usize)> for Mat3<T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        &self.data[r][c]
    }
}

impl<T> IndexMut<(usize, usize)> for Mat3<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        &mut self.data[r][c]
    }
}

impl<T: Ring + Copy> Add for Mat3<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut out = Self::zeros();
        for r in 0..3 {
            for c in 0..3 {
                out.data[r][c] = self.data[r][c] + rhs.data[r][c];
            }
        }
        out
    }
}

impl<T: Ring + Copy> Sub for Mat3<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut out = Self::zeros();
        for r in 0..3 {
            for c in 0..3 {
                out.data[r][c] = self.data[r][c] - rhs.data[r][c];
            }
        }
        out
    }
}

impl<T: Ring + Copy> Neg for Mat3<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let mut out = Self::zeros();
        for r in 0..3 {
            for c in 0..3 {
                out.data[r][c] = -self.data[r][c];
            }
        }
        out
    }
}

impl<T: Ring + Copy> Mul<T> for Mat3<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        self.scale(rhs)
    }
}

impl<T: Ring + Copy> Mul<Vec3<T>> for Mat3<T> {
    type Output = Vec3<T>;
    #[inline]
    fn mul(self, v: Vec3<T>) -> Vec3<T> {
        let a = &self.data;
        Vec3::new(
            a[0][0] * v.x + a[0][1] * v.y + a[0][2] * v.z,
            a[1][0] * v.x + a[1][1] * v.y + a[1][2] * v.z,
            a[2][0] * v.x + a[2][1] * v.y + a[2][2] * v.z,
        )
    }
}

impl<T> Mat3<T> {
    /// Iterates over all entries in row-major order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data.iter().flat_map(|row| row.iter())
    }
}

impl<T: core::ops::Div<Output = T> + Copy> core::ops::Div<T> for Mat3<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        let mut data = self.data;
        for row in &mut data {
            for val in row {
                *val = *val / rhs;
            }
        }
        Self { data }
    }
}

impl<T: Ring + Copy> Mul<&Vec3<T>> for Mat3<T> {
    type Output = Vec3<T>;
    #[inline]
    fn mul(self, v: &Vec3<T>) -> Vec3<T> {
        self * *v
    }
}

impl<T: Ring + Copy> Mul<&Vec3<T>> for &Mat3<T> {
    type Output = Vec3<T>;
    #[inline]
    fn mul(self, v: &Vec3<T>) -> Vec3<T> {
        *self * *v
    }
}

impl<T: Ring + Copy> Mul<crate::geometry::Point3<T>> for Mat3<T> {
    type Output = crate::geometry::Point3<T>;
    #[inline]
    fn mul(self, p: crate::geometry::Point3<T>) -> crate::geometry::Point3<T> {
        crate::geometry::Point3::from_coords(self * p.coords)
    }
}

impl<T: Ring + Copy> Mul<&crate::geometry::Point3<T>> for Mat3<T> {
    type Output = crate::geometry::Point3<T>;
    #[inline]
    fn mul(self, p: &crate::geometry::Point3<T>) -> crate::geometry::Point3<T> {
        crate::geometry::Point3::from_coords(self * p.coords)
    }
}

impl<T: Ring + Copy> Mul<Mat3<T>> for Mat3<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut out = Self::zeros();
        for r in 0..3 {
            for c in 0..3 {
                out.data[r][c] = self.data[r][0] * rhs.data[0][c]
                    + self.data[r][1] * rhs.data[1][c]
                    + self.data[r][2] * rhs.data[2][c];
            }
        }
        out
    }
}
