// [cite:math_scalars]
//! `#![no_std]` fixed-size $4 \times 4$ row-major matrix [`Mat4`].

use crate::geometry::point::Point3;
use crate::geometry::vec::{Vec3, Vec4};
use crate::traits::{RealField, Ring};
use core::ops::{Add, Index, IndexMut, Mul, Neg, Sub};

/// Stack-allocated $4 \times 4$ row-major matrix.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mat4<T> {
    /// Row-major entries `data[row][col]`.
    pub data: [[T; 4]; 4],
}

unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Mat4<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Mat4<T> {}

impl<T> Mat4<T> {
    /// Constructs a $4 \times 4$ matrix from rows.
    #[inline]
    #[must_use]
    pub const fn from_rows(rows: [[T; 4]; 4]) -> Self {
        Self { data: rows }
    }

    /// Constructs a $4 \times 4$ matrix in row-major order.
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        m00: T,
        m01: T,
        m02: T,
        m03: T,
        m10: T,
        m11: T,
        m12: T,
        m13: T,
        m20: T,
        m21: T,
        m22: T,
        m23: T,
        m30: T,
        m31: T,
        m32: T,
        m33: T,
    ) -> Self {
        Self {
            data: [
                [m00, m01, m02, m03],
                [m10, m11, m12, m13],
                [m20, m21, m22, m23],
                [m30, m31, m32, m33],
            ],
        }
    }

    /// Returns the number of rows (`4`).
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        4
    }

    /// Returns the number of columns (`4`).
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        4
    }

    /// Returns a flat row-major slice of length `16`.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.data.as_flattened()
    }

    /// Returns a flat mutable row-major slice of length `16`.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data.as_flattened_mut()
    }
}

impl<T: Ring + Copy> Mat4<T> {
    /// Returns the zero matrix.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            data: [[T::zero(); 4]; 4],
        }
    }

    /// Returns the identity matrix $I_4$.
    #[inline]
    #[must_use]
    pub fn identity() -> Self {
        let mut out = Self::zeros();
        for i in 0..4 {
            out.data[i][i] = T::one();
        }
        out
    }

    /// Returns a diagonal matrix with `d` along the main diagonal.
    #[inline]
    #[must_use]
    pub fn from_diagonal_element(d: T) -> Self {
        let mut out = Self::zeros();
        for i in 0..4 {
            out.data[i][i] = d;
        }
        out
    }

    /// Returns a diagonal matrix from `diag`.
    #[inline]
    #[must_use]
    pub fn from_diagonal(diag: &Vec4<T>) -> Self {
        let mut out = Self::zeros();
        out.data[0][0] = diag.x;
        out.data[1][1] = diag.y;
        out.data[2][2] = diag.z;
        out.data[3][3] = diag.w;
        out
    }

    /// Builds a homogeneous 3D translation matrix.
    #[inline]
    #[must_use]
    pub fn from_translation(t: Vec3<T>) -> Self {
        let mut out = Self::identity();
        out.data[0][3] = t.x;
        out.data[1][3] = t.y;
        out.data[2][3] = t.z;
        out
    }

    /// Returns the transpose $A^T$.
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros();
        for r in 0..4 {
            for c in 0..4 {
                out.data[r][c] = self.data[c][r];
            }
        }
        out
    }

    /// Returns the trace $\sum_{i=0}^3 a_{ii}$.
    #[inline]
    #[must_use]
    pub fn trace(&self) -> T {
        self.data[0][0] + self.data[1][1] + self.data[2][2] + self.data[3][3]
    }

    /// Transforms a 3D vector using the upper-left $3 \times 3$ linear part.
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, v: Vec3<T>) -> Vec3<T> {
        let a = &self.data;
        Vec3::new(
            a[0][0] * v.x + a[0][1] * v.y + a[0][2] * v.z,
            a[1][0] * v.x + a[1][1] * v.y + a[1][2] * v.z,
            a[2][0] * v.x + a[2][1] * v.y + a[2][2] * v.z,
        )
    }

    /// Scales every entry by `s`.
    #[inline]
    #[must_use]
    pub fn scale(&self, s: T) -> Self {
        let mut out = Self::zeros();
        for r in 0..4 {
            for c in 0..4 {
                out.data[r][c] = self.data[r][c] * s;
            }
        }
        out
    }
}

impl<T: RealField + Copy> Mat4<T> {
    /// Transforms a 3D point in homogeneous coordinates with perspective division when $w \neq 0$.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p: Point3<T>) -> Point3<T> {
        let v = *self * Vec4::new(p.x, p.y, p.z, T::one());
        if v.w != T::zero() && v.w != T::one() {
            Point3::new(v.x / v.w, v.y / v.w, v.z / v.w)
        } else {
            Point3::new(v.x, v.y, v.z)
        }
    }

    /// Returns the determinant $\det(A)$ via $2 \times 2$ Laplace expansion.
    #[inline]
    #[must_use]
    pub fn determinant(&self) -> T {
        let a = &self.data;
        let s0 = a[0][0] * a[1][1] - a[1][0] * a[0][1];
        let s1 = a[0][0] * a[1][2] - a[1][0] * a[0][2];
        let s2 = a[0][0] * a[1][3] - a[1][0] * a[0][3];
        let s3 = a[0][1] * a[1][2] - a[1][1] * a[0][2];
        let s4 = a[0][1] * a[1][3] - a[1][1] * a[0][3];
        let s5 = a[0][2] * a[1][3] - a[1][2] * a[0][3];
        let c5 = a[2][2] * a[3][3] - a[3][2] * a[2][3];
        let c4 = a[2][1] * a[3][3] - a[3][1] * a[2][3];
        let c3 = a[2][1] * a[3][2] - a[3][1] * a[2][2];
        let c2 = a[2][0] * a[3][3] - a[3][0] * a[2][3];
        let c1 = a[2][0] * a[3][2] - a[3][0] * a[2][2];
        let c0 = a[2][0] * a[3][1] - a[3][0] * a[2][1];
        s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
    }

    fn scaled_entries(&self) -> Option<(T, [[T; 4]; 4])> {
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
        let mut b = [[T::zero(); 4]; 4];
        for (dst_row, src_row) in b.iter_mut().zip(&self.data) {
            for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                *dst = src / scale;
            }
        }
        Some((scale, b))
    }

    /// Returns the matrix inverse $A^{-1}$, or `None` if singular or non-finite.
    #[inline]
    #[must_use]
    pub fn try_inverse(&self) -> Option<Self> {
        let (scale, a) = self.scaled_entries()?;
        let s0 = a[0][0] * a[1][1] - a[1][0] * a[0][1];
        let s1 = a[0][0] * a[1][2] - a[1][0] * a[0][2];
        let s2 = a[0][0] * a[1][3] - a[1][0] * a[0][3];
        let s3 = a[0][1] * a[1][2] - a[1][1] * a[0][2];
        let s4 = a[0][1] * a[1][3] - a[1][1] * a[0][3];
        let s5 = a[0][2] * a[1][3] - a[1][2] * a[0][3];
        let c5 = a[2][2] * a[3][3] - a[3][2] * a[2][3];
        let c4 = a[2][1] * a[3][3] - a[3][1] * a[2][3];
        let c3 = a[2][1] * a[3][2] - a[3][1] * a[2][2];
        let c2 = a[2][0] * a[3][3] - a[3][0] * a[2][3];
        let c1 = a[2][0] * a[3][2] - a[3][0] * a[2][2];
        let c0 = a[2][0] * a[3][1] - a[3][0] * a[2][1];
        let det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
        if det == T::zero() || !det.is_finite() {
            return None;
        }
        let inv = T::one() / det;
        if !inv.is_finite() {
            return None;
        }
        let out = Self::new(
            ((a[1][1] * c5 - a[1][2] * c4 + a[1][3] * c3) * inv) / scale,
            ((-a[0][1] * c5 + a[0][2] * c4 - a[0][3] * c3) * inv) / scale,
            ((a[3][1] * s5 - a[3][2] * s4 + a[3][3] * s3) * inv) / scale,
            ((-a[2][1] * s5 + a[2][2] * s4 - a[2][3] * s3) * inv) / scale,
            ((-a[1][0] * c5 + a[1][2] * c2 - a[1][3] * c1) * inv) / scale,
            ((a[0][0] * c5 - a[0][2] * c2 + a[0][3] * c1) * inv) / scale,
            ((-a[3][0] * s5 + a[3][2] * s2 - a[3][3] * s1) * inv) / scale,
            ((a[2][0] * s5 - a[2][2] * s2 + a[2][3] * s1) * inv) / scale,
            ((a[1][0] * c4 - a[1][1] * c2 + a[1][3] * c0) * inv) / scale,
            ((-a[0][0] * c4 + a[0][1] * c2 - a[0][3] * c0) * inv) / scale,
            ((a[3][0] * s4 - a[3][1] * s2 + a[3][3] * s0) * inv) / scale,
            ((-a[2][0] * s4 + a[2][1] * s2 - a[2][3] * s0) * inv) / scale,
            ((-a[1][0] * c3 + a[1][1] * c1 - a[1][2] * c0) * inv) / scale,
            ((a[0][0] * c3 - a[0][1] * c1 + a[0][2] * c0) * inv) / scale,
            ((-a[3][0] * s3 + a[3][1] * s1 - a[3][2] * s0) * inv) / scale,
            ((a[2][0] * s3 - a[2][1] * s1 + a[2][2] * s0) * inv) / scale,
        );
        if out.as_slice().iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(out)
    }
}

impl<T> Index<(usize, usize)> for Mat4<T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        &self.data[r][c]
    }
}

impl<T> IndexMut<(usize, usize)> for Mat4<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        &mut self.data[r][c]
    }
}

impl<T: Ring + Copy> Add for Mat4<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut out = Self::zeros();
        for r in 0..4 {
            for c in 0..4 {
                out.data[r][c] = self.data[r][c] + rhs.data[r][c];
            }
        }
        out
    }
}

impl<T: Ring + Copy> Sub for Mat4<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut out = Self::zeros();
        for r in 0..4 {
            for c in 0..4 {
                out.data[r][c] = self.data[r][c] - rhs.data[r][c];
            }
        }
        out
    }
}

impl<T: Ring + Copy> Neg for Mat4<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let mut out = Self::zeros();
        for r in 0..4 {
            for c in 0..4 {
                out.data[r][c] = -self.data[r][c];
            }
        }
        out
    }
}

impl<T: Ring + Copy> Mul<T> for Mat4<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        self.scale(rhs)
    }
}

impl<T: Ring + Copy> Mul<Vec4<T>> for Mat4<T> {
    type Output = Vec4<T>;
    #[inline]
    fn mul(self, v: Vec4<T>) -> Vec4<T> {
        let a = &self.data;
        Vec4::new(
            a[0][0] * v.x + a[0][1] * v.y + a[0][2] * v.z + a[0][3] * v.w,
            a[1][0] * v.x + a[1][1] * v.y + a[1][2] * v.z + a[1][3] * v.w,
            a[2][0] * v.x + a[2][1] * v.y + a[2][2] * v.z + a[2][3] * v.w,
            a[3][0] * v.x + a[3][1] * v.y + a[3][2] * v.z + a[3][3] * v.w,
        )
    }
}

impl<T> Mat4<T> {
    /// Iterates over all entries in row-major order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data.iter().flat_map(|row| row.iter())
    }
}

impl<T: core::ops::Div<Output = T> + Copy> core::ops::Div<T> for Mat4<T> {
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

impl<T: Ring + Copy> Mul<&Vec4<T>> for Mat4<T> {
    type Output = Vec4<T>;
    #[inline]
    fn mul(self, v: &Vec4<T>) -> Vec4<T> {
        self * *v
    }
}

impl<T: Ring + Copy> Mul<&Vec4<T>> for &Mat4<T> {
    type Output = Vec4<T>;
    #[inline]
    fn mul(self, v: &Vec4<T>) -> Vec4<T> {
        *self * *v
    }
}

impl<T: Ring + Copy> Mul<Mat4<T>> for Mat4<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut out = Self::zeros();
        for r in 0..4 {
            for c in 0..4 {
                out.data[r][c] = self.data[r][0] * rhs.data[0][c]
                    + self.data[r][1] * rhs.data[1][c]
                    + self.data[r][2] * rhs.data[2][c]
                    + self.data[r][3] * rhs.data[3][c];
            }
        }
        out
    }
}
