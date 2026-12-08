// [cite:math_scalars]
//! `#![no_std]` fixed-size $2 \times 2$ row-major matrix [`Mat2`].

use crate::geometry::vec::Vec2;
use crate::traits::{RealField, Ring};
use core::ops::{Add, Index, IndexMut, Mul, Neg, Sub};

/// Stack-allocated $2 \times 2$ row-major matrix.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mat2<T> {
    /// Row-major entries `data[row][col]`.
    pub data: [[T; 2]; 2],
}

unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for Mat2<T> {}
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for Mat2<T> {}

impl<T> Mat2<T> {
    /// Constructs a $2 \times 2$ matrix in row-major order.
    #[inline]
    #[must_use]
    pub const fn new(m00: T, m01: T, m10: T, m11: T) -> Self {
        Self {
            data: [[m00, m01], [m10, m11]],
        }
    }

    /// Constructs a $2 \times 2$ matrix from rows.
    #[inline]
    #[must_use]
    pub const fn from_rows(rows: [[T; 2]; 2]) -> Self {
        Self { data: rows }
    }

    /// Returns the number of rows (`2`).
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        2
    }

    /// Returns the number of columns (`2`).
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        2
    }

    /// Returns a flat row-major slice of length `4`.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.data.as_flattened()
    }

    /// Returns a flat mutable row-major slice of length `4`.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data.as_flattened_mut()
    }
}

impl<T: Ring + Copy> Mat2<T> {
    /// Returns the zero matrix.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self::new(T::zero(), T::zero(), T::zero(), T::zero())
    }

    /// Returns the identity matrix $I_2$.
    #[inline]
    #[must_use]
    pub fn identity() -> Self {
        Self::new(T::one(), T::zero(), T::zero(), T::one())
    }

    /// Returns a diagonal matrix with `d` along the main diagonal.
    #[inline]
    #[must_use]
    pub fn from_diagonal_element(d: T) -> Self {
        Self::new(d, T::zero(), T::zero(), d)
    }

    /// Returns a diagonal matrix from `diag`.
    #[inline]
    #[must_use]
    pub fn from_diagonal(diag: &Vec2<T>) -> Self {
        Self::new(diag.x, T::zero(), T::zero(), diag.y)
    }

    /// Returns the transpose $A^T$.
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> Self {
        Self::new(
            self.data[0][0],
            self.data[1][0],
            self.data[0][1],
            self.data[1][1],
        )
    }

    /// Returns the trace $a_{00} + a_{11}$.
    #[inline]
    #[must_use]
    pub fn trace(&self) -> T {
        self.data[0][0] + self.data[1][1]
    }

    /// Returns the determinant $a_{00} a_{11} - a_{01} a_{10}$.
    #[inline]
    #[must_use]
    pub fn determinant(&self) -> T {
        self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
    }

    /// Scales every entry by `s`.
    #[inline]
    #[must_use]
    pub fn scale(&self, s: T) -> Self {
        Self::new(
            self.data[0][0] * s,
            self.data[0][1] * s,
            self.data[1][0] * s,
            self.data[1][1] * s,
        )
    }
}

impl<T: RealField + Copy> Mat2<T> {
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
        let s00 = self.data[0][0] / scale;
        let s01 = self.data[0][1] / scale;
        let s10 = self.data[1][0] / scale;
        let s11 = self.data[1][1] / scale;
        let det = s00 * s11 - s01 * s10;
        if det == T::zero() || !det.is_finite() {
            return None;
        }
        let inv_det = T::one() / det;
        if !inv_det.is_finite() {
            return None;
        }
        let out = Self::new(
            (s11 * inv_det) / scale,
            (-s01 * inv_det) / scale,
            (-s10 * inv_det) / scale,
            (s00 * inv_det) / scale,
        );
        if out.as_slice().iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(out)
    }
}

impl<T> Index<(usize, usize)> for Mat2<T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        &self.data[r][c]
    }
}

impl<T> IndexMut<(usize, usize)> for Mat2<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        &mut self.data[r][c]
    }
}

impl<T: Ring + Copy> Add for Mat2<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.data[0][0] + rhs.data[0][0],
            self.data[0][1] + rhs.data[0][1],
            self.data[1][0] + rhs.data[1][0],
            self.data[1][1] + rhs.data[1][1],
        )
    }
}

impl<T: Ring + Copy> Sub for Mat2<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.data[0][0] - rhs.data[0][0],
            self.data[0][1] - rhs.data[0][1],
            self.data[1][0] - rhs.data[1][0],
            self.data[1][1] - rhs.data[1][1],
        )
    }
}

impl<T: Ring + Copy> Neg for Mat2<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(
            -self.data[0][0],
            -self.data[0][1],
            -self.data[1][0],
            -self.data[1][1],
        )
    }
}

impl<T: Ring + Copy> Mul<T> for Mat2<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        self.scale(rhs)
    }
}

impl<T: Ring + Copy> Mul<Vec2<T>> for Mat2<T> {
    type Output = Vec2<T>;
    #[inline]
    fn mul(self, v: Vec2<T>) -> Vec2<T> {
        Vec2::new(
            self.data[0][0] * v.x + self.data[0][1] * v.y,
            self.data[1][0] * v.x + self.data[1][1] * v.y,
        )
    }
}

impl<T> Mat2<T> {
    /// Iterates over all entries in row-major order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data.iter().flat_map(|row| row.iter())
    }
}

impl<T: core::ops::Div<Output = T> + Copy> core::ops::Div<T> for Mat2<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        Self::new(
            self.data[0][0] / rhs,
            self.data[0][1] / rhs,
            self.data[1][0] / rhs,
            self.data[1][1] / rhs,
        )
    }
}

impl<T: Ring + Copy> Mul<Mat2<T>> for Mat2<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.data[0][0] * rhs.data[0][0] + self.data[0][1] * rhs.data[1][0],
            self.data[0][0] * rhs.data[0][1] + self.data[0][1] * rhs.data[1][1],
            self.data[1][0] * rhs.data[0][0] + self.data[1][1] * rhs.data[1][0],
            self.data[1][0] * rhs.data[0][1] + self.data[1][1] * rhs.data[1][1],
        )
    }
}
