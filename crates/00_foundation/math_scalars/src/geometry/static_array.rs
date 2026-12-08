// [cite:math_scalars]
//! `#![no_std]` stack-allocated const-generic fixed-dimension vector [`StaticVec`] and
//! square matrix [`StaticMat`] for differential geometry and tensor calculations.

use crate::traits::{RealField, Ring};
use core::ops::{
    Add, AddAssign, Deref, DerefMut, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub,
    SubAssign,
};

/// Stack-allocated fixed-length vector `[T; N]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct StaticVec<T, const N: usize> {
    /// Contiguous stack elements.
    pub data: [T; N],
}

impl<T, const N: usize> StaticVec<T, N> {
    /// Wraps a fixed-size array as a [`StaticVec`].
    #[inline]
    #[must_use]
    pub const fn from_array(data: [T; N]) -> Self {
        Self { data }
    }

    /// Returns the vector length `N`.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        N
    }

    /// Returns `true` when `N == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        N == 0
    }

    /// Immutable slice view.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutable slice view.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Builds a [`StaticVec`] by evaluating `f(i)` for each index `0..N`.
    #[inline]
    #[must_use]
    pub fn from_fn<F: FnMut(usize) -> T>(f: F) -> Self {
        Self {
            data: core::array::from_fn(f),
        }
    }
}

impl<T: Copy, const N: usize> StaticVec<T, N> {
    /// Constructs a vector filled with `val`.
    #[inline]
    #[must_use]
    pub const fn splat(val: T) -> Self {
        Self { data: [val; N] }
    }
}

impl<T: Ring + Copy, const N: usize> StaticVec<T, N> {
    /// Zero vector.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            data: [T::zero(); N],
        }
    }

    /// Euclidean dot product.
    #[inline]
    #[must_use]
    pub fn dot(&self, rhs: &Self) -> T {
        let mut acc = T::zero();
        for i in 0..N {
            acc += self.data[i] * rhs.data[i];
        }
        acc
    }

    /// Squared Euclidean norm.
    #[inline]
    #[must_use]
    pub fn norm_squared(&self) -> T {
        self.dot(self)
    }
}

impl<T: RealField + Copy, const N: usize> StaticVec<T, N> {
    /// Euclidean norm $\|v\|_2$.
    #[inline]
    #[must_use]
    pub fn norm(&self) -> T {
        self.norm_squared().sqrt()
    }
}

impl<T: Ring + Copy, const N: usize> Default for StaticVec<T, N> {
    #[inline]
    fn default() -> Self {
        Self::zeros()
    }
}

impl<T, const N: usize> Deref for StaticVec<T, N> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T, const N: usize> DerefMut for StaticVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<T, const N: usize> Index<usize> for StaticVec<T, N> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.data[idx]
    }
}

impl<T, const N: usize> IndexMut<usize> for StaticVec<T, N> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        &mut self.data[idx]
    }
}

impl<T: Copy + Add<Output = T>, const N: usize> Add for StaticVec<T, N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::from_fn(|i| self.data[i] + rhs.data[i])
    }
}

impl<T: Copy + AddAssign, const N: usize> AddAssign for StaticVec<T, N> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.data[i] += rhs.data[i];
        }
    }
}

impl<T: Copy + Sub<Output = T>, const N: usize> Sub for StaticVec<T, N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::from_fn(|i| self.data[i] - rhs.data[i])
    }
}

impl<T: Copy + SubAssign, const N: usize> SubAssign for StaticVec<T, N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.data[i] -= rhs.data[i];
        }
    }
}

impl<T: Copy + Neg<Output = T>, const N: usize> Neg for StaticVec<T, N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::from_fn(|i| -self.data[i])
    }
}

impl<T: Copy + Mul<Output = T>, const N: usize> Mul<T> for StaticVec<T, N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        Self::from_fn(|i| self.data[i] * rhs)
    }
}

impl<T: Copy + MulAssign, const N: usize> MulAssign<T> for StaticVec<T, N> {
    #[inline]
    fn mul_assign(&mut self, rhs: T) {
        for i in 0..N {
            self.data[i] *= rhs;
        }
    }
}

impl<T: Copy + Div<Output = T>, const N: usize> Div<T> for StaticVec<T, N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        Self::from_fn(|i| self.data[i] / rhs)
    }
}

impl<T: Copy + DivAssign, const N: usize> DivAssign<T> for StaticVec<T, N> {
    #[inline]
    fn div_assign(&mut self, rhs: T) {
        for i in 0..N {
            self.data[i] /= rhs;
        }
    }
}

impl<const N: usize> Mul<StaticVec<f64, N>> for f64 {
    type Output = StaticVec<f64, N>;
    #[inline]
    fn mul(self, rhs: StaticVec<f64, N>) -> StaticVec<f64, N> {
        rhs * self
    }
}

/// Stack-allocated row-major fixed-dimension square matrix `[[T; N]; N]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct StaticMat<T, const N: usize> {
    /// Row-major entries `rows[r][c]`.
    pub rows: [[T; N]; N],
}

impl<T: Ring + Copy, const N: usize> StaticMat<T, N> {
    /// Zero matrix.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            rows: [[T::zero(); N]; N],
        }
    }

    /// Identity matrix $I_N$.
    #[inline]
    #[must_use]
    pub fn identity() -> Self {
        let mut m = Self::zeros();
        for i in 0..N {
            m.rows[i][i] = T::one();
        }
        m
    }

    /// Builds a [`StaticMat`] from `f(row, col)`.
    #[inline]
    #[must_use]
    pub fn from_fn<F: FnMut(usize, usize) -> T>(mut f: F) -> Self {
        Self {
            rows: core::array::from_fn(|r| core::array::from_fn(|c| f(r, c))),
        }
    }

    /// Iterates over all entries in row-major order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.rows.iter().flat_map(|row| row.iter())
    }
}

impl<T: RealField + Copy, const N: usize> StaticMat<T, N> {
    /// Stack-allocated Gauss-Jordan inverse with partial pivoting (`0` heap allocations).
    #[must_use]
    pub fn try_inverse(&self) -> Option<Self> {
        let mut a = self.rows;
        let mut inv = Self::identity().rows;
        let eps = T::from_f64(1e-15);
        for col in 0..N {
            let mut pivot_row = col;
            let mut max_val = a[col][col].abs();
            for (r, row) in a.iter().enumerate().skip(col + 1) {
                let v = row[col].abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = r;
                }
            }
            if !max_val.is_finite() || max_val <= eps {
                return None;
            }
            if pivot_row != col {
                a.swap(col, pivot_row);
                inv.swap(col, pivot_row);
            }
            let pivot = a[col][col];
            for j in 0..N {
                a[col][j] /= pivot;
                inv[col][j] /= pivot;
            }
            for r in 0..N {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                for j in 0..N {
                    let av = a[col][j];
                    let iv = inv[col][j];
                    a[r][j] -= factor * av;
                    inv[r][j] -= factor * iv;
                }
            }
        }
        Some(Self { rows: inv })
    }
}

impl<T: Ring + Copy, const N: usize> Default for StaticMat<T, N> {
    #[inline]
    fn default() -> Self {
        Self::zeros()
    }
}

impl<T> StaticVec<T, 3> {
    /// Constructs a 3-element static vector.
    #[inline]
    #[must_use]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self { data: [x, y, z] }
    }
}

impl<T> StaticVec<T, 4> {
    /// Constructs a 4-element static vector.
    #[inline]
    #[must_use]
    pub const fn new(x: T, y: T, z: T, w: T) -> Self {
        Self { data: [x, y, z, w] }
    }
}

impl<T> StaticMat<T, 2> {
    /// Constructs a 2x2 matrix in row-major order.
    #[inline]
    #[must_use]
    pub const fn new(m00: T, m01: T, m10: T, m11: T) -> Self {
        Self {
            rows: [[m00, m01], [m10, m11]],
        }
    }
}

impl<T> StaticMat<T, 3> {
    /// Constructs a 3x3 matrix in row-major order.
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
            rows: [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]],
        }
    }
}

impl<T: Copy> From<crate::geometry::Vec4<T>> for StaticVec<T, 4> {
    #[inline]
    fn from(v: crate::geometry::Vec4<T>) -> Self {
        Self {
            data: [v.x, v.y, v.z, v.w],
        }
    }
}

impl<T: Copy> From<StaticVec<T, 4>> for crate::geometry::Vec4<T> {
    #[inline]
    fn from(v: StaticVec<T, 4>) -> Self {
        Self::new(v.data[0], v.data[1], v.data[2], v.data[3])
    }
}

impl<T: Copy> From<crate::geometry::Mat4<T>> for StaticMat<T, 4> {
    #[inline]
    fn from(m: crate::geometry::Mat4<T>) -> Self {
        Self { rows: m.data }
    }
}

impl<T: Copy> From<StaticMat<T, 4>> for crate::geometry::Mat4<T> {
    #[inline]
    fn from(m: StaticMat<T, 4>) -> Self {
        Self::from_rows(m.rows)
    }
}

impl<T: Ring + Copy, const N: usize> Add for StaticMat<T, N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::from_fn(|r, c| self.rows[r][c] + rhs.rows[r][c])
    }
}

impl<T: Ring + Copy, const N: usize> Sub for StaticMat<T, N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::from_fn(|r, c| self.rows[r][c] - rhs.rows[r][c])
    }
}

impl<T: Ring + Copy, const N: usize> Mul<T> for StaticMat<T, N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        Self::from_fn(|r, c| self.rows[r][c] * rhs)
    }
}

impl<T: core::ops::Div<Output = T> + Copy, const N: usize> Div<T> for StaticMat<T, N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        Self {
            rows: core::array::from_fn(|r| core::array::from_fn(|c| self.rows[r][c] / rhs)),
        }
    }
}

impl<T, const N: usize> Index<(usize, usize)> for StaticMat<T, N> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        &self.rows[r][c]
    }
}

impl<T, const N: usize> IndexMut<(usize, usize)> for StaticMat<T, N> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        &mut self.rows[r][c]
    }
}

impl<T> StaticVec<T, 2> {
    /// Constructs a 2-component static vector.
    #[inline]
    pub const fn new(x: T, y: T) -> Self {
        Self { data: [x, y] }
    }
}

impl<T: Ring + Copy, const N: usize> Mul<StaticMat<T, N>> for StaticMat<T, N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::from_fn(|r, c| {
            let mut acc = T::zero();
            for k in 0..N {
                acc += self.rows[r][k] * rhs.rows[k][c];
            }
            acc
        })
    }
}

impl<T: RealField + Copy, const N: usize> StaticMat<T, N> {
    /// Frobenius norm of the square matrix.
    #[inline]
    pub fn norm(&self) -> T {
        let mut acc = T::zero();
        for r in 0..N {
            for c in 0..N {
                acc += self.rows[r][c] * self.rows[r][c];
            }
        }
        acc.sqrt()
    }
}
