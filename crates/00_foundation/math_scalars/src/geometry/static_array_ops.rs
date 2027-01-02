// [cite:math_scalars]
//! Conversions, arithmetic operators, indexing, and norms for [`StaticVec`] and [`StaticMat`].

use super::static_array::{StaticMat, StaticVec};
use crate::traits::Ring;
use core::ops::{Add, Div, Index, IndexMut, Mul, Sub};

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
