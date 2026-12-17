// [cite:math_scalars]
//! Row-major `alloc`-backed owned dynamic matrix [`DenseMatrix`].

use crate::dense::vector::DenseVector;
use crate::linalg_error::{LinalgError, mat_idx};
use crate::traits::{ComplexField, Ring};
use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Index, IndexMut};

/// Owned dynamically-sized dense matrix stored in contiguous row-major order.
///
/// Layout matches `engine_linalg::DenseView`: entry `(r, c)` is at `data[mat_idx(r, c, ncols)]`.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct DenseMatrix<T> {
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
}

impl<T> DenseMatrix<T> {
    /// Fallibly wraps a row-major `Vec<T>` as an `nrows x ncols` [`DenseMatrix`].
    #[inline]
    pub fn try_from_row_vec(nrows: usize, ncols: usize, data: Vec<T>) -> Result<Self, LinalgError> {
        if nrows.checked_mul(ncols) != Some(data.len()) {
            return Err(LinalgError::DimensionMismatch);
        }
        Ok(Self { data, nrows, ncols })
    }

    /// Returns the number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns `(nrows, ncols)`.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Returns total number of stored entries (`nrows * ncols`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the matrix has zero entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the underlying contiguous row-major slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns the underlying mutable contiguous row-major slice.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consumes the matrix and returns the underlying row-major `Vec<T>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Returns a reference to entry `(r, c)` if in bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> Option<&T> {
        if r < self.nrows && c < self.ncols {
            self.data.get(mat_idx(r, c, self.ncols))
        } else {
            None
        }
    }

    /// Returns a mutable reference to entry `(r, c)` if in bounds.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, r: usize, c: usize) -> Option<&mut T> {
        if r < self.nrows && c < self.ncols {
            self.data.get_mut(mat_idx(r, c, self.ncols))
        } else {
            None
        }
    }

    /// Returns row `r` as a contiguous slice.
    #[inline]
    #[must_use]
    pub fn row_slice(&self, r: usize) -> Option<&[T]> {
        if r < self.nrows {
            let start = mat_idx(r, 0, self.ncols);
            Some(&self.data[start..start + self.ncols])
        } else {
            None
        }
    }

    /// Returns mutable row `r` as a contiguous slice.
    #[inline]
    #[must_use]
    pub fn row_slice_mut(&mut self, r: usize) -> Option<&mut [T]> {
        if r < self.nrows {
            let start = mat_idx(r, 0, self.ncols);
            Some(&mut self.data[start..start + self.ncols])
        } else {
            None
        }
    }

    /// Returns row `r` as a contiguous slice (empty if out of bounds).
    #[inline]
    #[must_use]
    pub fn row(&self, r: usize) -> &[T] {
        debug_assert!(r < self.nrows);
        self.row_slice(r).unwrap_or(&[])
    }

    /// Returns column `c` as a [`DenseVector`] (clamped if out of bounds, or empty when `ncols == 0`).
    #[inline]
    #[must_use]
    pub fn column(&self, c: usize) -> DenseVector<T>
    where
        T: Clone,
    {
        if self.ncols == 0 {
            return DenseVector::from_vec(Vec::new());
        }
        self.column_vec(c.min(self.ncols - 1))
    }

    /// Returns an iterator over all entries in row-major order.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Returns a mutable iterator over all entries in row-major order.
    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// Constructs an `nrows x ncols` matrix by evaluating `f(r, c)` in row-major order.
    #[inline]
    #[must_use]
    pub fn from_fn<F: FnMut(usize, usize) -> T>(nrows: usize, ncols: usize, mut f: F) -> Self {
        let mut data = Vec::with_capacity(nrows.saturating_mul(ncols));
        for r in 0..nrows {
            for c in 0..ncols {
                data.push(f(r, c));
            }
        }
        Self { data, nrows, ncols }
    }

    /// Maps every entry through `f`.
    #[inline]
    #[must_use]
    pub fn map<U, F: FnMut(&T) -> U>(&self, f: F) -> DenseMatrix<U> {
        DenseMatrix {
            data: self.data.iter().map(f).collect(),
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }
}

impl<T: Clone> DenseMatrix<T> {
    /// Constructs an `nrows x ncols` matrix filled with `val`.
    #[inline]
    #[must_use]
    pub fn from_element(nrows: usize, ncols: usize, val: T) -> Self {
        Self {
            data: vec![val; nrows.saturating_mul(ncols)],
            nrows,
            ncols,
        }
    }

    /// Fallibly constructs an `nrows x ncols` matrix from a row-major slice.
    #[inline]
    pub fn try_from_row_slice(
        nrows: usize,
        ncols: usize,
        slice: &[T],
    ) -> Result<Self, LinalgError> {
        if nrows.checked_mul(ncols) != Some(slice.len()) {
            return Err(LinalgError::DimensionMismatch);
        }
        Ok(Self {
            data: slice.to_vec(),
            nrows,
            ncols,
        })
    }

    /// Constructs an `nrows x ncols` matrix from a row-major slice (panics on length mismatch).
    #[inline]
    #[must_use]
    pub fn from_row_slice(nrows: usize, ncols: usize, slice: &[T]) -> Self {
        assert_eq!(
            nrows.checked_mul(ncols),
            Some(slice.len()),
            "DenseMatrix::from_row_slice length mismatch"
        );
        Self {
            data: slice.to_vec(),
            nrows,
            ncols,
        }
    }

    /// Fallibly constructs an `nrows x ncols` matrix from a column-major slice.
    #[inline]
    pub fn try_from_column_slice(
        nrows: usize,
        ncols: usize,
        slice: &[T],
    ) -> Result<Self, LinalgError> {
        if nrows.checked_mul(ncols) != Some(slice.len()) {
            return Err(LinalgError::DimensionMismatch);
        }
        let col_view = crate::MatrixView::try_new(slice, ncols, nrows)?;
        let mut data = Vec::with_capacity(slice.len());
        for r in 0..nrows {
            for c in 0..ncols {
                data.push(col_view[crate::RowCol::new(c, r)].clone());
            }
        }
        Ok(Self { data, nrows, ncols })
    }

    /// Constructs an `nrows x ncols` matrix from a column-major slice (panics on length mismatch).
    #[inline]
    #[must_use]
    pub fn from_column_slice(nrows: usize, ncols: usize, slice: &[T]) -> Self {
        assert_eq!(
            nrows.checked_mul(ncols),
            Some(slice.len()),
            "DenseMatrix::from_column_slice length mismatch"
        );
        let col_view = crate::MatrixView::new(slice, ncols, nrows);
        let mut data = Vec::with_capacity(slice.len());
        for r in 0..nrows {
            for c in 0..ncols {
                data.push(col_view[crate::RowCol::new(c, r)].clone());
            }
        }
        Self { data, nrows, ncols }
    }

    /// Extracts column `c` as a [`DenseVector`].
    #[inline]
    #[must_use]
    pub fn column_vec(&self, c: usize) -> DenseVector<T> {
        assert!(c < self.ncols, "DenseMatrix::column_vec out of bounds");
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            out.push(self.data[mat_idx(r, c, self.ncols)].clone());
        }
        DenseVector::from_vec(out)
    }

    /// Extracts row `r` as a [`DenseVector`].
    #[inline]
    #[must_use]
    pub fn row_vec(&self, r: usize) -> DenseVector<T> {
        assert!(r < self.nrows, "DenseMatrix::row_vec out of bounds");
        let start = mat_idx(r, 0, self.ncols);
        DenseVector::from_slice(&self.data[start..start + self.ncols])
    }

    /// Extracts the main diagonal as a [`DenseVector`].
    #[inline]
    #[must_use]
    pub fn diagonal(&self) -> DenseVector<T> {
        let d = self.nrows.min(self.ncols);
        let mut out = Vec::with_capacity(d);
        for i in 0..d {
            out.push(self.data[mat_idx(i, i, self.ncols)].clone());
        }
        DenseVector::from_vec(out)
    }

    /// Returns the transpose $A^T$ of shape `ncols x nrows`.
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut data = Vec::with_capacity(self.data.len());
        for c in 0..self.ncols {
            for r in 0..self.nrows {
                data.push(self.data[mat_idx(r, c, self.ncols)].clone());
            }
        }
        Self {
            data,
            nrows: self.ncols,
            ncols: self.nrows,
        }
    }
}

impl<T: bytemuck::Pod> DenseMatrix<T> {
    /// Views the contiguous row-major buffer as raw bytes via `bytemuck`.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.data)
    }

    /// Views the contiguous row-major buffer as mutable raw bytes via `bytemuck`.
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(&mut self.data)
    }
}

impl<T: Ring + Copy> DenseMatrix<T> {
    /// Constructs an `nrows x ncols` zero matrix.
    #[inline]
    #[must_use]
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            data: vec![T::zero(); nrows.saturating_mul(ncols)],
            nrows,
            ncols,
        }
    }

    /// Constructs an `nrows x ncols` identity matrix ($1$ on main diagonal, $0$ elsewhere).
    #[inline]
    #[must_use]
    pub fn identity(nrows: usize, ncols: usize) -> Self {
        let mut out = Self::zeros(nrows, ncols);
        let d = nrows.min(ncols);
        for i in 0..d {
            out.data[mat_idx(i, i, ncols)] = T::one();
        }
        out
    }

    /// Constructs a square diagonal matrix from `diag`.
    #[inline]
    #[must_use]
    pub fn from_diagonal(diag: &DenseVector<T>) -> Self {
        Self::from_diagonal_slice(diag.as_slice())
    }

    /// Constructs a square diagonal matrix from `diag`.
    #[inline]
    #[must_use]
    pub fn from_diagonal_slice(diag: &[T]) -> Self {
        let n = diag.len();
        let mut out = Self::zeros(n, n);
        for (i, &v) in diag.iter().enumerate() {
            out.data[mat_idx(i, i, n)] = v;
        }
        out
    }

    /// Returns the trace $\sum_i A_{ii}$.
    #[inline]
    #[must_use]
    pub fn trace(&self) -> T {
        let d = self.nrows.min(self.ncols);
        let mut acc = T::zero();
        for i in 0..d {
            acc += self.data[mat_idx(i, i, self.ncols)];
        }
        acc
    }

    /// Squared Frobenius norm $\|A\|_F^2 = \sum_{i,j} A_{ij}^2$.
    #[inline]
    #[must_use]
    pub fn norm_squared(&self) -> T {
        let mut acc = T::zero();
        for &v in &self.data {
            acc += v * v;
        }
        acc
    }

    /// Scales every entry by `s`.
    #[inline]
    #[must_use]
    pub fn scale(&self, s: T) -> Self {
        Self {
            data: self.data.iter().map(|&v| v * s).collect(),
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }

    /// Component-wise (Hadamard) product.
    #[inline]
    #[must_use]
    pub fn component_mul(&self, rhs: &Self) -> Self {
        assert_eq!(
            self.shape(),
            rhs.shape(),
            "DenseMatrix::component_mul shape mismatch"
        );
        Self {
            data: self
                .data
                .iter()
                .zip(&rhs.data)
                .map(|(&a, &b)| a * b)
                .collect(),
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }
}

impl<T: ComplexField + Copy> DenseMatrix<T> {
    /// Frobenius norm $\|A\|_F$.
    #[inline]
    #[must_use]
    pub fn norm(&self) -> T::Real {
        let mut sum = T::Real::zero();
        for &v in &self.data {
            sum += v.norm_sqr();
        }
        sum.sqrt()
    }
}

impl<T> Index<(usize, usize)> for DenseMatrix<T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        assert!(
            r < self.nrows && c < self.ncols,
            "DenseMatrix index ({r}, {c}) out of bounds for shape ({}, {})",
            self.nrows,
            self.ncols
        );
        &self.data[mat_idx(r, c, self.ncols)]
    }
}

impl<T> IndexMut<(usize, usize)> for DenseMatrix<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        assert!(
            r < self.nrows && c < self.ncols,
            "DenseMatrix index ({r}, {c}) out of bounds for shape ({}, {})",
            self.nrows,
            self.ncols
        );
        &mut self.data[mat_idx(r, c, self.ncols)]
    }
}

impl<T> Index<usize> for DenseMatrix<T> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.data[idx]
    }
}

impl<T> IndexMut<usize> for DenseMatrix<T> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        &mut self.data[idx]
    }
}
