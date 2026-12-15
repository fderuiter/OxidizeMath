// [cite:math_scalars]
//! `#![no_std]` typed 2D coordinates ([`RowCol`], [`GridXY`]) and zero-copy slice views
//! ([`MatrixView`], [`MatrixViewMut`], [`Grid2DView`], [`Grid2DViewMut`]).

mod grid;

pub use grid::{Grid2DView, Grid2DViewMut, GridXY};

use crate::linalg_error::{LinalgError, mat_idx};
use core::ops::{Index, IndexMut};

/// Typed `(row, col)` matrix coordinate for row-major 2D buffers (`row * ncols + col`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RowCol {
    /// Zero-based row index.
    pub row: usize,
    /// Zero-based column index.
    pub col: usize,
}

impl RowCol {
    /// Constructs a [`RowCol`] coordinate from `(row, col)`.
    #[inline(always)]
    #[must_use]
    pub const fn new(row: usize, col: usize) -> Self {
        Self { row, col }
    }

    /// Returns the transposed coordinate `(col, row)`.
    #[inline(always)]
    #[must_use]
    pub const fn transpose(self) -> Self {
        Self {
            row: self.col,
            col: self.row,
        }
    }

    /// Computes the row-major flat offset `self.row * ncols + self.col`.
    #[inline(always)]
    #[must_use]
    pub const fn flat_index(self, ncols: usize) -> usize {
        mat_idx(self.row, self.col, ncols)
    }
}

/// Zero-copy `#![no_std]` immutable row-major matrix view indexed by [`RowCol`].
#[derive(Debug, PartialEq, Eq)]
pub struct MatrixView<'a, T> {
    data: &'a [T],
    nrows: usize,
    ncols: usize,
}

impl<T> Copy for MatrixView<'_, T> {}

impl<T> Clone for MatrixView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> MatrixView<'a, T> {
    /// Fallibly wraps `data` as an `nrows x ncols` row-major matrix view.
    #[inline]
    pub fn try_new(data: &'a [T], nrows: usize, ncols: usize) -> Result<Self, LinalgError> {
        if nrows.checked_mul(ncols) != Some(data.len()) {
            return Err(LinalgError::DimensionMismatch);
        }
        Ok(Self { data, nrows, ncols })
    }

    /// Wraps `data` as an `nrows x ncols` row-major matrix view.
    ///
    /// # Panics
    /// Panics if `nrows.checked_mul(ncols) != Some(data.len())`.
    #[inline]
    #[must_use]
    pub fn new(data: &'a [T], nrows: usize, ncols: usize) -> Self {
        assert_eq!(
            nrows.checked_mul(ncols),
            Some(data.len()),
            "MatrixView::new dimension mismatch"
        );
        Self { data, nrows, ncols }
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the underlying flat row-major slice.
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &'a [T] {
        self.data
    }

    /// Bounds-checked element lookup at `idx`.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: RowCol) -> Option<&'a T> {
        if idx.row < self.nrows && idx.col < self.ncols {
            self.data.get(idx.flat_index(self.ncols))
        } else {
            None
        }
    }

    /// Returns row `row` as a contiguous slice if `row < self.nrows()`.
    #[inline]
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&'a [T]> {
        if row < self.nrows {
            let start = row * self.ncols;
            self.data.get(start..start + self.ncols)
        } else {
            None
        }
    }
}

impl<T> Index<RowCol> for MatrixView<'_, T> {
    type Output = T;

    #[inline(always)]
    fn index(&self, idx: RowCol) -> &Self::Output {
        assert!(
            idx.row < self.nrows && idx.col < self.ncols,
            "MatrixView index ({}, {}) out of bounds for {}x{}",
            idx.row,
            idx.col,
            self.nrows,
            self.ncols
        );
        &self.data[idx.flat_index(self.ncols)]
    }
}

/// Zero-copy `#![no_std]` mutable row-major matrix view indexed by [`RowCol`].
#[derive(Debug, PartialEq, Eq)]
pub struct MatrixViewMut<'a, T> {
    data: &'a mut [T],
    nrows: usize,
    ncols: usize,
}

impl<'a, T> MatrixViewMut<'a, T> {
    /// Fallibly wraps `data` as an `nrows x ncols` mutable row-major matrix view.
    #[inline]
    pub fn try_new(data: &'a mut [T], nrows: usize, ncols: usize) -> Result<Self, LinalgError> {
        if nrows.checked_mul(ncols) != Some(data.len()) {
            return Err(LinalgError::DimensionMismatch);
        }
        Ok(Self { data, nrows, ncols })
    }

    /// Wraps `data` as an `nrows x ncols` mutable row-major matrix view.
    ///
    /// # Panics
    /// Panics if `nrows.checked_mul(ncols) != Some(data.len())`.
    #[inline]
    #[must_use]
    pub fn new(data: &'a mut [T], nrows: usize, ncols: usize) -> Self {
        assert_eq!(
            nrows.checked_mul(ncols),
            Some(data.len()),
            "MatrixViewMut::new dimension mismatch"
        );
        Self { data, nrows, ncols }
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Reborrows as an immutable [`MatrixView`].
    #[inline]
    #[must_use]
    pub const fn as_view(&self) -> MatrixView<'_, T> {
        MatrixView {
            data: self.data,
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }

    /// Returns the underlying immutable flat row-major slice.
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Returns the underlying mutable flat row-major slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    /// Bounds-checked immutable element lookup at `idx`.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: RowCol) -> Option<&T> {
        if idx.row < self.nrows && idx.col < self.ncols {
            self.data.get(idx.flat_index(self.ncols))
        } else {
            None
        }
    }

    /// Bounds-checked mutable element lookup at `idx`.
    #[inline]
    pub fn get_mut(&mut self, idx: RowCol) -> Option<&mut T> {
        if idx.row < self.nrows && idx.col < self.ncols {
            let flat = idx.flat_index(self.ncols);
            self.data.get_mut(flat)
        } else {
            None
        }
    }

    /// Returns immutable row `row` if `row < self.nrows()`.
    #[inline]
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&[T]> {
        if row < self.nrows {
            let start = row * self.ncols;
            self.data.get(start..start + self.ncols)
        } else {
            None
        }
    }

    /// Returns mutable row `row` if `row < self.nrows()`.
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> Option<&mut [T]> {
        if row < self.nrows {
            let start = row * self.ncols;
            self.data.get_mut(start..start + self.ncols)
        } else {
            None
        }
    }

    /// Fallibly swaps the entries at `a` and `b`, returning `Err(LinalgError::DimensionMismatch)`
    /// if either coordinate is out of bounds.
    #[inline]
    pub fn try_swap(&mut self, a: RowCol, b: RowCol) -> Result<(), LinalgError> {
        if a.row < self.nrows && a.col < self.ncols && b.row < self.nrows && b.col < self.ncols {
            self.data
                .swap(a.flat_index(self.ncols), b.flat_index(self.ncols));
            Ok(())
        } else {
            Err(LinalgError::DimensionMismatch)
        }
    }

    /// Swaps the entries at `a` and `b`.
    #[inline]
    pub fn swap(&mut self, a: RowCol, b: RowCol) {
        assert!(
            a.row < self.nrows && a.col < self.ncols && b.row < self.nrows && b.col < self.ncols,
            "MatrixViewMut::swap index out of bounds"
        );
        self.data
            .swap(a.flat_index(self.ncols), b.flat_index(self.ncols));
    }
}

impl<T> Index<RowCol> for MatrixViewMut<'_, T> {
    type Output = T;

    #[inline(always)]
    fn index(&self, idx: RowCol) -> &Self::Output {
        assert!(
            idx.row < self.nrows && idx.col < self.ncols,
            "MatrixViewMut index ({}, {}) out of bounds for {}x{}",
            idx.row,
            idx.col,
            self.nrows,
            self.ncols
        );
        &self.data[idx.flat_index(self.ncols)]
    }
}

impl<T> IndexMut<RowCol> for MatrixViewMut<'_, T> {
    #[inline(always)]
    fn index_mut(&mut self, idx: RowCol) -> &mut Self::Output {
        assert!(
            idx.row < self.nrows && idx.col < self.ncols,
            "MatrixViewMut index ({}, {}) out of bounds for {}x{}",
            idx.row,
            idx.col,
            self.nrows,
            self.ncols
        );
        &mut self.data[idx.flat_index(self.ncols)]
    }
}
