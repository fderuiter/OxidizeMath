// [cite:math_scalars]
//! `#![no_std]` zero-copy CSR structure and weighted slice views ([`CsrStructureView`], [`CsrView`]).

use crate::csr::{CsrError, validate_csr_slices, validate_csr_structure};
use crate::traits::RealField;
use core::ops::Range;

/// Zero-copy `#![no_std]` unweighted Compressed Sparse Row (CSR) structure view over caller slices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CsrStructureView<'a> {
    nrows: usize,
    ncols: usize,
    row_ptr: &'a [usize],
    col_ind: &'a [usize],
}

impl<'a> CsrStructureView<'a> {
    /// Constructs and validates an unweighted CSR structure view of shape `nrows x ncols`.
    #[inline]
    pub fn try_new(
        nrows: usize,
        ncols: usize,
        row_ptr: &'a [usize],
        col_ind: &'a [usize],
    ) -> Result<Self, CsrError> {
        validate_csr_structure(nrows, ncols, row_ptr, col_ind)?;
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_ind,
        })
    }

    /// Wraps pre-validated CSR structure slices without re-scanning all indices.
    #[inline]
    #[must_use]
    pub fn from_validated(
        nrows: usize,
        ncols: usize,
        row_ptr: &'a [usize],
        col_ind: &'a [usize],
    ) -> Self {
        debug_assert!(validate_csr_structure(nrows, ncols, row_ptr, col_ind).is_ok());
        Self {
            nrows,
            ncols,
            row_ptr,
            col_ind,
        }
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

    /// Number of stored structural non-zeros.
    #[inline]
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.col_ind.len()
    }

    /// Row pointer slice of length `nrows + 1`.
    #[inline]
    #[must_use]
    pub const fn row_ptr(&self) -> &'a [usize] {
        self.row_ptr
    }

    /// Column index slice of length `nnz`.
    #[inline]
    #[must_use]
    pub const fn col_ind(&self) -> &'a [usize] {
        self.col_ind
    }

    /// Returns the half-open index range `row_ptr[row]..row_ptr[row + 1]` for `row < self.nrows()`.
    #[inline]
    #[must_use]
    pub fn row_range(&self, row: usize) -> Range<usize> {
        self.row_ptr[row]..self.row_ptr[row + 1]
    }

    /// Returns the column indices slice for `row` (`row < self.nrows()`).
    #[inline]
    #[must_use]
    pub fn row_cols(&self, row: usize) -> &'a [usize] {
        let range = self.row_range(row);
        &self.col_ind[range]
    }
}

/// Zero-copy `#![no_std]` weighted Compressed Sparse Row (CSR) view over caller slices.
#[derive(Debug, PartialEq)]
pub struct CsrView<'a, T> {
    structure: CsrStructureView<'a>,
    values: &'a [T],
}

impl<T> Copy for CsrView<'_, T> {}

impl<T> Clone for CsrView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: RealField> CsrView<'a, T> {
    /// Constructs and validates a weighted CSR view of shape `nrows x ncols` with finite values.
    #[inline]
    pub fn try_new(
        nrows: usize,
        ncols: usize,
        row_ptr: &'a [usize],
        col_ind: &'a [usize],
        values: &'a [T],
    ) -> Result<Self, CsrError> {
        validate_csr_slices(nrows, ncols, row_ptr, col_ind, values)?;
        Ok(Self {
            structure: CsrStructureView {
                nrows,
                ncols,
                row_ptr,
                col_ind,
            },
            values,
        })
    }
}

impl<'a, T> CsrView<'a, T> {
    /// Constructs a weighted CSR view validating structure and slice lengths for arbitrary `T`.
    #[inline]
    pub fn try_new_structural(
        nrows: usize,
        ncols: usize,
        row_ptr: &'a [usize],
        col_ind: &'a [usize],
        values: &'a [T],
    ) -> Result<Self, CsrError> {
        if col_ind.len() != values.len() {
            return Err(CsrError::DimensionMismatch);
        }
        let structure = CsrStructureView::try_new(nrows, ncols, row_ptr, col_ind)?;
        Ok(Self { structure, values })
    }

    /// Wraps pre-validated CSR slices without re-scanning all indices.
    #[inline]
    #[must_use]
    pub fn from_validated(
        nrows: usize,
        ncols: usize,
        row_ptr: &'a [usize],
        col_ind: &'a [usize],
        values: &'a [T],
    ) -> Self {
        debug_assert_eq!(col_ind.len(), values.len());
        Self {
            structure: CsrStructureView::from_validated(nrows, ncols, row_ptr, col_ind),
            values,
        }
    }

    /// Returns the unweighted [`CsrStructureView`].
    #[inline]
    #[must_use]
    pub const fn structure(&self) -> CsrStructureView<'a> {
        self.structure
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.structure.nrows
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.structure.ncols
    }

    /// Number of stored structural non-zeros.
    #[inline]
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Row pointer slice of length `nrows + 1`.
    #[inline]
    #[must_use]
    pub const fn row_ptr(&self) -> &'a [usize] {
        self.structure.row_ptr
    }

    /// Column index slice of length `nnz`.
    #[inline]
    #[must_use]
    pub const fn col_ind(&self) -> &'a [usize] {
        self.structure.col_ind
    }

    /// Entry values slice of length `nnz`.
    #[inline]
    #[must_use]
    pub const fn values(&self) -> &'a [T] {
        self.values
    }

    /// Returns `(col_indices, values)` slices for `row` (`row < self.nrows()`).
    #[inline]
    #[must_use]
    pub fn row_entries(&self, row: usize) -> (&'a [usize], &'a [T]) {
        let range = self.structure.row_range(row);
        (&self.structure.col_ind[range.clone()], &self.values[range])
    }

    /// Returns the column indices slice for `row` (`row < self.nrows()`).
    #[inline]
    #[must_use]
    pub fn row_cols(&self, row: usize) -> &'a [usize] {
        self.structure.row_cols(row)
    }

    /// Returns the entry values slice for `row` (`row < self.nrows()`).
    #[inline]
    #[must_use]
    pub fn row_values(&self, row: usize) -> &'a [T] {
        let range = self.structure.row_range(row);
        &self.values[range]
    }
}
