#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Zero-copy Compressed Sparse Row ([`CsrMatrixView`]) matrix views and sparse matrix-vector products.

use crate::scalar::Scalar;
use crate::types::{LinalgError, check_all_finite};
use math_scalars::{CompensatedDot, CsrError, validate_csr_slices};

/// Immutable `#![no_std]` Compressed Sparse Row (CSR) matrix view over caller slices.
#[derive(Copy, Clone, Debug)]
pub struct CsrMatrixView<'a, T> {
    nrows: usize,
    ncols: usize,
    row_ptr: &'a [usize],
    col_ind: &'a [usize],
    values: &'a [T],
}

impl<'a, T: Scalar> CsrMatrixView<'a, T> {
    /// Constructs and validates a CSR sparse matrix view of shape `nrows x ncols`.
    pub fn new(
        nrows: usize,
        ncols: usize,
        row_ptr: &'a [usize],
        col_ind: &'a [usize],
        values: &'a [T],
    ) -> Result<Self, LinalgError> {
        validate_csr_slices(nrows, ncols, row_ptr, col_ind, values).map_err(|err| match err {
            CsrError::DimensionMismatch => LinalgError::DimensionMismatch,
            CsrError::NonFiniteValue => LinalgError::InvalidInput,
            CsrError::InvalidRowPtr | CsrError::ColumnOutOfBounds { .. } => {
                LinalgError::InvalidInput
            }
        })?;
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_ind,
            values,
        })
    }

    /// Number of rows.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored structural non-zeros.
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Row pointer array of length `nrows + 1`.
    #[inline]
    pub const fn row_ptr(&self) -> &'a [usize] {
        self.row_ptr
    }

    /// Column indices of length `nnz`.
    #[inline]
    pub const fn col_ind(&self) -> &'a [usize] {
        self.col_ind
    }

    /// Non-zero scalar values of length `nnz`.
    #[inline]
    pub const fn values(&self) -> &'a [T] {
        self.values
    }

    /// Returns `(col_indices, values)` slices for `row` (`row < self.nrows()`).
    #[inline]
    pub fn row_entries(&self, row: usize) -> (&'a [usize], &'a [T]) {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        (&self.col_ind[start..end], &self.values[start..end])
    }

    /// Computes the sparse matrix-vector product $y = A x$ with zero allocations.
    pub fn spmv(&self, x: &[T], y: &mut [T]) -> Result<(), LinalgError> {
        if x.len() != self.ncols || y.len() != self.nrows {
            return Err(LinalgError::DimensionMismatch);
        }
        check_all_finite(x)?;
        for (r, slot) in y.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let mut dot = CompensatedDot::<T>::new();
            for idx in start..end {
                dot.push(self.values[idx], x[self.col_ind[idx]]);
            }
            *slot = dot.total();
        }
        Ok(())
    }
}
