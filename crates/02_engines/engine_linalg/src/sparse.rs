#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Zero-copy Compressed Sparse Row ([`CsrMatrixView`]) matrix views and sparse matrix-vector products.

use crate::scalar::Scalar;
use crate::types::{LinalgError, check_all_finite};
use math_scalars::{CompensatedDot, CsrError, CsrView};

/// Immutable `#![no_std]` Compressed Sparse Row (CSR) matrix view over caller slices.
#[derive(Copy, Clone, Debug)]
pub struct CsrMatrixView<'a, T> {
    inner: CsrView<'a, T>,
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
        let inner =
            CsrView::try_new(nrows, ncols, row_ptr, col_ind, values).map_err(|err| match err {
                CsrError::DimensionMismatch => LinalgError::DimensionMismatch,
                CsrError::NonFiniteValue
                | CsrError::InvalidRowPtr
                | CsrError::ColumnOutOfBounds { .. } => LinalgError::InvalidInput,
            })?;
        Ok(Self { inner })
    }

    /// Number of rows.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    /// Number of columns.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    /// Number of stored structural non-zeros.
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// Row pointer array of length `nrows + 1`.
    #[inline]
    pub const fn row_ptr(&self) -> &'a [usize] {
        self.inner.row_ptr()
    }

    /// Column indices of length `nnz`.
    #[inline]
    pub const fn col_ind(&self) -> &'a [usize] {
        self.inner.col_ind()
    }

    /// Non-zero scalar values of length `nnz`.
    #[inline]
    pub const fn values(&self) -> &'a [T] {
        self.inner.values()
    }

    /// Returns `(col_indices, values)` slices for `row` (`row < self.nrows()`).
    #[inline]
    pub fn row_entries(&self, row: usize) -> (&'a [usize], &'a [T]) {
        self.inner.row_entries(row)
    }

    /// Computes the sparse matrix-vector product $y = A x$ with zero allocations.
    pub fn spmv(&self, x: &[T], y: &mut [T]) -> Result<(), LinalgError> {
        if x.len() != self.inner.ncols() || y.len() != self.inner.nrows() {
            return Err(LinalgError::DimensionMismatch);
        }
        check_all_finite(x)?;
        for (r, slot) in y.iter_mut().enumerate() {
            let (cols, vals) = self.inner.row_entries(r);
            let mut dot = CompensatedDot::<T>::new();
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                dot.push(val, x[col]);
            }
            *slot = dot.total();
        }
        Ok(())
    }
}
