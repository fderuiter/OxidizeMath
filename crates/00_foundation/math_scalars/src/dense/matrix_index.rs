// [cite:math_scalars]
//! Indexing implementations for [`DenseMatrix`].

use super::DenseMatrix;
use crate::linalg_error::mat_idx;
use core::ops::{Index, IndexMut};

impl<T> Index<(usize, usize)> for DenseMatrix<T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        assert!(
            r < self.nrows() && c < self.ncols(),
            "DenseMatrix index ({r}, {c}) out of bounds for shape ({}, {})",
            self.nrows(),
            self.ncols()
        );
        &self.as_slice()[mat_idx(r, c, self.ncols())]
    }
}

impl<T> IndexMut<(usize, usize)> for DenseMatrix<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        let (nrows, ncols) = self.shape();
        assert!(
            r < nrows && c < ncols,
            "DenseMatrix index ({r}, {c}) out of bounds for shape ({nrows}, {ncols})",
        );
        &mut self.as_mut_slice()[mat_idx(r, c, ncols)]
    }
}

impl<T> Index<usize> for DenseMatrix<T> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.as_slice()[idx]
    }
}

impl<T> IndexMut<usize> for DenseMatrix<T> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        &mut self.as_mut_slice()[idx]
    }
}
