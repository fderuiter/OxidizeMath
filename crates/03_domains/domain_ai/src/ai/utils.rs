// Utility functions and traits for AI modules.
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as RowDVector};

/// An extension trait for `DMatrix` to allow broadcasting addition of a row vector.
pub trait AddRowVector {
    /// Adds a row vector to every row of the matrix.
    #[verified_engine::verified]
    fn add_row_vector_to_all_rows(&mut self, row_vector: &RowDVector<f64>);
}

impl AddRowVector for DMatrix<f64> {
    #[verified_engine::verified]
    fn add_row_vector_to_all_rows(&mut self, row_vector: &RowDVector<f64>) {
        assert_eq!(
            self.ncols(),
            row_vector.len(),
            "Matrix columns must match row vector length for broadcasting."
        );
        for r in 0..self.nrows() {
            if let Some(row) = self.row_slice_mut(r) {
                for (dst, &src) in row.iter_mut().zip(row_vector.as_slice().iter()) {
                    *dst += src;
                }
            }
        }
    }
}
