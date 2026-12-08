// [cite:math_scalars]
//! Validated `serde::Deserialize` implementation for [`DenseMatrix`].

use crate::dense::matrix::DenseMatrix;
use alloc::vec::Vec;
use serde::{Deserialize, Deserializer};

#[derive(Deserialize)]
#[serde(rename = "DenseMatrix")]
struct DenseMatrixRaw<T> {
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for DenseMatrix<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = DenseMatrixRaw::<T>::deserialize(deserializer)?;
        Self::try_from_row_vec(raw.nrows, raw.ncols, raw.data).map_err(|_| {
            serde::de::Error::custom(
                "DenseMatrix deserialization failed: nrows * ncols does not match data.len()",
            )
        })
    }
}
