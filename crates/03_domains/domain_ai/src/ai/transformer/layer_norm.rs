use crate::ai::transformer::traits::NormalizationLayer;
use crate::error::AIError;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as RowDVector};
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;

/// Layer Normalization (Ba, Kiros, and Hinton, 2016) using population variance.
pub struct LayerNorm {
    /// Small constant for numerical stability.
    epsilon: f64,
    /// Learnable scale parameter.
    gamma: RowDVector<f64>,
    /// Learnable shift parameter.
    beta: RowDVector<f64>,
}

impl LayerNorm {
    /// Creates a new `LayerNorm` instance.
    ///
    /// # Arguments
    ///
    /// * `d_model`: The dimension of the model.
    ///
    /// # Returns
    ///
    /// A new `LayerNorm` instance.
    #[verified_engine::verified]
    pub fn new(d_model: usize) -> Self {
        Self {
            epsilon: math_commons::registry::TOLERANCE_FAST,
            gamma: RowDVector::from_element(d_model, 1.0),
            beta: RowDVector::from_element(d_model, 0.0),
        }
    }

    /// Fallibly constructs a `LayerNorm` layer from explicit `epsilon`, `gamma`, and `beta` parameters.
    #[verified_engine::verified]
    pub fn try_from_params(
        epsilon: f64,
        gamma: RowDVector<f64>,
        beta: RowDVector<f64>,
    ) -> Result<Self, AIError> {
        if !(epsilon.is_finite() && epsilon > 0.0) {
            return Err(AIError::InvalidParameter {
                name: "epsilon".to_string(),
                value: epsilon,
            });
        }
        if gamma.len() != beta.len() {
            return Err(MathError::DimensionMismatch {
                expected: Dimension(gamma.len()),
                actual: Dimension(beta.len()),
            }
            .into());
        }
        Ok(Self {
            epsilon,
            gamma,
            beta,
        })
    }

    /// Constructs a `LayerNorm` layer from explicit `epsilon`, `gamma`, and `beta` parameters.
    #[must_use]
    #[verified_engine::verified]
    pub fn from_params(epsilon: f64, gamma: RowDVector<f64>, beta: RowDVector<f64>) -> Self {
        Self {
            epsilon,
            gamma,
            beta,
        }
    }

    /// Numerical stability damping constant $\epsilon$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Learnable per-feature scale vector $\boldsymbol{\gamma}$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn gamma(&self) -> &RowDVector<f64> {
        &self.gamma
    }

    /// Learnable per-feature shift vector $\boldsymbol{\beta}$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn beta(&self) -> &RowDVector<f64> {
        &self.beta
    }

    /// Fallibly applies layer normalization using population variance per Ba, Kiros, and Hinton (2016).
    ///
    /// Returns an [`AIError`] if `x.ncols()` does not match `self.gamma.len()` or if `gamma` and
    /// `beta` have mismatched lengths.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_forward(&self, x: &DMatrix<f64>) -> Result<DMatrix<f64>, AIError> {
        let d_model = self.gamma.len();
        if self.beta.len() != d_model {
            return Err(MathError::DimensionMismatch {
                expected: Dimension(d_model),
                actual: Dimension(self.beta.len()),
            }
            .into());
        }
        if x.ncols() != d_model {
            return Err(MathError::DimensionMismatch {
                expected: Dimension(d_model),
                actual: Dimension(x.ncols()),
            }
            .into());
        }
        if x.nrows() == 0 || d_model == 0 {
            return Ok(DMatrix::zeros(x.nrows(), x.ncols()));
        }

        let mut output = DMatrix::zeros(x.nrows(), d_model);
        for r in 0..x.nrows() {
            let row = x.row(r);
            let inv_d = 1.0 / d_model as f64;
            let mean = row.iter().copied().sum::<f64>() * inv_d;
            let variance = row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                * inv_d;
            let inv_std = 1.0 / (variance + self.epsilon).sqrt();

            for c in 0..d_model {
                output[(r, c)] = (x[(r, c)] - mean) * inv_std * self.gamma[c] + self.beta[c];
            }
        }
        Ok(output)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn forward_inner(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        if x.nrows() == 0 || x.ncols() == 0 {
            return DMatrix::zeros(x.nrows(), x.ncols());
        }
        self.try_forward(x)
            .expect("LayerNorm input column count must match d_model")
    }

    /// Applies layer normalization to the input.
    #[verified_engine::verified]
    pub fn forward_impl(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        self.forward_inner(x)
    }

    /// Applies layer normalization to the input.
    #[verified_engine::verified]
    pub fn forward(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        self.forward_inner(x)
    }
}

impl NormalizationLayer for LayerNorm {
    #[verified_engine::verified]
    fn forward(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        self.forward_inner(x)
    }
}

/// Root Mean Square Layer Normalization (Zhang and Sennrich, 2019).
///
/// Normalizes each token row by its root mean square without mean centering:
/// $$\mathrm{RMSNorm}(\mathbf{x})_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \gamma_i$$
#[derive(Clone, Debug)]
pub struct RMSNorm {
    epsilon: f64,
    gamma: RowDVector<f64>,
}

impl RMSNorm {
    /// Creates a new `RMSNorm` layer with unit scale vector $\boldsymbol{\gamma} = \mathbf{1}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn new(d_model: usize) -> Self {
        Self {
            epsilon: math_commons::registry::TOLERANCE_FAST,
            gamma: RowDVector::from_element(d_model, 1.0),
        }
    }

    /// Fallibly constructs an `RMSNorm` layer from explicit `epsilon` and `gamma` parameters.
    #[verified_engine::verified]
    pub fn try_from_params(epsilon: f64, gamma: RowDVector<f64>) -> Result<Self, AIError> {
        if !(epsilon.is_finite() && epsilon > 0.0) {
            return Err(AIError::InvalidParameter {
                name: "epsilon".to_string(),
                value: epsilon,
            });
        }
        Ok(Self { epsilon, gamma })
    }

    /// Numerical stability damping constant $\epsilon$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Learnable per-feature scale vector $\boldsymbol{\gamma}$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn gamma(&self) -> &RowDVector<f64> {
        &self.gamma
    }

    /// Fallibly applies RMS normalization row-wise, returning an [`AIError`] on column mismatch.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_forward(&self, x: &DMatrix<f64>) -> Result<DMatrix<f64>, AIError> {
        let d_model = self.gamma.len();
        if x.ncols() != d_model {
            return Err(MathError::DimensionMismatch {
                expected: Dimension(d_model),
                actual: Dimension(x.ncols()),
            }
            .into());
        }
        if x.nrows() == 0 || d_model == 0 {
            return Ok(DMatrix::zeros(x.nrows(), x.ncols()));
        }

        let mut output = DMatrix::zeros(x.nrows(), d_model);
        let inv_d = 1.0 / (d_model as f64);
        for r in 0..x.nrows() {
            let mut sum_sq = 0.0;
            for c in 0..d_model {
                let v = x[(r, c)];
                sum_sq += v * v;
            }
            let inv_rms = 1.0 / (sum_sq * inv_d + self.epsilon).sqrt();
            for c in 0..d_model {
                output[(r, c)] = x[(r, c)] * inv_rms * self.gamma[c];
            }
        }
        Ok(output)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn forward_inner(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        if x.nrows() == 0 || x.ncols() == 0 {
            return DMatrix::zeros(x.nrows(), x.ncols());
        }
        self.try_forward(x)
            .expect("RMSNorm input column count must match d_model")
    }

    /// Applies RMS normalization to the input.
    #[verified_engine::verified]
    pub fn forward(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        self.forward_inner(x)
    }
}

impl NormalizationLayer for RMSNorm {
    #[verified_engine::verified]
    fn forward(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        self.forward_inner(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn slice_mean(s: &[f64]) -> f64 {
        s.iter().copied().sum::<f64>() / s.len() as f64
    }

    fn slice_variance(s: &[f64]) -> f64 {
        let m = slice_mean(s);
        s.iter().map(|&v| (v - m) * (v - m)).sum::<f64>() / s.len() as f64
    }

    #[test]
    #[verified_engine::verified]
    fn test_layer_norm() {
        let d_model = 4;
        let layer_norm = LayerNorm::new(d_model);
        let mut input = DMatrix::from_row_slice(1, 4, &[1.0, 2.0, 3.0, 4.0]);
        for x in input.iter_mut() {
            *x *= 10.0; // Scale up to make mean/variance more meaningful
        }

        let output = layer_norm.forward(&input);

        // After normalization (before gamma/beta), mean should be ~0 and std dev ~1.
        // Since gamma=1 and beta=0 by default, the output should be normalized.
        let output_row = output.row(0);
        assert_relative_eq!(
            slice_mean(output_row),
            0.0,
            epsilon = math_commons::registry::TOLERANCE_FAST
        );
        assert_relative_eq!(
            slice_variance(output_row).sqrt(),
            1.0,
            epsilon = math_commons::registry::TOLERANCE_FAST
        );
    }

    #[test]
    #[verified_engine::verified]
    fn test_layer_norm_empty() {
        let layer_norm = LayerNorm::new(4);

        let empty_rows = DMatrix::<f64>::zeros(0, 4);
        let out_empty_rows = layer_norm.forward(&empty_rows);
        assert_eq!(out_empty_rows.nrows(), 0);
        assert_eq!(out_empty_rows.ncols(), 4);

        let empty_cols = DMatrix::<f64>::zeros(3, 0);
        let out_empty_cols = layer_norm.forward(&empty_cols);
        assert_eq!(out_empty_cols.nrows(), 3);
        assert_eq!(out_empty_cols.ncols(), 0);

        let empty_both = DMatrix::<f64>::zeros(0, 0);
        let out_empty_both = layer_norm.forward(&empty_both);
        assert_eq!(out_empty_both.nrows(), 0);
        assert_eq!(out_empty_both.ncols(), 0);
    }

    #[test]
    #[verified_engine::verified]
    fn test_layer_norm_multi_row() {
        let d_model = 3;
        let layer_norm = LayerNorm::new(d_model);
        let input = DMatrix::from_row_slice(2, 3, &[1.0, 5.0, 9.0, -2.0, 0.0, 2.0]);

        let output = layer_norm.forward(&input);
        assert_eq!(output.nrows(), 2);
        assert_eq!(output.ncols(), 3);

        for r in 0..2 {
            let row = output.row(r);
            assert_relative_eq!(
                slice_mean(row),
                0.0,
                epsilon = math_commons::registry::TOLERANCE_FAST
            );
            assert_relative_eq!(
                slice_variance(row).sqrt(),
                1.0,
                epsilon = math_commons::registry::TOLERANCE_FAST
            );
        }
    }

    #[test]
    #[verified_engine::verified]
    fn test_layer_norm_zero_variance_stability() {
        let d_model = 4;
        let layer_norm = LayerNorm::new(d_model);
        // Constant row has 0 variance
        let input = DMatrix::from_row_slice(1, 4, &[7.0, 7.0, 7.0, 7.0]);
        let output = layer_norm.forward(&input);

        // Since x_i - mean = 0, output elements should be 0.0 without NaN
        for c in 0..4 {
            assert_eq!(output[(0, c)], 0.0);
        }
    }

    #[test]
    #[verified_engine::verified]
    fn test_layer_norm_custom_gamma_beta() {
        let ln = LayerNorm {
            epsilon: 1e-5,
            gamma: RowDVector::from_row_slice(&[2.0, 0.5, 3.0]),
            beta: RowDVector::from_row_slice(&[1.0, -1.0, 2.0]),
        };
        let input = DMatrix::from_row_slice(1, 3, &[2.0, 4.0, 6.0]);
        let output = ln.forward(&input);

        let row = input.row(0);
        let mean = slice_mean(row);
        let var = slice_variance(row);
        let inv_std = 1.0 / (var + 1e-5).sqrt();

        let expected_0 = (2.0 - mean) * inv_std * 2.0 + 1.0;
        let expected_1 = (4.0 - mean) * inv_std * 0.5 + (-1.0);
        let expected_2 = (6.0 - mean) * inv_std * 3.0 + 2.0;

        assert_relative_eq!(output[(0, 0)], expected_0, epsilon = 1e-7);
        assert_relative_eq!(output[(0, 1)], expected_1, epsilon = 1e-7);
        assert_relative_eq!(output[(0, 2)], expected_2, epsilon = 1e-7);
    }

    #[test]
    #[verified_engine::verified]
    fn test_layer_norm_rejects_mismatched_columns() {
        let ln = LayerNorm::new(4);
        let wide = DMatrix::from_element(2, 6, 1.0);
        let narrow = DMatrix::from_element(2, 2, 1.0);
        assert!(ln.try_forward(&wide).is_err());
        assert!(ln.try_forward(&narrow).is_err());

        let bad_params = LayerNorm::try_from_params(
            1e-5,
            RowDVector::from_element(4, 1.0),
            RowDVector::from_element(3, 0.0),
        );
        assert!(bad_params.is_err());
    }

    #[test]
    #[verified_engine::verified]
    fn test_rms_norm_values_and_shape_validation() {
        let rms = RMSNorm::try_from_params(1e-8, RowDVector::from_row_slice(&[1.0, 2.0, 0.5]))
            .expect("valid RMSNorm params");
        let x = DMatrix::from_row_slice(1, 3, &[3.0, 4.0, 0.0]);
        let out = rms.try_forward(&x).expect("matching columns");
        let denom = ((9.0 + 16.0) / 3.0 + 1e-8_f64).sqrt();
        assert_relative_eq!(out[(0, 0)], 3.0 / denom, epsilon = 1e-7);
        assert_relative_eq!(out[(0, 1)], (4.0 / denom) * 2.0, epsilon = 1e-7);
        assert_relative_eq!(out[(0, 2)], 0.0, epsilon = 1e-7);

        let mismatch = DMatrix::from_element(1, 4, 1.0);
        assert!(rms.try_forward(&mismatch).is_err());
    }
}
