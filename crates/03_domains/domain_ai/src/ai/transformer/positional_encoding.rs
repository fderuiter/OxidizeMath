// Implementation of Positional Encoding and Rotary Positional Embeddings (RoPE).

use crate::error::AIError;
use engine_linalg::DenseMatrix as DMatrix;
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;

/// Rotary Positional Embedding (`RoPE`; Su et al., 2021).
///
/// Applies position-dependent 2D rotations to consecutive feature pairs $(x_{2i}, x_{2i+1})$:
/// $$\theta_i = \mathrm{pos} \cdot \mathrm{base}^{-2i / d}$$
/// preserving Euclidean row norms while encoding relative token offsets in inner products.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoPE {
    dim: usize,
    base: f64,
}

impl RoPE {
    /// Fallibly constructs a [`RoPE`] encoder for even embedding dimension `dim` and positive finite `base`.
    #[verified_engine::verified]
    pub fn try_new(dim: usize, base: f64) -> Result<Self, AIError> {
        if dim == 0 || !dim.is_multiple_of(2) {
            return Err(AIError::InvalidHeadConfiguration {
                d_model: dim,
                heads: 2,
            });
        }
        if !(base.is_finite() && base > 0.0) {
            return Err(AIError::InvalidParameter {
                name: "base".to_string(),
                value: base,
            });
        }
        Ok(Self { dim, base })
    }

    /// Constructs a [`RoPE`] encoder with the standard base `10_000.0`.
    #[must_use]
    #[verified_engine::verified]
    pub fn new(dim: usize) -> Self {
        Self::try_new(dim, 10_000.0).expect("RoPE dimension must be positive and even")
    }

    /// Configured rotation dimension.
    #[must_use]
    #[verified_engine::verified]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Configured frequency base $\theta_{\text{base}}$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn base(&self) -> f64 {
        self.base
    }

    /// Applies rotary positional rotation to `x` of shape `(seq_len, dim)` starting at `start_pos`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn apply(&self, x: &DMatrix<f64>, start_pos: usize) -> Result<DMatrix<f64>, AIError> {
        if x.ncols() != self.dim {
            return Err(MathError::DimensionMismatch {
                expected: Dimension(self.dim),
                actual: Dimension(x.ncols()),
            }
            .into());
        }
        let mut out = DMatrix::zeros(x.nrows(), self.dim);
        let d_f64 = self.dim as f64;
        for r in 0..x.nrows() {
            let pos = (start_pos + r) as f64;
            for i in 0..(self.dim / 2) {
                let freq = self.base.powf(-(2.0 * (i as f64)) / d_f64);
                let angle = pos * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = x[(r, 2 * i)];
                let x1 = x[(r, 2 * i + 1)];
                out[(r, 2 * i)] = x0 * cos_a - x1 * sin_a;
                out[(r, 2 * i + 1)] = x0 * sin_a + x1 * cos_a;
            }
        }
        Ok(out)
    }
}

/// Generates sinusoidal positional encodings as described in "Attention Is All You Need".
///
/// The formula is:
/// PE(pos, 2i) = sin(pos / 10000^(2i / d_model))
/// PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
///
/// # Arguments
///
/// * `sequence_length`: The number of positions in the sequence (e.g., number of words).
/// * `d_model`: The dimensionality of the embedding vector.
///
/// # Returns
///
/// A `DMatrix<f64>` of shape `(sequence_length, d_model)` containing the positional encodings.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn generate_positional_encoding(sequence_length: usize, d_model: usize) -> DMatrix<f64> {
    let mut pe_matrix = DMatrix::zeros(sequence_length, d_model);
    let d_model_f64 = d_model as f64;

    for pos in 0..sequence_length {
        for i in 0..(d_model / 2) {
            let i_f64 = i as f64;
            let pos_f64 = pos as f64;

            // Calculate the division term: 10000^(2i / d_model)
            let div_term = (10000.0f64).powf((2.0 * i_f64) / d_model_f64);
            let angle = pos_f64 / div_term;

            // Apply sin for even indices
            pe_matrix[(pos, 2 * i)] = angle.sin();

            // Apply cos for odd indices
            if 2 * i + 1 < d_model {
                pe_matrix[(pos, 2 * i + 1)] = angle.cos();
            }
        }
    }

    pe_matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    #[verified_engine::verified]
    fn test_positional_encoding_dimensions() {
        let sequence_length = 50;
        let d_model = 512;
        let pe = generate_positional_encoding(sequence_length, d_model);
        assert_eq!(pe.nrows(), sequence_length);
        assert_eq!(pe.ncols(), d_model);
    }

    #[test]
    #[verified_engine::verified]
    fn test_positional_encoding_values_at_pos_0() {
        let pe = generate_positional_encoding(10, 512);
        for i in 0..(512 / 2) {
            // sin(0) = 0
            assert_relative_eq!(
                pe[(0, 2 * i)],
                0.0,
                epsilon = math_commons::registry::TOLERANCE_STANDARD
            );
            // cos(0) = 1
            assert_relative_eq!(
                pe[(0, 2 * i + 1)],
                1.0,
                epsilon = math_commons::registry::TOLERANCE_STANDARD
            );
        }
    }

    #[test]
    #[verified_engine::verified]
    fn test_positional_encoding_arbitrary_value() {
        let d_model = 512;
        let pe = generate_positional_encoding(100, d_model);

        let pos = 5;
        let i = 10;

        let d_model_f64 = d_model as f64;
        let div_term = (10000.0f64).powf((2.0 * i as f64) / d_model_f64);
        let angle = pos as f64 / div_term;

        assert_relative_eq!(
            pe[(pos, 2 * i)],
            angle.sin(),
            epsilon = math_commons::registry::TOLERANCE_STANDARD
        );
        assert_relative_eq!(
            pe[(pos, 2 * i + 1)],
            angle.cos(),
            epsilon = math_commons::registry::TOLERANCE_STANDARD
        );
    }

    #[test]
    #[verified_engine::verified]
    fn test_rope_preserves_norm_and_validates_dim() {
        assert!(RoPE::try_new(0, 10_000.0).is_err());
        assert!(RoPE::try_new(3, 10_000.0).is_err());
        assert!(RoPE::try_new(4, -1.0).is_err());

        let rope = RoPE::new(4);
        let x = DMatrix::from_row_slice(2, 4, &[1.0, 2.0, -0.5, 0.75, 0.3, -1.2, 0.9, 0.4]);
        let rotated = rope.apply(&x, 0).expect("valid RoPE apply");

        // Position 0 is an identity rotation.
        for c in 0..4 {
            assert_relative_eq!(rotated[(0, c)], x[(0, c)], epsilon = 1e-12);
        }
        // Position 1 preserves Euclidean norm of each row.
        let row_norm = |s: &[f64]| s.iter().map(|&v| v * v).sum::<f64>().sqrt();
        assert_relative_eq!(
            row_norm(rotated.row(1)),
            row_norm(x.row(1)),
            epsilon = 1e-12
        );
        assert!(rope.apply(&DMatrix::zeros(2, 6), 0).is_err());
    }
}
