// Implementation of the Position-wise Feed-Forward Network.

use crate::ai::activations::relu;
use crate::ai::transformer::traits::FeedForwardNetwork;
use crate::ai::utils::AddRowVector;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as RowDVector};
use oxidize_core::rng::{OxidizeRng, sample_standard_normal_f64};

/// A Position-wise Feed-Forward Network (FFN) as described in "Attention Is All You Need".
///
/// This network is applied to each position separately and identically. It consists of
/// two linear transformations with a ReLU activation in between.
/// Formula: `FFN(x) = max(0, x * W1 + b1) * W2 + b2`
pub struct FeedForward {
    /// Weight matrix for the first linear transformation.
    pub w1: DMatrix<f64>,
    /// Bias vector for the first linear transformation.
    pub b1: RowDVector<f64>,
    /// Weight matrix for the second linear transformation.
    pub w2: DMatrix<f64>,
    /// Bias vector for the second linear transformation.
    pub b2: RowDVector<f64>,
}

fn scaled_normal_matrix(rows: usize, cols: usize, scale: f64, stream: u64) -> DMatrix<f64> {
    if rows == 0 || cols == 0 {
        return DMatrix::zeros(rows, cols);
    }
    let mut rng = OxidizeRng::default().split_stream(stream);
    DMatrix::from_fn(rows, cols, |_, _| {
        sample_standard_normal_f64(&mut rng) * scale
    })
}

impl FeedForward {
    /// Creates a new `FeedForward` network with deterministic He/Xavier initialization.
    ///
    /// Uses He scaling $\sqrt{2 / d_{\text{model}}}$ for the ReLU-activated first layer `w1`
    /// and Xavier scaling $\sqrt{2 / (d_{\text{ff}} + d_{\text{model}})}$ for the linear projection `w2`,
    /// with zero-initialized biases `b1` and `b2`.
    ///
    /// # Arguments
    /// * `d_model`: The input and output dimension of the network.
    /// * `d_ff`: The inner-layer dimension.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(d_model: usize, d_ff: usize) -> Self {
        let he_scale = if d_model > 0 {
            (2.0 / (d_model as f64)).sqrt()
        } else {
            0.0
        };
        let xavier_scale = if d_ff + d_model > 0 {
            (2.0 / ((d_ff + d_model) as f64)).sqrt()
        } else {
            0.0
        };
        Self {
            w1: scaled_normal_matrix(d_model, d_ff, he_scale, 0xFF00_0001),
            b1: RowDVector::zeros(d_ff),
            w2: scaled_normal_matrix(d_ff, d_model, xavier_scale, 0xFF00_0002),
            b2: RowDVector::zeros(d_model),
        }
    }

    /// Performs the forward pass of the FFN.
    #[verified_engine::verified]
    pub fn forward_impl(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        // First linear transformation: x * W1 + b1
        let mut hidden = x * &self.w1;
        hidden.add_row_vector_to_all_rows(&self.b1);

        // Apply ReLU activation
        relu(&mut hidden);

        // Second linear transformation: hidden * W2 + b2
        let mut output = hidden * &self.w2;
        output.add_row_vector_to_all_rows(&self.b2);

        output
    }

    /// Performs the forward pass of the FFN.
    #[verified_engine::verified]
    pub fn forward(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        self.forward_impl(x)
    }
}

impl FeedForwardNetwork for FeedForward {
    #[verified_engine::verified]
    fn forward(&self, x: &DMatrix<f64>) -> DMatrix<f64> {
        self.forward_impl(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_feed_forward_dims() {
        let seq_len = 10;
        let d_model = 512;
        let d_ff = 2048;

        let x = DMatrix::zeros(seq_len, d_model);
        let ffn = FeedForward::new(d_model, d_ff);
        let output = ffn.forward(&x);

        assert_eq!(output.nrows(), seq_len);
        assert_eq!(output.ncols(), d_model);
    }

    #[test]
    #[verified_engine::verified]
    fn test_feed_forward_he_xavier_init_deterministic_and_nonzero() {
        let ffn1 = FeedForward::new(16, 32);
        let ffn2 = FeedForward::new(16, 32);

        assert_eq!(ffn1.w1, ffn2.w1);
        assert_eq!(ffn1.w2, ffn2.w2);
        assert!(ffn1.w1.norm() > 0.0);
        assert!(ffn1.w2.norm() > 0.0);

        let x = DMatrix::from_fn(4, 16, |r, c| ((r * 16 + c) as f64 + 1.0) * 0.1);
        let out = ffn1.forward(&x);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.norm() > 0.0);
    }
}
