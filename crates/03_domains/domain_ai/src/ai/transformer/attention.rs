// Implementation of Scaled Dot-Product Attention and Multi-Head Attention.

use crate::ai::activations::softmax_row_wise;
use crate::ai::transformer::traits::AttentionMechanism;
use crate::error::AIError;
use engine_linalg::DenseMatrix as DMatrix;
use oxidize_core::rng::{OxidizeRng, sample_standard_normal_f64};

/// Computes the Scaled Dot-Product Attention from matrix references.
#[verified_engine::verified]
fn scaled_dot_product_attention_view(
    q: &DMatrix<f64>,
    k: &DMatrix<f64>,
    v: &DMatrix<f64>,
    mask: Option<&DMatrix<f64>>,
) -> (DMatrix<f64>, DMatrix<f64>) {
    let d_k = q.ncols() as f64;

    // 1. Calculate scores: Q * K^T
    let mut scores = q * &k.transpose();

    // 2. Scale scores
    if d_k > 0.0 {
        let inv_sqrt = 1.0 / d_k.sqrt();
        for val in scores.iter_mut() {
            *val *= inv_sqrt;
        }
    }

    // 3. Apply mask if provided
    if let Some(m) = mask {
        scores += m;
    }

    // 4. Apply softmax to get attention weights
    let attention_weights = softmax_row_wise(&scores);

    // 5. Multiply weights by V to get the final output
    let output = &attention_weights * v;

    (output, attention_weights)
}

/// Computes the Scaled Dot-Product Attention.
///
/// This function implements the core attention mechanism:
/// `Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V`
///
/// # Arguments
/// * `q`: Queries matrix of shape (sequence_length, d_k)
/// * `k`: Keys matrix of shape (sequence_length, d_k)
/// * `v`: Values matrix of shape (sequence_length, d_v)
/// * `mask`: Optional mask to apply to the scores before softmax.
///
/// # Returns
/// A tuple containing the output matrix of shape (sequence_length, d_v) and the
/// attention weights matrix of shape (sequence_length, sequence_length).
#[verified_engine::verified]
pub fn scaled_dot_product_attention(
    q: &DMatrix<f64>,
    k: &DMatrix<f64>,
    v: &DMatrix<f64>,
    mask: Option<&DMatrix<f64>>,
) -> (DMatrix<f64>, DMatrix<f64>) {
    scaled_dot_product_attention_view(q, k, v, mask)
}

/// Multi-Head Attention mechanism with fused batch linear projections.
///
/// This struct holds the learnable weight matrices for the projections.
/// Projection weights `w_q`, `w_k`, and `w_v` are fused into unified
/// matrices of dimension `(d_model, d_model)` to maximize GEMM throughput.
#[derive(Clone, Debug)]
pub struct MultiHeadAttention {
    d_model: usize,
    h: usize,
    d_k: usize,

    /// Fused weight matrix for query projections: shape (d_model, d_model)
    pub w_q: DMatrix<f64>,
    /// Fused weight matrix for key projections: shape (d_model, d_model)
    pub w_k: DMatrix<f64>,
    /// Fused weight matrix for value projections: shape (d_model, d_model)
    pub w_v: DMatrix<f64>,
    /// Final output weight matrix: shape (d_model, d_model)
    pub w_o: DMatrix<f64>,
}

fn validate_head_matrix(
    head: usize,
    projection: &'static str,
    expected: (usize, usize),
    matrix: &DMatrix<f64>,
) -> Result<(), AIError> {
    if matrix.shape() != expected {
        return Err(AIError::HeadProjectionShapeMismatch {
            head,
            projection,
            expected,
            actual: matrix.shape(),
        });
    }
    Ok(())
}

fn xavier_normal_matrix(rows: usize, cols: usize, stream: u64) -> DMatrix<f64> {
    if rows == 0 || cols == 0 {
        return DMatrix::zeros(rows, cols);
    }
    let scale = (2.0 / ((rows + cols) as f64)).sqrt();
    let mut rng = OxidizeRng::default().split_stream(stream);
    DMatrix::from_fn(rows, cols, |_, _| {
        sample_standard_normal_f64(&mut rng) * scale
    })
}

impl MultiHeadAttention {
    /// Fallibly constructs a deterministically Xavier-initialized `MultiHeadAttention` layer.
    ///
    /// Returns [`AIError::InvalidHeadConfiguration`] if `h == 0` or `d_model` is not divisible by `h`.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn try_new(d_model: usize, h: usize) -> Result<Self, AIError> {
        if h == 0 || !d_model.is_multiple_of(h) {
            return Err(AIError::InvalidHeadConfiguration { d_model, heads: h });
        }
        let d_k = d_model / h;
        Ok(Self {
            d_model,
            h,
            d_k,
            w_q: xavier_normal_matrix(d_model, d_model, 0xA110_0001),
            w_k: xavier_normal_matrix(d_model, d_model, 0xA110_0002),
            w_v: xavier_normal_matrix(d_model, d_model, 0xA110_0003),
            w_o: xavier_normal_matrix(d_model, d_model, 0xA110_0004),
        })
    }

    /// Creates a new `MultiHeadAttention` instance with deterministic Xavier-initialized weights.
    #[verified_engine::verified]
    pub fn new(d_model: usize, h: usize) -> Self {
        Self::try_new(d_model, h)
            .unwrap_or_else(|_| panic!("d_model must be divisible by the number of heads h"))
    }

    /// Constructs a `MultiHeadAttention` instance from legacy per-head weight matrices.
    ///
    /// This provides backward conversion compatibility for models or serialized weights
    /// stored in separate per-head projection format.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn from_head_weights(
        d_model: usize,
        h: usize,
        w_q: &[DMatrix<f64>],
        w_k: &[DMatrix<f64>],
        w_v: &[DMatrix<f64>],
        w_o: DMatrix<f64>,
    ) -> Result<Self, AIError> {
        if h == 0 || !d_model.is_multiple_of(h) {
            return Err(AIError::InvalidHeadConfiguration { d_model, heads: h });
        }
        let d_k = d_model / h;

        if w_q.len() != h || w_k.len() != h || w_v.len() != h {
            return Err(AIError::HeadCountMismatch {
                expected: h,
                got_q: w_q.len(),
                got_k: w_k.len(),
                got_v: w_v.len(),
            });
        }

        if w_o.shape() != (d_model, d_model) {
            return Err(AIError::ProjectionShapeMismatch {
                projection: "w_o",
                expected: (d_model, d_model),
                actual: w_o.shape(),
            });
        }

        let mut fused_q = DMatrix::zeros(d_model, d_model);
        let mut fused_k = DMatrix::zeros(d_model, d_model);
        let mut fused_v = DMatrix::zeros(d_model, d_model);
        let expected_head = (d_model, d_k);

        for (i, ((q_i, k_i), v_i)) in w_q.iter().zip(w_k.iter()).zip(w_v.iter()).enumerate() {
            validate_head_matrix(i, "w_q", expected_head, q_i)?;
            validate_head_matrix(i, "w_k", expected_head, k_i)?;
            validate_head_matrix(i, "w_v", expected_head, v_i)?;

            let start_col = i * d_k;
            for r in 0..d_model {
                for c in 0..d_k {
                    fused_q[(r, start_col + c)] = q_i[(r, c)];
                    fused_k[(r, start_col + c)] = k_i[(r, c)];
                    fused_v[(r, start_col + c)] = v_i[(r, c)];
                }
            }
        }

        Ok(Self {
            d_model,
            h,
            d_k,
            w_q: fused_q,
            w_k: fused_k,
            w_v: fused_v,
            w_o,
        })
    }

    /// Converts fused projection weights back into legacy per-head weight vectors.
    ///
    /// Returns `(w_q, w_k, w_v)` where each vector has length `h` and elements of shape `(d_model, d_k)`.
    #[allow(clippy::type_complexity)]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn to_head_weights(&self) -> (Vec<DMatrix<f64>>, Vec<DMatrix<f64>>, Vec<DMatrix<f64>>) {
        let mut w_q = Vec::with_capacity(self.h);
        let mut w_k = Vec::with_capacity(self.h);
        let mut w_v = Vec::with_capacity(self.h);

        for i in 0..self.h {
            let start_col = i * self.d_k;
            w_q.push(DMatrix::from_fn(self.d_model, self.d_k, |r, c| {
                self.w_q[(r, start_col + c)]
            }));
            w_k.push(DMatrix::from_fn(self.d_model, self.d_k, |r, c| {
                self.w_k[(r, start_col + c)]
            }));
            w_v.push(DMatrix::from_fn(self.d_model, self.d_k, |r, c| {
                self.w_v[(r, start_col + c)]
            }));
        }

        (w_q, w_k, w_v)
    }

    /// Returns the model dimension `d_model`.
    #[inline]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Returns the number of heads `h`.
    #[inline]
    pub fn h(&self) -> usize {
        self.h
    }

    /// Returns the head dimension `d_k`.
    #[inline]
    pub fn d_k(&self) -> usize {
        self.d_k
    }

    fn forward_fused(
        &self,
        q: &DMatrix<f64>,
        k: &DMatrix<f64>,
        v: &DMatrix<f64>,
        mask: Option<&DMatrix<f64>>,
        mut weights_sink: Option<&mut Vec<DMatrix<f64>>>,
    ) -> DMatrix<f64> {
        let sequence_length = q.nrows();
        let kv_sequence_length = k.nrows();

        // 1. Fused linear projection: single matrix multiplication per tensor
        let q_proj = q * &self.w_q;
        let k_proj = k * &self.w_k;
        let v_proj = v * &self.w_v;

        // 2. Head splitting via strided matrix views and attention computation
        let mut concatenated_output = DMatrix::zeros(sequence_length, self.d_model);

        for i in 0..self.h {
            let start_col = i * self.d_k;
            let q_head =
                DMatrix::from_fn(sequence_length, self.d_k, |r, c| q_proj[(r, start_col + c)]);
            let k_head = DMatrix::from_fn(kv_sequence_length, self.d_k, |r, c| {
                k_proj[(r, start_col + c)]
            });
            let v_head = DMatrix::from_fn(kv_sequence_length, self.d_k, |r, c| {
                v_proj[(r, start_col + c)]
            });

            let (head_output, attention_weights) =
                scaled_dot_product_attention_view(&q_head, &k_head, &v_head, mask);

            for r in 0..sequence_length {
                for c in 0..self.d_k {
                    concatenated_output[(r, start_col + c)] = head_output[(r, c)];
                }
            }

            if let Some(sink) = weights_sink.as_deref_mut() {
                sink.push(attention_weights);
            }
        }

        // 3. Final linear projection
        concatenated_output * &self.w_o
    }

    /// Performs the forward pass for the Multi-Head Attention layer.
    #[verified_engine::verified]
    pub fn forward_impl(
        &self,
        q: &DMatrix<f64>,
        k: &DMatrix<f64>,
        v: &DMatrix<f64>,
        mask: Option<&DMatrix<f64>>,
    ) -> DMatrix<f64> {
        self.forward_fused(q, k, v, mask, None)
    }

    /// Performs the forward pass and returns both the output and the per-head attention weights.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn forward_with_weights(
        &self,
        q: &DMatrix<f64>,
        k: &DMatrix<f64>,
        v: &DMatrix<f64>,
        mask: Option<&DMatrix<f64>>,
    ) -> (DMatrix<f64>, Vec<DMatrix<f64>>) {
        let mut all_weights = Vec::with_capacity(self.h);
        let output = self.forward_fused(q, k, v, mask, Some(&mut all_weights));
        (output, all_weights)
    }

    /// Helper for backward compatibility or direct usage
    #[verified_engine::verified]
    pub fn forward(
        &self,
        q: &DMatrix<f64>,
        k: &DMatrix<f64>,
        v: &DMatrix<f64>,
        mask: Option<&DMatrix<f64>>,
    ) -> DMatrix<f64> {
        self.forward_impl(q, k, v, mask)
    }
}

impl AttentionMechanism for MultiHeadAttention {
    #[verified_engine::verified]
    fn forward(
        &self,
        q: &DMatrix<f64>,
        k: &DMatrix<f64>,
        v: &DMatrix<f64>,
        mask: Option<&DMatrix<f64>>,
    ) -> DMatrix<f64> {
        self.forward_impl(q, k, v, mask)
    }
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
