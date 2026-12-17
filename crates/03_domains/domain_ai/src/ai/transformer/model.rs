use super::attention::MultiHeadAttention;
use super::decoder::Decoder;
use super::encoder::Encoder;
use super::feed_forward::FeedForward;
use super::layer_norm::LayerNorm;
use crate::ai::transformer::traits::{AttentionMechanism, FeedForwardNetwork, NormalizationLayer};
use crate::error::AIError;
use engine_linalg::DenseMatrix as DMatrix;

use verified_engine::Theory;

/// The full sequence-to-sequence Transformer encoder-decoder container.
///
/// Composes stacked multi-head scaled dot-product attention and position-wise feed-forward sublayers:
///
/// $$\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}, \qquad \mathrm{FFN}(\mathbf{x}) = \max(\mathbf{0}, \mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2$$
///
/// Reference: Vaswani et al. (2017), arXiv:1706.03762; see
/// [`docs/math_specs/domain_ai.md`](../../../../../../docs/math_specs/domain_ai.md).
///
/// # Stability
/// Scaling logits by $1/\sqrt{d_k}$ keeps attention dot-product variance $O(1)$, preventing
/// softmax saturation, while residual connections and [`LayerNorm`] bound hidden-state norms across depth.
///
/// # Domain of Validity
/// Non-empty 2D token embedding matrices `(seq_len, d_model)` with finite entries and positive
/// embedding dimension `d_model` divisible by the configured attention head count $h \ge 1$.
///
/// # Architecture
///
/// This struct acts as a **high-level container** for the `Encoder` and `Decoder` stacks.
/// It provides the structural skeleton of a Transformer but leaves specific pipeline details
/// (like embedding generation) to the user or wrapping frameworks.
///
/// ##  Scope & Limitations
///
/// In a production-ready implementation (like BERT or GPT), this struct would typically also manage:
/// *   **Embeddings**: Converting token IDs to vectors (`Input Embeddings`).
/// *   **Positional Encodings**: Injecting sequence order information (e.g., Sinusoidal or Learned).
/// *   **Head**: The final Linear Projection and Softmax layer for token prediction.
///
/// This implementation focuses strictly on the **Attention & Feed-Forward** backbone.
///
/// #  Usage
///
/// Since this struct does not currently coordinate a unified `forward` pass (as that depends on
/// whether you are doing Seq2Seq, Causal LM, or Masked LM), you should instantiate components manually:
///
/// ```rust
/// # use domain_ai::__doctest_facade as math_explorer;
/// use math_explorer::ai::transformer::{Transformer, Encoder, Decoder};
///
/// // 1. Configure Layers
/// let encoder = Encoder::new(6, 512, 8, 2048);
/// let decoder = Decoder::new(6, 512, 8, 2048);
///
/// // 2. Assemble Model
/// let model = Transformer {
///     encoder,
///     decoder,
/// };
///
/// // 3. (User Responsibility) Add Embeddings & Positional Encoding here...
/// ```
#[derive(Theory)]
#[theory(
    description = "The Transformer architecture relies entirely on attention mechanisms, dispensing with recurrence and convolutions entirely. The encoder maps an input sequence to a continuous representation, which the decoder uses to generate an output sequence.",
    citation = "Attention Is All You Need (Vaswani et al., 2017)"
)]
pub struct Transformer<
    A: AttentionMechanism = MultiHeadAttention,
    F: FeedForwardNetwork = FeedForward,
    N: NormalizationLayer = LayerNorm,
> {
    /// The stack of Encoder layers (Self-Attention + Feed-Forward).
    pub encoder: Encoder<A, F, N>,
    /// The stack of Decoder layers (Masked Self-Attention + Cross-Attention + Feed-Forward).
    pub decoder: Decoder<A, F, N>,
}

impl Transformer<MultiHeadAttention, FeedForward, LayerNorm> {
    /// Fallibly constructs an Encoder-Decoder [`Transformer`] with deterministic Xavier/He weights.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn try_new(
        num_encoder_layers: usize,
        num_decoder_layers: usize,
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
    ) -> Result<Self, AIError> {
        if num_heads == 0 || !d_model.is_multiple_of(num_heads) {
            return Err(AIError::InvalidHeadConfiguration {
                d_model,
                heads: num_heads,
            });
        }
        Ok(Self {
            encoder: Encoder::new(num_encoder_layers, d_model, num_heads, d_ff),
            decoder: Decoder::new(num_decoder_layers, d_model, num_heads, d_ff),
        })
    }

    /// Constructs an Encoder-Decoder [`Transformer`] with `num_encoder_layers` and `num_decoder_layers`.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(
        num_encoder_layers: usize,
        num_decoder_layers: usize,
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
    ) -> Self {
        Self::try_new(
            num_encoder_layers,
            num_decoder_layers,
            d_model,
            num_heads,
            d_ff,
        )
        .unwrap_or_else(|_| panic!("d_model must be divisible by the number of heads"))
    }
}

impl<A: AttentionMechanism, F: FeedForwardNetwork, N: NormalizationLayer> Transformer<A, F, N> {
    /// Builds a `(seq_len, seq_len)` upper-triangular causal attention mask (`-inf` for `col > row`).
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn causal_mask(seq_len: usize) -> DMatrix<f64> {
        DMatrix::from_fn(seq_len, seq_len, |r, c| {
            if c > r { f64::NEG_INFINITY } else { 0.0 }
        })
    }

    /// Runs the unified Encoder-Decoder forward pass: encodes `src`, then decodes `tgt` conditioned
    /// on the encoder output with optional source, target, and cross-attention masks.
    #[must_use]
    #[verified_engine::verified]
    pub fn forward(
        &self,
        src: DMatrix<f64>,
        tgt: DMatrix<f64>,
        src_mask: Option<&DMatrix<f64>>,
        tgt_mask: Option<&DMatrix<f64>>,
        cross_mask: Option<&DMatrix<f64>>,
    ) -> DMatrix<f64> {
        let enc_output = self.encoder.forward(src, src_mask);
        self.decoder.forward(tgt, &enc_output, tgt_mask, cross_mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_transformer_new_and_unified_forward_causal() {
        assert!(Transformer::try_new(1, 1, 10, 3, 16).is_err());

        let model = Transformer::new(2, 2, 8, 2, 16);
        let src = DMatrix::from_fn(3, 8, |r, c| ((r * 8 + c) as f64 + 1.0) * 0.1);
        let tgt = DMatrix::from_fn(4, 8, |r, c| ((r * 8 + c) as f64 - 3.0) * 0.1);
        let mask = Transformer::<MultiHeadAttention, FeedForward, LayerNorm>::causal_mask(4);

        let out = model.forward(src, tgt, None, Some(&mask), None);
        assert_eq!(out.shape(), (4, 8));
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.norm() > 0.0);
    }
}
