//! Zero-allocation [`engine_symbolic::ReverseTape`] forward and backward differentiation for [`Transformer`].
//!
//! Records multi-head scaled dot-product attention, residual connections, affine `LayerNorm`, and
//! position-wise ReLU feed-forward networks onto a [`math_memory::SolverWorkspace`]-backed Wengert tape.

// [cite:algorithmic_information_rust]
// [cite:engine_symbolic]

pub use super::tape_grad_layers::{
    DecoderLayerGradsMut, EncoderLayerGradsMut, FfnGradsMut, MhaGradsMut,
};
use super::tape_grad_layers::{
    alloc_causal_mask, concat_heads_row_major, copy_decoder_layer_grads, copy_encoder_layer_grads,
    record_encoder_layer_f64, record_ffn_on_tape, record_layer_norm_rows,
    slice_head_cols_row_major,
};
use super::{DecoderLayer, FeedForward, LayerNorm, MultiHeadAttention, Transformer};
use engine_linalg::nalgebra::DMatrix;
use engine_symbolic::{ReverseTape, SymbolicError, TapeCapacity, TapeSlice};
use math_memory::SolverWorkspace;
use math_scalars::RealField;

/// Recorded [`TapeSlice`] parameter handles for one [`MultiHeadAttention`] block.
#[derive(Clone, Copy, Debug)]
pub struct MhaTapeHandles {
    /// Column-major query weight slice $W_Q$.
    pub w_q: TapeSlice,
    /// Column-major key weight slice $W_K$.
    pub w_k: TapeSlice,
    /// Column-major value weight slice $W_V$.
    pub w_v: TapeSlice,
    /// Column-major output weight slice $W_O$.
    pub w_o: TapeSlice,
}

/// Recorded [`TapeSlice`] parameter handles for one [`FeedForward`] block.
#[derive(Clone, Copy, Debug)]
pub struct FfnTapeHandles {
    /// Column-major first-layer weight slice $W_1$.
    pub w1: TapeSlice,
    /// First-layer bias slice $b_1$.
    pub b1: TapeSlice,
    /// Column-major second-layer weight slice $W_2$.
    pub w2: TapeSlice,
    /// Second-layer bias slice $b_2$.
    pub b2: TapeSlice,
}

/// Recorded [`TapeSlice`] parameter handles for one [`super::EncoderLayer`].
#[derive(Clone, Copy, Debug)]
pub struct EncoderLayerTapeHandles {
    /// Self-attention projection handles.
    pub self_attn: MhaTapeHandles,
    /// First `LayerNorm` `(gamma, beta)` handles.
    pub norm1: (TapeSlice, TapeSlice),
    /// Feed-forward `(w1, b1, w2, b2)` handles.
    pub ffn: FfnTapeHandles,
    /// Second `LayerNorm` `(gamma, beta)` handles.
    pub norm2: (TapeSlice, TapeSlice),
}

/// Recorded [`TapeSlice`] parameter handles for one [`DecoderLayer`].
#[derive(Clone, Copy, Debug)]
pub struct DecoderLayerTapeHandles {
    /// Masked self-attention projection handles.
    pub self_attn: MhaTapeHandles,
    /// First `LayerNorm` `(gamma, beta)` handles.
    pub norm1: (TapeSlice, TapeSlice),
    /// Encoder-decoder cross-attention projection handles.
    pub cross_attn: MhaTapeHandles,
    /// Second `LayerNorm` `(gamma, beta)` handles.
    pub norm2: (TapeSlice, TapeSlice),
    /// Feed-forward `(w1, b1, w2, b2)` handles.
    pub ffn: FfnTapeHandles,
    /// Third `LayerNorm` `(gamma, beta)` handles.
    pub norm3: (TapeSlice, TapeSlice),
}

/// Records multi-head scaled dot-product attention on row-major sequence tensors `(L_q, d_model)` and `(L_k, d_model)`.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn record_mha_on_tape<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    q_rm: TapeSlice,
    k_rm: TapeSlice,
    v_rm: TapeSlice,
    w_q_cm: &[T],
    w_k_cm: &[T],
    w_v_cm: &[T],
    w_o_cm: &[T],
    seq_q: usize,
    seq_k: usize,
    d_model: usize,
    num_heads: usize,
) -> Result<(MhaTapeHandles, TapeSlice), SymbolicError> {
    record_mha_on_tape_masked(
        tape, q_rm, k_rm, v_rm, w_q_cm, w_k_cm, w_v_cm, w_o_cm, None, seq_q, seq_k, d_model,
        num_heads,
    )
}

/// Records multi-head scaled dot-product attention with an optional additive attention mask
/// on row-major sequence tensors `(L_q, d_model)` and `(L_k, d_model)`.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn record_mha_on_tape_masked<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    q_rm: TapeSlice,
    k_rm: TapeSlice,
    v_rm: TapeSlice,
    w_q_cm: &[T],
    w_k_cm: &[T],
    w_v_cm: &[T],
    w_o_cm: &[T],
    mask: Option<&[T]>,
    seq_q: usize,
    seq_k: usize,
    d_model: usize,
    num_heads: usize,
) -> Result<(MhaTapeHandles, TapeSlice), SymbolicError> {
    if num_heads == 0 || !d_model.is_multiple_of(num_heads) {
        return Err(SymbolicError::DimensionMismatch {
            expected: d_model,
            actual: num_heads,
        });
    }
    let d_k = d_model / num_heads;
    let w_q = tape.push_inputs(w_q_cm)?;
    let w_k = tape.push_inputs(w_k_cm)?;
    let w_v = tape.push_inputs(w_v_cm)?;
    let w_o = tape.push_inputs(w_o_cm)?;

    let w_q_rm = tape.transpose_col_major(w_q, d_model, d_model)?;
    let w_k_rm = tape.transpose_col_major(w_k, d_model, d_model)?;
    let w_v_rm = tape.transpose_col_major(w_v, d_model, d_model)?;
    let w_o_rm = tape.transpose_col_major(w_o, d_model, d_model)?;

    let q_proj = tape.matmul_row_major(q_rm, w_q_rm, seq_q, d_model, d_model)?;
    let k_proj = tape.matmul_row_major(k_rm, w_k_rm, seq_k, d_model, d_model)?;
    let v_proj = tape.matmul_row_major(v_rm, w_v_rm, seq_k, d_model, d_model)?;

    let mut head_outs = [TapeSlice { start: 0, len: 0 }; 32];
    if num_heads > head_outs.len() {
        return Err(SymbolicError::CapacityExceeded {
            required: num_heads,
            capacity: head_outs.len(),
        });
    }
    for (hi, head_slot) in head_outs.iter_mut().enumerate().take(num_heads) {
        let col0 = hi * d_k;
        let qh = slice_head_cols_row_major(tape, q_proj, seq_q, d_model, col0, d_k)?;
        let kh = slice_head_cols_row_major(tape, k_proj, seq_k, d_model, col0, d_k)?;
        let vh = slice_head_cols_row_major(tape, v_proj, seq_k, d_model, col0, d_k)?;
        *head_slot =
            tape.scaled_dot_product_attention_row_major(qh, kh, vh, mask, seq_q, seq_k, d_k, d_k)?;
    }
    let concat = concat_heads_row_major(tape, &head_outs[..num_heads], seq_q, d_k)?;
    let out = tape.matmul_row_major(concat, w_o_rm, seq_q, d_model, d_model)?;
    Ok((MhaTapeHandles { w_q, w_k, w_v, w_o }, out))
}

#[verified_engine::verified]
fn record_decoder_layer_f64<'a>(
    tape: &mut ReverseTape<'a, f64>,
    layer: &DecoderLayer<MultiHeadAttention, FeedForward, LayerNorm>,
    x_rm: TapeSlice,
    enc_rm: TapeSlice,
    causal_mask: Option<&[f64]>,
    seq_tgt: usize,
    seq_src: usize,
) -> Result<(DecoderLayerTapeHandles, TapeSlice), SymbolicError> {
    let d_model = layer.self_attn.d_model();
    let h = layer.self_attn.h();
    let d_ff = layer.feed_forward.b1.len();
    let (l_sa, l_ca, l_ff) = (&layer.self_attn, &layer.cross_attn, &layer.feed_forward);
    let (self_attn, sa_out) = record_mha_on_tape_masked(
        tape,
        x_rm,
        x_rm,
        x_rm,
        l_sa.w_q.as_slice(),
        l_sa.w_k.as_slice(),
        l_sa.w_v.as_slice(),
        l_sa.w_o.as_slice(),
        causal_mask,
        seq_tgt,
        seq_tgt,
        d_model,
        h,
    )?;
    let res1 = tape.add_slices(x_rm, sa_out)?;
    let (norm1, normed1) = record_layer_norm_rows(
        tape,
        res1,
        layer.norm1.gamma().as_slice(),
        layer.norm1.beta().as_slice(),
        layer.norm1.epsilon(),
        seq_tgt,
        d_model,
    )?;
    let (cross_attn, ca_out) = record_mha_on_tape(
        tape,
        normed1,
        enc_rm,
        enc_rm,
        l_ca.w_q.as_slice(),
        l_ca.w_k.as_slice(),
        l_ca.w_v.as_slice(),
        l_ca.w_o.as_slice(),
        seq_tgt,
        seq_src,
        d_model,
        h,
    )?;
    let res2 = tape.add_slices(normed1, ca_out)?;
    let (norm2, normed2) = record_layer_norm_rows(
        tape,
        res2,
        layer.norm2.gamma().as_slice(),
        layer.norm2.beta().as_slice(),
        layer.norm2.epsilon(),
        seq_tgt,
        d_model,
    )?;
    let (ffn, ff_out) = record_ffn_on_tape(
        tape,
        normed2,
        l_ff.w1.as_slice(),
        l_ff.b1.as_slice(),
        l_ff.w2.as_slice(),
        l_ff.b2.as_slice(),
        seq_tgt,
        d_model,
        d_ff,
    )?;
    let res3 = tape.add_slices(normed2, ff_out)?;
    let (norm3, out) = record_layer_norm_rows(
        tape,
        res3,
        layer.norm3.gamma().as_slice(),
        layer.norm3.beta().as_slice(),
        layer.norm3.epsilon(),
        seq_tgt,
        d_model,
    )?;
    Ok((
        DecoderLayerTapeHandles {
            self_attn,
            norm1,
            cross_attn,
            norm2,
            ffn,
            norm3,
        },
        out,
    ))
}

const MAX_TAPE_LAYERS: usize = 32;

impl Transformer<MultiHeadAttention, FeedForward, LayerNorm> {
    #[verified_engine::verified]
    fn tape_capacity_inner(&self, seq_src: usize, seq_tgt: usize) -> TapeCapacity {
        let mut d_model = 0usize;
        let mut d_ff = 0usize;
        let mut num_heads = 1usize;
        for l in &self.encoder.layers {
            d_model = d_model.max(l.self_attn.d_model());
            d_ff = d_ff.max(l.feed_forward.b1.len());
            num_heads = num_heads.max(l.self_attn.h());
        }
        for l in &self.decoder.layers {
            d_model = d_model
                .max(l.self_attn.d_model())
                .max(l.cross_attn.d_model());
            d_ff = d_ff.max(l.feed_forward.b1.len());
            num_heads = num_heads.max(l.self_attn.h()).max(l.cross_attn.h());
        }
        let d_model = d_model.max(16);
        let d_ff = d_ff.max(32);
        let n_enc = self.encoder.layers.len().max(1);
        let n_dec = self.decoder.layers.len().max(1);
        let seq_max = seq_src.max(seq_tgt).max(1);
        let per_layer_vars = 12 * d_model * d_model
            + 4 * d_model * d_ff
            + 24 * seq_max * d_model
            + 12 * num_heads * seq_max * seq_max
            + 4 * seq_max * d_ff
            + 64;
        let vars = (n_enc + 2 * n_dec) * per_layer_vars;
        let ops = vars + 256;
        TapeCapacity::new(vars, ops)
    }

    /// Conservative [`TapeCapacity`] for differentiating `(seq_src, seq_tgt)` token sequences through this Transformer.
    #[must_use]
    #[verified_engine::verified]
    pub fn tape_capacity(&self, seq_src: usize, seq_tgt: usize) -> TapeCapacity {
        let inner = self.tape_capacity_inner(seq_src, seq_tgt);
        TapeCapacity {
            vars: inner.vars + seq_tgt * seq_tgt,
            ops: inner.ops,
            meta_scalars: inner.meta_scalars,
            meta_indices: inner.meta_indices,
        }
    }

    /// Evaluates the full Encoder-Decoder forward pass and backward gradient sweep inside `workspace`
    /// with zero heap allocations, writing gradients with respect to `src`, `tgt`, and layer-0 query weights.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn backward_on_workspace<W: SolverWorkspace + ?Sized>(
        &self,
        src: &DMatrix<f64>,
        tgt: &DMatrix<f64>,
        output_grad: &DMatrix<f64>,
        workspace: &mut W,
        d_src_out: &mut [f64],
        d_tgt_out: &mut [f64],
        d_enc_wq0_out: &mut [f64],
        d_dec_ffn_w1_0_out: &mut [f64],
    ) -> Result<(), SymbolicError> {
        let (seq_src, d_model) = src.shape();
        let seq_tgt = tgt.nrows();
        if d_src_out.len() != src.len() || d_tgt_out.len() != tgt.len() {
            return Err(SymbolicError::DimensionMismatch {
                expected: src.len() + tgt.len(),
                actual: d_src_out.len() + d_tgt_out.len(),
            });
        }
        let mut cursor = workspace.cursor();
        let causal_mask = alloc_causal_mask(&mut cursor, seq_tgt)?;
        let cap = self.tape_capacity_inner(seq_src, seq_tgt);
        let mut tape = ReverseTape::<f64>::from_cursor(&mut cursor, cap)?;

        let src_cm = tape.push_inputs(src.as_slice())?;
        let tgt_cm = tape.push_inputs(tgt.as_slice())?;
        let mut enc_rm = tape.transpose_col_major(src_cm, seq_src, d_model)?;
        let mut enc_wq0 = TapeSlice { start: 0, len: 0 };
        for (idx, layer) in self.encoder.layers.iter().enumerate() {
            let (h, next) = record_encoder_layer_f64(&mut tape, layer, enc_rm, seq_src)?;
            if idx == 0 {
                enc_wq0 = h.self_attn.w_q;
            }
            enc_rm = next;
        }

        let mut dec_rm = tape.transpose_col_major(tgt_cm, seq_tgt, d_model)?;
        let mut dec_w1_0 = TapeSlice { start: 0, len: 0 };
        for (idx, layer) in self.decoder.layers.iter().enumerate() {
            let (h, next) = record_decoder_layer_f64(
                &mut tape,
                layer,
                dec_rm,
                enc_rm,
                Some(causal_mask),
                seq_tgt,
                seq_src,
            )?;
            if idx == 0 {
                dec_w1_0 = h.ffn.w1;
            }
            dec_rm = next;
        }

        let out_cm = tape.transpose_col_major(dec_rm, d_model, seq_tgt)?;
        tape.backward_with_grad(out_cm, output_grad.as_slice())?;

        d_src_out.copy_from_slice(tape.grad_slice(src_cm)?);
        d_tgt_out.copy_from_slice(tape.grad_slice(tgt_cm)?);
        if enc_wq0.len() == d_enc_wq0_out.len() {
            d_enc_wq0_out.copy_from_slice(tape.grad_slice(enc_wq0)?);
        }
        if dec_w1_0.len() == d_dec_ffn_w1_0_out.len() {
            d_dec_ffn_w1_0_out.copy_from_slice(tape.grad_slice(dec_w1_0)?);
        }
        Ok(())
    }

    /// Evaluates the full Encoder-Decoder forward pass and backward sweep inside `workspace` with zero
    /// heap allocations, extracting gradients for `src`, `tgt`, and every encoder/decoder layer parameter.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn backward_all_on_workspace<W: SolverWorkspace + ?Sized>(
        &self,
        src: &DMatrix<f64>,
        tgt: &DMatrix<f64>,
        output_grad: &DMatrix<f64>,
        workspace: &mut W,
        d_src_out: &mut [f64],
        d_tgt_out: &mut [f64],
        enc_grads: &mut [EncoderLayerGradsMut<'_>],
        dec_grads: &mut [DecoderLayerGradsMut<'_>],
    ) -> Result<(), SymbolicError> {
        let n_enc = self.encoder.layers.len();
        let n_dec = self.decoder.layers.len();
        if enc_grads.len() != n_enc || dec_grads.len() != n_dec {
            return Err(SymbolicError::DimensionMismatch {
                expected: n_enc + n_dec,
                actual: enc_grads.len() + dec_grads.len(),
            });
        }
        if n_enc > MAX_TAPE_LAYERS || n_dec > MAX_TAPE_LAYERS {
            return Err(SymbolicError::CapacityExceeded {
                required: n_enc.max(n_dec),
                capacity: MAX_TAPE_LAYERS,
            });
        }
        let (seq_src, d_model) = src.shape();
        let seq_tgt = tgt.nrows();
        if d_src_out.len() != src.len() || d_tgt_out.len() != tgt.len() {
            return Err(SymbolicError::DimensionMismatch {
                expected: src.len() + tgt.len(),
                actual: d_src_out.len() + d_tgt_out.len(),
            });
        }
        let mut cursor = workspace.cursor();
        let causal_mask = alloc_causal_mask(&mut cursor, seq_tgt)?;
        let cap = self.tape_capacity_inner(seq_src, seq_tgt);
        let mut tape = ReverseTape::<f64>::from_cursor(&mut cursor, cap)?;

        let src_cm = tape.push_inputs(src.as_slice())?;
        let tgt_cm = tape.push_inputs(tgt.as_slice())?;
        let mut enc_rm = tape.transpose_col_major(src_cm, seq_src, d_model)?;
        let mut enc_handles = [None; MAX_TAPE_LAYERS];
        for (idx, layer) in self.encoder.layers.iter().enumerate() {
            let (h, next) = record_encoder_layer_f64(&mut tape, layer, enc_rm, seq_src)?;
            enc_handles[idx] = Some(h);
            enc_rm = next;
        }

        let mut dec_rm = tape.transpose_col_major(tgt_cm, seq_tgt, d_model)?;
        let mut dec_handles = [None; MAX_TAPE_LAYERS];
        for (idx, layer) in self.decoder.layers.iter().enumerate() {
            let (h, next) = record_decoder_layer_f64(
                &mut tape,
                layer,
                dec_rm,
                enc_rm,
                Some(causal_mask),
                seq_tgt,
                seq_src,
            )?;
            dec_handles[idx] = Some(h);
            dec_rm = next;
        }

        let out_cm = tape.transpose_col_major(dec_rm, d_model, seq_tgt)?;
        tape.backward_with_grad(out_cm, output_grad.as_slice())?;

        d_src_out.copy_from_slice(tape.grad_slice(src_cm)?);
        d_tgt_out.copy_from_slice(tape.grad_slice(tgt_cm)?);
        for (idx, out) in enc_grads.iter_mut().enumerate() {
            if let Some(h) = enc_handles[idx] {
                copy_encoder_layer_grads(&tape, h, out)?;
            }
        }
        for (idx, out) in dec_grads.iter_mut().enumerate() {
            if let Some(h) = dec_handles[idx] {
                copy_decoder_layer_grads(&tape, h, out)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tape_grad_tests.rs"]
mod tests;
