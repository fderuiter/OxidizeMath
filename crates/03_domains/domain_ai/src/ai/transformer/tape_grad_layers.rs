//! Internal head-slicing, layer-norm, and feed-forward Wengert tape helpers for [`super::tape_grad`].

// [cite:algorithmic_information_rust]
// [cite:engine_symbolic]

use super::{
    DecoderLayerTapeHandles, EncoderLayer, EncoderLayerTapeHandles, FeedForward, FfnTapeHandles,
    LayerNorm, MhaTapeHandles, MultiHeadAttention, record_mha_on_tape,
};
use engine_symbolic::{ReverseTape, SymbolicError, TapeSlice};
use math_scalars::RealField;

/// Mutable gradient output slices for one [`super::MultiHeadAttention`] block.
#[derive(Debug)]
pub struct MhaGradsMut<'a> {
    /// Gradient for column-major $W_Q$.
    pub w_q: &'a mut [f64],
    /// Gradient for column-major $W_K$.
    pub w_k: &'a mut [f64],
    /// Gradient for column-major $W_V$.
    pub w_v: &'a mut [f64],
    /// Gradient for column-major $W_O$.
    pub w_o: &'a mut [f64],
}

/// Mutable gradient output slices for one [`super::FeedForward`] block.
#[derive(Debug)]
pub struct FfnGradsMut<'a> {
    /// Gradient for column-major $W_1$.
    pub w1: &'a mut [f64],
    /// Gradient for bias $b_1$.
    pub b1: &'a mut [f64],
    /// Gradient for column-major $W_2$.
    pub w2: &'a mut [f64],
    /// Gradient for bias $b_2$.
    pub b2: &'a mut [f64],
}

/// Mutable gradient output slices for one [`super::EncoderLayer`].
#[derive(Debug)]
pub struct EncoderLayerGradsMut<'a> {
    /// Self-attention parameter gradients.
    pub self_attn: MhaGradsMut<'a>,
    /// First `LayerNorm` scale gradient $\nabla \gamma_1$.
    pub norm1_gamma: &'a mut [f64],
    /// First `LayerNorm` shift gradient $\nabla \beta_1$.
    pub norm1_beta: &'a mut [f64],
    /// Feed-forward parameter gradients.
    pub ffn: FfnGradsMut<'a>,
    /// Second `LayerNorm` scale gradient $\nabla \gamma_2$.
    pub norm2_gamma: &'a mut [f64],
    /// Second `LayerNorm` shift gradient $\nabla \beta_2$.
    pub norm2_beta: &'a mut [f64],
}

/// Mutable gradient output slices for one [`super::DecoderLayer`].
#[derive(Debug)]
pub struct DecoderLayerGradsMut<'a> {
    /// Masked self-attention parameter gradients.
    pub self_attn: MhaGradsMut<'a>,
    /// First `LayerNorm` scale gradient $\nabla \gamma_1$.
    pub norm1_gamma: &'a mut [f64],
    /// First `LayerNorm` shift gradient $\nabla \beta_1$.
    pub norm1_beta: &'a mut [f64],
    /// Cross-attention parameter gradients.
    pub cross_attn: MhaGradsMut<'a>,
    /// Second `LayerNorm` scale gradient $\nabla \gamma_2$.
    pub norm2_gamma: &'a mut [f64],
    /// Second `LayerNorm` shift gradient $\nabla \beta_2$.
    pub norm2_beta: &'a mut [f64],
    /// Feed-forward parameter gradients.
    pub ffn: FfnGradsMut<'a>,
    /// Third `LayerNorm` scale gradient $\nabla \gamma_3$.
    pub norm3_gamma: &'a mut [f64],
    /// Third `LayerNorm` shift gradient $\nabla \beta_3$.
    pub norm3_beta: &'a mut [f64],
}

#[verified_engine::verified]
fn copy_grad_checked(
    tape: &ReverseTape<'_, f64>,
    slice: TapeSlice,
    dst: &mut [f64],
) -> Result<(), SymbolicError> {
    if dst.len() != slice.len() {
        return Err(SymbolicError::DimensionMismatch {
            expected: slice.len(),
            actual: dst.len(),
        });
    }
    dst.copy_from_slice(tape.grad_slice(slice)?);
    Ok(())
}

#[verified_engine::verified]
fn copy_mha_grads(
    tape: &ReverseTape<'_, f64>,
    h: MhaTapeHandles,
    out: &mut MhaGradsMut<'_>,
) -> Result<(), SymbolicError> {
    copy_grad_checked(tape, h.w_q, out.w_q)?;
    copy_grad_checked(tape, h.w_k, out.w_k)?;
    copy_grad_checked(tape, h.w_v, out.w_v)?;
    copy_grad_checked(tape, h.w_o, out.w_o)
}

#[verified_engine::verified]
fn copy_ffn_grads(
    tape: &ReverseTape<'_, f64>,
    h: FfnTapeHandles,
    out: &mut FfnGradsMut<'_>,
) -> Result<(), SymbolicError> {
    copy_grad_checked(tape, h.w1, out.w1)?;
    copy_grad_checked(tape, h.b1, out.b1)?;
    copy_grad_checked(tape, h.w2, out.w2)?;
    copy_grad_checked(tape, h.b2, out.b2)
}

#[verified_engine::verified]
pub(super) fn copy_encoder_layer_grads(
    tape: &ReverseTape<'_, f64>,
    h: EncoderLayerTapeHandles,
    out: &mut EncoderLayerGradsMut<'_>,
) -> Result<(), SymbolicError> {
    copy_mha_grads(tape, h.self_attn, &mut out.self_attn)?;
    copy_grad_checked(tape, h.norm1.0, out.norm1_gamma)?;
    copy_grad_checked(tape, h.norm1.1, out.norm1_beta)?;
    copy_ffn_grads(tape, h.ffn, &mut out.ffn)?;
    copy_grad_checked(tape, h.norm2.0, out.norm2_gamma)?;
    copy_grad_checked(tape, h.norm2.1, out.norm2_beta)
}

#[verified_engine::verified]
pub(super) fn copy_decoder_layer_grads(
    tape: &ReverseTape<'_, f64>,
    h: DecoderLayerTapeHandles,
    out: &mut DecoderLayerGradsMut<'_>,
) -> Result<(), SymbolicError> {
    copy_mha_grads(tape, h.self_attn, &mut out.self_attn)?;
    copy_grad_checked(tape, h.norm1.0, out.norm1_gamma)?;
    copy_grad_checked(tape, h.norm1.1, out.norm1_beta)?;
    copy_mha_grads(tape, h.cross_attn, &mut out.cross_attn)?;
    copy_grad_checked(tape, h.norm2.0, out.norm2_gamma)?;
    copy_grad_checked(tape, h.norm2.1, out.norm2_beta)?;
    copy_ffn_grads(tape, h.ffn, &mut out.ffn)?;
    copy_grad_checked(tape, h.norm3.0, out.norm3_gamma)?;
    copy_grad_checked(tape, h.norm3.1, out.norm3_beta)
}

#[verified_engine::verified]
pub(super) fn slice_head_cols_row_major<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    mat_rm: TapeSlice,
    rows: usize,
    total_cols: usize,
    start_col: usize,
    head_cols: usize,
) -> Result<TapeSlice, SymbolicError> {
    let mut head_s = TapeSlice { start: 0, len: 0 };
    for r in 0..rows {
        for c in 0..head_cols {
            let v = tape.scale(mat_rm.var(r * total_cols + start_col + c), T::ONE)?;
            if r == 0 && c == 0 {
                head_s.start = v.0;
            }
        }
    }
    head_s.len = (rows * head_cols) as u32;
    Ok(head_s)
}

#[verified_engine::verified]
pub(super) fn concat_heads_row_major<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    heads: &[TapeSlice],
    rows: usize,
    d_k: usize,
) -> Result<TapeSlice, SymbolicError> {
    let h = heads.len();
    let mut out_s = TapeSlice { start: 0, len: 0 };
    for r in 0..rows {
        for (hi, hs) in heads.iter().enumerate() {
            for c in 0..d_k {
                let v = tape.scale(hs.var(r * d_k + c), T::ONE)?;
                if r == 0 && hi == 0 && c == 0 {
                    out_s.start = v.0;
                }
            }
        }
    }
    out_s.len = (rows * h * d_k) as u32;
    Ok(out_s)
}

#[verified_engine::verified]
pub(super) fn record_layer_norm_rows<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    x_rm: TapeSlice,
    gamma: &[T],
    beta: &[T],
    eps: T,
    seq_len: usize,
    d_model: usize,
) -> Result<((TapeSlice, TapeSlice), TapeSlice), SymbolicError> {
    let g_s = tape.push_inputs(gamma)?;
    let b_s = tape.push_inputs(beta)?;
    // engine_linalg::nalgebra::Matrix::variance() divides by len() (population variance 1/d).
    let first = tape.layer_norm(
        TapeSlice {
            start: x_rm.start,
            len: d_model as u32,
        },
        g_s,
        b_s,
        eps,
        false,
    )?;
    for r in 1..seq_len {
        let row_in = TapeSlice {
            start: x_rm.start + (r * d_model) as u32,
            len: d_model as u32,
        };
        let _ = tape.layer_norm(row_in, g_s, b_s, eps, false)?;
    }
    let out = TapeSlice {
        start: first.start,
        len: (seq_len * d_model) as u32,
    };
    Ok(((g_s, b_s), out))
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn record_ffn_on_tape<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    x_rm: TapeSlice,
    w1_cm: &[T],
    b1: &[T],
    w2_cm: &[T],
    b2: &[T],
    seq_len: usize,
    d_model: usize,
    d_ff: usize,
) -> Result<(FfnTapeHandles, TapeSlice), SymbolicError> {
    let w1 = tape.push_inputs(w1_cm)?;
    let b1_s = tape.push_inputs(b1)?;
    let w2 = tape.push_inputs(w2_cm)?;
    let b2_s = tape.push_inputs(b2)?;

    let mut h_pre = TapeSlice { start: 0, len: 0 };
    for r in 0..seq_len {
        let row = TapeSlice {
            start: x_rm.start + (r * d_model) as u32,
            len: d_model as u32,
        };
        let z = tape.linear_row_major(w1, row, Some(b1_s), d_ff, d_model)?;
        if r == 0 {
            h_pre.start = z.start;
        }
    }
    h_pre.len = (seq_len * d_ff) as u32;
    let h_act = tape.relu_slice(h_pre)?;

    let mut out = TapeSlice { start: 0, len: 0 };
    for r in 0..seq_len {
        let row = TapeSlice {
            start: h_act.start + (r * d_ff) as u32,
            len: d_ff as u32,
        };
        let z = tape.linear_row_major(w2, row, Some(b2_s), d_model, d_ff)?;
        if r == 0 {
            out.start = z.start;
        }
    }
    out.len = (seq_len * d_model) as u32;
    Ok((
        FfnTapeHandles {
            w1,
            b1: b1_s,
            w2,
            b2: b2_s,
        },
        out,
    ))
}

#[verified_engine::verified]
pub(super) fn record_encoder_layer_f64<'a>(
    tape: &mut ReverseTape<'a, f64>,
    layer: &EncoderLayer<MultiHeadAttention, FeedForward, LayerNorm>,
    x_rm: TapeSlice,
    seq_len: usize,
) -> Result<(EncoderLayerTapeHandles, TapeSlice), SymbolicError> {
    let d_model = layer.self_attn.d_model();
    let h = layer.self_attn.h();
    let d_ff = layer.feed_forward.b1.len();
    let l_sa = &layer.self_attn;
    let l_ff = &layer.feed_forward;
    let (self_attn, attn_out) = record_mha_on_tape(
        tape,
        x_rm,
        x_rm,
        x_rm,
        l_sa.w_q.as_slice(),
        l_sa.w_k.as_slice(),
        l_sa.w_v.as_slice(),
        l_sa.w_o.as_slice(),
        seq_len,
        seq_len,
        d_model,
        h,
    )?;
    let res1 = tape.add_slices(x_rm, attn_out)?;
    let (norm1, normed1) = record_layer_norm_rows(
        tape,
        res1,
        layer.norm1.gamma().as_slice(),
        layer.norm1.beta().as_slice(),
        layer.norm1.epsilon(),
        seq_len,
        d_model,
    )?;
    let (ffn, ff_out) = record_ffn_on_tape(
        tape,
        normed1,
        l_ff.w1.as_slice(),
        l_ff.b1.as_slice(),
        l_ff.w2.as_slice(),
        l_ff.b2.as_slice(),
        seq_len,
        d_model,
        d_ff,
    )?;
    let res2 = tape.add_slices(normed1, ff_out)?;
    let (norm2, out) = record_layer_norm_rows(
        tape,
        res2,
        layer.norm2.gamma().as_slice(),
        layer.norm2.beta().as_slice(),
        layer.norm2.epsilon(),
        seq_len,
        d_model,
    )?;
    Ok((
        EncoderLayerTapeHandles {
            self_attn,
            norm1,
            ffn,
            norm2,
        },
        out,
    ))
}

#[verified_engine::verified]
pub(super) fn alloc_causal_mask<'a>(
    cursor: &mut math_memory::ByteCursor<'a>,
    seq_tgt: usize,
) -> Result<&'a [f64], SymbolicError> {
    let mask = cursor.alloc_slice::<f64>(seq_tgt * seq_tgt)?;
    for r in 0..seq_tgt {
        for c in 0..seq_tgt {
            let idx = math_commons::math_kernel::types::flatten_2d_index(c, r, seq_tgt);
            mask[idx] = if c > r { f64::NEG_INFINITY } else { 0.0 };
        }
    }
    Ok(mask)
}
