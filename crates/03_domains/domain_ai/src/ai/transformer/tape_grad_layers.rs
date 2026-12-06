//! Internal head-slicing, layer-norm, and feed-forward Wengert tape helpers for [`super::tape_grad`].

// [cite:algorithmic_information_rust]
// [cite:engine_symbolic]

use super::FfnTapeHandles;
use engine_symbolic::{ReverseTape, SymbolicError, TapeSlice};
use math_scalars::RealField;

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
    // nalgebra::Matrix::variance() divides by len() (population variance 1/d).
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
