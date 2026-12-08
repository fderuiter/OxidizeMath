// [cite:engine_pde]
use crate::error::PdeError;
use crate::fused_stepper::{subslice_dst, subslice_src, trim_dst, trim_src};
use crate::stencil::StencilOperators;

#[inline(always)]
fn eval_1d_cell<const N: usize, F>(
    idx: usize,
    prev: [f64; N],
    curr: [f64; N],
    next: [f64; N],
    scale: f64,
    ops: &StencilOperators,
    op: &mut F,
) -> [f64; N]
where
    F: FnMut(usize, [f64; N], [f64; N], [f64; N], &StencilOperators) -> [f64; N],
{
    let rhs = op(idx, prev, curr, next, ops);
    core::array::from_fn(|s| curr[s] + scale * rhs[s])
}

/// Applies a 1D coupled Neumann stencil pass with peeled boundary endpoints and a branchless interior loop.
#[verified_engine::verified]
pub(super) fn try_step_1d_coupled_neumann_impl<const N: usize, F>(
    ops: &StencilOperators,
    n: usize,
    src: [&[f64]; N],
    dst: [&mut [f64]; N],
    dt: f64,
    dir: f64,
    mut op: F,
) -> Result<(), PdeError>
where
    F: FnMut(usize, [f64; N], [f64; N], [f64; N], &StencilOperators) -> [f64; N],
{
    debug_assert!(*ops.dx > 0.0);
    if n == 0 {
        return Ok(());
    }
    let src = trim_src(src, n)?;
    let mut dst = trim_dst(dst, n)?;
    let scale = dir * dt;

    let right_idx = usize::from(n > 1);
    let curr0 = core::array::from_fn(|s| src[s][0]);
    let next0 = core::array::from_fn(|s| src[s][right_idx]);
    let out0 = eval_1d_cell(0, curr0, curr0, next0, scale, ops, &mut op);
    for s in 0..N {
        dst[s][0] = out0[s];
    }

    if n > 2 {
        let inner = n - 2;
        let left = subslice_src(&src, 0, inner)?;
        let mid = subslice_src(&src, 1, inner + 1)?;
        let right = subslice_src(&src, 2, inner + 2)?;
        let out = subslice_dst(&mut dst, 1, inner + 1)?;
        for k in 0..inner {
            let prev = core::array::from_fn(|s| left[s][k]);
            let curr = core::array::from_fn(|s| mid[s][k]);
            let next = core::array::from_fn(|s| right[s][k]);
            let updated = eval_1d_cell(k + 1, prev, curr, next, scale, ops, &mut op);
            for s in 0..N {
                out[s][k] = updated[s];
            }
        }
    }

    if n > 1 {
        let last = n - 1;
        let prev_last = core::array::from_fn(|s| src[s][last - 1]);
        let curr_last = core::array::from_fn(|s| src[s][last]);
        let out_last = eval_1d_cell(last, prev_last, curr_last, curr_last, scale, ops, &mut op);
        for s in 0..N {
            dst[s][last] = out_last[s];
        }
    }
    Ok(())
}
