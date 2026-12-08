// [cite:engine_pde]
use crate::error::PdeError;
use crate::fused_stepper::{checked_grid_2d, subslice_dst, subslice_src, trim_dst, trim_src};
use crate::stencil::StencilOperators;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_2d_cell<const N: usize, F>(
    idx: usize,
    curr: [f64; N],
    left: [f64; N],
    right: [f64; N],
    up: [f64; N],
    down: [f64; N],
    scale: f64,
    ops: &StencilOperators,
    op: &mut F,
) -> [f64; N]
where
    F: FnMut(
        usize,
        [f64; N],
        [f64; N],
        [f64; N],
        [f64; N],
        [f64; N],
        &StencilOperators,
    ) -> [f64; N],
{
    let rhs = op(idx, curr, left, right, up, down, ops);
    core::array::from_fn(|s| curr[s] + scale * rhs[s])
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_2d_row<const N: usize, F>(
    row_offset: usize,
    width: usize,
    up_row: [&[f64]; N],
    mid_row: [&[f64]; N],
    down_row: [&[f64]; N],
    mut dst_row: [&mut [f64]; N],
    scale: f64,
    ops: &StencilOperators,
    op: &mut F,
) -> Result<(), PdeError>
where
    F: FnMut(
        usize,
        [f64; N],
        [f64; N],
        [f64; N],
        [f64; N],
        [f64; N],
        &StencilOperators,
    ) -> [f64; N],
{
    let r0 = usize::from(width > 1);
    let c0 = core::array::from_fn(|s| mid_row[s][0]);
    let out0 = eval_2d_cell(
        row_offset,
        c0,
        c0,
        core::array::from_fn(|s| mid_row[s][r0]),
        core::array::from_fn(|s| up_row[s][0]),
        core::array::from_fn(|s| down_row[s][0]),
        scale,
        ops,
        op,
    );
    for s in 0..N {
        dst_row[s][0] = out0[s];
    }

    if width > 2 {
        let inner = width - 2;
        let left = subslice_src(&mid_row, 0, inner)?;
        let mid = subslice_src(&mid_row, 1, inner + 1)?;
        let right = subslice_src(&mid_row, 2, inner + 2)?;
        let up = subslice_src(&up_row, 1, inner + 1)?;
        let down = subslice_src(&down_row, 1, inner + 1)?;
        let out = subslice_dst(&mut dst_row, 1, inner + 1)?;
        for k in 0..inner {
            let updated = eval_2d_cell(
                row_offset + 1 + k,
                core::array::from_fn(|s| mid[s][k]),
                core::array::from_fn(|s| left[s][k]),
                core::array::from_fn(|s| right[s][k]),
                core::array::from_fn(|s| up[s][k]),
                core::array::from_fn(|s| down[s][k]),
                scale,
                ops,
                op,
            );
            for s in 0..N {
                out[s][k] = updated[s];
            }
        }
    }

    if width > 1 {
        let last = width - 1;
        let c_last = core::array::from_fn(|s| mid_row[s][last]);
        let out_last = eval_2d_cell(
            row_offset + last,
            c_last,
            core::array::from_fn(|s| mid_row[s][last - 1]),
            c_last,
            core::array::from_fn(|s| up_row[s][last]),
            core::array::from_fn(|s| down_row[s][last]),
            scale,
            ops,
            op,
        );
        for s in 0..N {
            dst_row[s][last] = out_last[s];
        }
    }
    Ok(())
}

/// Applies a 2D coupled Neumann stencil pass with clamped row views and peeled X boundaries.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn try_step_2d_coupled_neumann_impl<const N: usize, F>(
    ops: &StencilOperators,
    dim: (usize, usize),
    src: [&[f64]; N],
    dst: [&mut [f64]; N],
    dt: f64,
    dir: f64,
    mut op: F,
) -> Result<(), PdeError>
where
    F: FnMut(
        usize,
        [f64; N],
        [f64; N],
        [f64; N],
        [f64; N],
        [f64; N],
        &StencilOperators,
    ) -> [f64; N],
{
    let (width, height) = dim;
    debug_assert!(*ops.dx > 0.0 && *ops.dy > 0.0);
    let total = checked_grid_2d(width, height)?;
    if total == 0 {
        return Ok(());
    }
    let src = trim_src(src, total)?;
    let mut dst = trim_dst(dst, total)?;
    let scale = dir * dt;

    for y in 0..height {
        let row_offset = y * width;
        let up_offset = if y > 0 {
            row_offset - width
        } else {
            row_offset
        };
        let down_offset = if y + 1 < height {
            row_offset + width
        } else {
            row_offset
        };
        let up_row = subslice_src(&src, up_offset, up_offset + width)?;
        let mid_row = subslice_src(&src, row_offset, row_offset + width)?;
        let down_row = subslice_src(&src, down_offset, down_offset + width)?;
        let dst_row = subslice_dst(&mut dst, row_offset, row_offset + width)?;
        step_2d_row(
            row_offset, width, up_row, mid_row, down_row, dst_row, scale, ops, &mut op,
        )?;
    }
    Ok(())
}
