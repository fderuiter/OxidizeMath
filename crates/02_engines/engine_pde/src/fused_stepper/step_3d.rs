// [cite:engine_pde]
use crate::error::PdeError;
use crate::fused_stepper::{checked_grid_3d, subslice_dst, subslice_src, trim_dst, trim_src};
use crate::stencil::{StencilNeighbors3D, StencilOperators};

struct RowViews3D<'a, const N: usize> {
    mid: [&'a [f64]; N],
    ym: [&'a [f64]; N],
    yp: [&'a [f64]; N],
    zm: [&'a [f64]; N],
    zp: [&'a [f64]; N],
}

#[inline(always)]
fn eval_3d_cell<const N: usize, F>(
    idx: usize,
    curr: [f64; N],
    neighbors: StencilNeighbors3D<N>,
    scale: f64,
    ops: &StencilOperators,
    op: &mut F,
) -> [f64; N]
where
    F: FnMut(usize, [f64; N], StencilNeighbors3D<N>, &StencilOperators) -> [f64; N],
{
    let rhs = op(idx, curr, neighbors, ops);
    core::array::from_fn(|s| curr[s] + scale * rhs[s])
}

#[inline]
fn step_3d_row_interior<const N: usize, F>(
    row_offset: usize,
    inner: usize,
    rows: &RowViews3D<'_, N>,
    dst_row: &mut [&mut [f64]; N],
    scale: f64,
    ops: &StencilOperators,
    op: &mut F,
) -> Result<(), PdeError>
where
    F: FnMut(usize, [f64; N], StencilNeighbors3D<N>, &StencilOperators) -> [f64; N],
{
    let xm = subslice_src(&rows.mid, 0, inner)?;
    let mid = subslice_src(&rows.mid, 1, inner + 1)?;
    let xp = subslice_src(&rows.mid, 2, inner + 2)?;
    let ym = subslice_src(&rows.ym, 1, inner + 1)?;
    let yp = subslice_src(&rows.yp, 1, inner + 1)?;
    let zm = subslice_src(&rows.zm, 1, inner + 1)?;
    let zp = subslice_src(&rows.zp, 1, inner + 1)?;
    let out = subslice_dst(dst_row, 1, inner + 1)?;
    for k in 0..inner {
        let curr = core::array::from_fn(|s| mid[s][k]);
        let neighbors = StencilNeighbors3D {
            xm: core::array::from_fn(|s| xm[s][k]),
            xp: core::array::from_fn(|s| xp[s][k]),
            ym: core::array::from_fn(|s| ym[s][k]),
            yp: core::array::from_fn(|s| yp[s][k]),
            zm: core::array::from_fn(|s| zm[s][k]),
            zp: core::array::from_fn(|s| zp[s][k]),
        };
        let updated = eval_3d_cell(row_offset + 1 + k, curr, neighbors, scale, ops, op);
        for s in 0..N {
            out[s][k] = updated[s];
        }
    }
    Ok(())
}

#[inline]
fn step_3d_row<const N: usize, F>(
    row_offset: usize,
    width: usize,
    rows: &RowViews3D<'_, N>,
    mut dst_row: [&mut [f64]; N],
    scale: f64,
    ops: &StencilOperators,
    op: &mut F,
) -> Result<(), PdeError>
where
    F: FnMut(usize, [f64; N], StencilNeighbors3D<N>, &StencilOperators) -> [f64; N],
{
    let r0 = usize::from(width > 1);
    let c0 = core::array::from_fn(|s| rows.mid[s][0]);
    let nb0 = StencilNeighbors3D {
        xm: c0,
        xp: core::array::from_fn(|s| rows.mid[s][r0]),
        ym: core::array::from_fn(|s| rows.ym[s][0]),
        yp: core::array::from_fn(|s| rows.yp[s][0]),
        zm: core::array::from_fn(|s| rows.zm[s][0]),
        zp: core::array::from_fn(|s| rows.zp[s][0]),
    };
    let out0 = eval_3d_cell(row_offset, c0, nb0, scale, ops, op);
    for s in 0..N {
        dst_row[s][0] = out0[s];
    }

    if width > 2 {
        step_3d_row_interior(row_offset, width - 2, rows, &mut dst_row, scale, ops, op)?;
    }

    if width > 1 {
        let last = width - 1;
        let c_last = core::array::from_fn(|s| rows.mid[s][last]);
        let nb_last = StencilNeighbors3D {
            xm: core::array::from_fn(|s| rows.mid[s][last - 1]),
            xp: c_last,
            ym: core::array::from_fn(|s| rows.ym[s][last]),
            yp: core::array::from_fn(|s| rows.yp[s][last]),
            zm: core::array::from_fn(|s| rows.zm[s][last]),
            zp: core::array::from_fn(|s| rows.zp[s][last]),
        };
        let out_last = eval_3d_cell(row_offset + last, c_last, nb_last, scale, ops, op);
        for s in 0..N {
            dst_row[s][last] = out_last[s];
        }
    }
    Ok(())
}

/// Applies a 3D 7-point coupled Neumann stencil pass with clamped slab/row views and peeled X boundaries.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn try_step_3d_coupled_neumann_impl<const N: usize, F>(
    ops: &StencilOperators,
    dim: (usize, usize, usize),
    src: [&[f64]; N],
    dst: [&mut [f64]; N],
    dt: f64,
    dir: f64,
    mut op: F,
) -> Result<(), PdeError>
where
    F: FnMut(usize, [f64; N], StencilNeighbors3D<N>, &StencilOperators) -> [f64; N],
{
    let (width, height, depth) = dim;
    debug_assert!(*ops.dz > 0.0);
    let (slice_stride, total) = checked_grid_3d(width, height, depth)?;
    if total == 0 {
        return Ok(());
    }
    let src = trim_src(src, total)?;
    let mut dst = trim_dst(dst, total)?;
    let scale = dir * dt;

    for z in 0..depth {
        let slab_offset = z * slice_stride;
        let zm_slab = if z > 0 {
            slab_offset - slice_stride
        } else {
            slab_offset
        };
        let zp_slab = if z + 1 < depth {
            slab_offset + slice_stride
        } else {
            slab_offset
        };
        for y in 0..height {
            let y_off = y * width;
            let row_offset = slab_offset + y_off;
            let ym_offset = if y > 0 {
                row_offset - width
            } else {
                row_offset
            };
            let yp_offset = if y + 1 < height {
                row_offset + width
            } else {
                row_offset
            };
            let rows = RowViews3D {
                mid: subslice_src(&src, row_offset, row_offset + width)?,
                ym: subslice_src(&src, ym_offset, ym_offset + width)?,
                yp: subslice_src(&src, yp_offset, yp_offset + width)?,
                zm: subslice_src(&src, zm_slab + y_off, zm_slab + y_off + width)?,
                zp: subslice_src(&src, zp_slab + y_off, zp_slab + y_off + width)?,
            };
            let dst_row = subslice_dst(&mut dst, row_offset, row_offset + width)?;
            step_3d_row(row_offset, width, &rows, dst_row, scale, ops, &mut op)?;
        }
    }
    Ok(())
}
