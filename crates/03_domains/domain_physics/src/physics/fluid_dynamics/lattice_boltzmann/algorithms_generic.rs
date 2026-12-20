//! Generic `Lattice2D` fused single-pass row-major SoA stepping fallback without inner-loop `i32` casts.

use super::super::model::{CollisionModel, Lattice2D};
use super::super::state::LatticeState;
use math_commons::math_kernel::types::flatten_2d_index;

struct GenericStencil<const Q: usize> {
    cx: [isize; Q],
    cy: [isize; Q],
    cx_f: [f64; Q],
    cy_f: [f64; Q],
    opp: [usize; Q],
}

impl<const Q: usize> GenericStencil<Q> {
    #[verified_engine::verified]
    fn from_lattice<L: Lattice2D<Q>>() -> Self {
        let dx = L::directions_x();
        let dy = L::directions_y();
        Self {
            cx: std::array::from_fn(|k| dx[k] as isize),
            cy: std::array::from_fn(|k| dy[k] as isize),
            cx_f: std::array::from_fn(|k| f64::from(dx[k])),
            cy_f: std::array::from_fn(|k| f64::from(dy[k])),
            opp: L::opposite_indices(),
        }
    }
}

#[inline(always)]
#[verified_engine::verified]
fn collide_and_store_generic<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    stencil: &GenericStencil<Q>,
    idx: usize,
    mut cell: [f64; Q],
) -> f64 {
    let mut local_rho = 0.0;
    let mut local_jx = 0.0;
    let mut local_jy = 0.0;
    for (k, &val) in cell.iter().enumerate() {
        local_rho += val;
        local_jx += val * stencil.cx_f[k];
        local_jy += val * stencil.cy_f[k];
    }
    let (local_ux, local_uy) = if local_rho > 0.0 {
        let inv_rho = 1.0 / local_rho;
        (local_jx * inv_rho, local_jy * inv_rho)
    } else {
        (0.0, 0.0)
    };
    state.rho[idx] = local_rho;
    state.ux[idx] = local_ux;
    state.uy[idx] = local_uy;
    collision_model.apply(&mut cell, local_rho, local_ux, local_uy);
    let cells = state.cells();
    for (k, val) in cell.into_iter().enumerate() {
        state.f_new[flatten_2d_index(idx, k, cells)] = val;
    }
    local_rho + local_ux + local_uy
}

#[verified_engine::verified]
fn step_generic_interior_row<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    stencil: &GenericStencil<Q>,
    y: usize,
) -> (f64, f64, bool) {
    let width = state.width;
    let cells = state.cells();
    let row = flatten_2d_index(0, y, width);
    let clean = !state.row_has_obstacle[y - 1]
        && !state.row_has_obstacle[y]
        && !state.row_has_obstacle[y + 1];
    let mut f_drag = 0.0;
    let mut f_lift = 0.0;
    let mut finite_acc = 0.0;

    for x in 1..width - 1 {
        let idx = row + x;
        if !clean && state.obstacles[idx] {
            state.ux[idx] = 0.0;
            state.uy[idx] = 0.0;
            continue;
        }
        let mut cell = [0.0; Q];
        for (k, slot) in cell.iter_mut().enumerate() {
            let py = (y as isize - stencil.cy[k]) as usize;
            let px = (x as isize - stencil.cx[k]) as usize;
            let src_idx = flatten_2d_index(px, py, width);
            if !clean && state.obstacles[src_idx] {
                let out_k = stencil.opp[k];
                let bounce = state.f[flatten_2d_index(idx, out_k, cells)];
                *slot = bounce;
                f_drag += 2.0 * bounce * stencil.cx_f[out_k];
                f_lift += 2.0 * bounce * stencil.cy_f[out_k];
            } else {
                *slot = state.f[flatten_2d_index(src_idx, k, cells)];
            }
        }
        finite_acc += collide_and_store_generic(state, collision_model, stencil, idx, cell);
    }
    (f_drag, f_lift, finite_acc.is_finite())
}

#[verified_engine::verified]
fn step_generic_boundary_cell<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    stencil: &GenericStencil<Q>,
    x: usize,
    y: usize,
) -> bool {
    let width = state.width;
    let height = state.height;
    let cells = state.cells();
    let idx = flatten_2d_index(x, y, width);
    if state.obstacles[idx] {
        state.ux[idx] = 0.0;
        state.uy[idx] = 0.0;
        return true;
    }
    let mut cell = [0.0; Q];
    for (k, slot) in cell.iter_mut().enumerate() {
        let mut src_x = x as isize - stencil.cx[k];
        let src_y = y as isize - stencil.cy[k];
        if src_x < 0 {
            src_x += width as isize;
        } else if src_x >= width as isize {
            src_x -= width as isize;
        }
        if src_y < 0 || src_y >= height as isize {
            *slot = state.f[flatten_2d_index(idx, stencil.opp[k], cells)];
        } else {
            let src_idx = flatten_2d_index(src_x as usize, src_y as usize, width);
            *slot = if state.obstacles[src_idx] {
                state.f[flatten_2d_index(idx, stencil.opp[k], cells)]
            } else {
                state.f[flatten_2d_index(src_idx, k, cells)]
            };
        }
    }
    collide_and_store_generic(state, collision_model, stencil, idx, cell).is_finite()
}

#[verified_engine::verified]
pub(super) fn step_generic_fused<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
) -> (f64, f64, bool) {
    let width = state.width;
    let height = state.height;
    let stencil = GenericStencil::<Q>::from_lattice::<L>();
    let mut f_drag = 0.0;
    let mut f_lift = 0.0;
    let mut all_finite = true;

    if width > 2 && height > 2 {
        for y in 1..height - 1 {
            let (d, l, fin) = step_generic_interior_row(state, collision_model, &stencil, y);
            f_drag += d;
            f_lift += l;
            all_finite &= fin;
        }
    }
    for y in [0, height - 1] {
        for x in 0..width {
            all_finite &= step_generic_boundary_cell(state, collision_model, &stencil, x, y);
        }
    }
    for y in 1..height.saturating_sub(1) {
        for x in [0, width - 1] {
            all_finite &= step_generic_boundary_cell(state, collision_model, &stencil, x, y);
        }
    }
    (f_drag, f_lift, all_finite)
}
