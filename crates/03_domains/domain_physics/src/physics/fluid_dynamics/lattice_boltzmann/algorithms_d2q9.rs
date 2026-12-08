//! Specialized fused single-pass row-major SoA stepping kernels for `D2Q9`.

use super::super::model::{CollisionModel, D2Q9, Lattice2D};
use super::super::state::LatticeState;
use math_commons::math_kernel::types::flatten_2d_index;

#[inline(always)]
#[verified_engine::verified]
fn collide_d2q9_cell<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    collision_model: &C,
    p: [f64; 9],
) -> ([f64; 9], f64, f64, f64) {
    let local_rho = p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7] + p[8];
    let local_jx = (p[1] + p[5] + p[8]) - (p[3] + p[6] + p[7]);
    let local_jy = (p[2] + p[5] + p[6]) - (p[4] + p[7] + p[8]);
    let inv_rho = if local_rho > 0.0 {
        1.0 / local_rho
    } else {
        0.0
    };
    let local_ux = local_jx * inv_rho;
    let local_uy = local_jy * inv_rho;
    let mut cell = [0.0; Q];
    cell[..9].copy_from_slice(&p);
    collision_model.apply(&mut cell, local_rho, local_ux, local_uy);
    let out = [
        cell[0], cell[1], cell[2], cell[3], cell[4], cell[5], cell[6], cell[7], cell[8],
    ];
    (out, local_rho, local_ux, local_uy)
}

#[verified_engine::verified]
fn step_d2q9_clean_row<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    y: usize,
) -> bool {
    let width = state.width;
    let inner = width - 2;
    let row = flatten_2d_index(0, y, width);
    let prev = flatten_2d_index(0, y - 1, width);
    let next = flatten_2d_index(0, y + 1, width);

    let f: &[Vec<f64>; 9] = (&state.f[..]).try_into().expect("D2Q9 requires Q == 9");
    let f_new: &mut [Vec<f64>; 9] = (&mut state.f_new[..])
        .try_into()
        .expect("D2Q9 requires Q == 9");
    let [fn0, fn1, fn2, fn3, fn4, fn5, fn6, fn7, fn8] = f_new;

    let (s0, s1) = (&f[0][row + 1..row + 1 + inner], &f[1][row..row + inner]);
    let (s2, s3) = (
        &f[2][prev + 1..prev + 1 + inner],
        &f[3][row + 2..row + 2 + inner],
    );
    let (s4, s5) = (&f[4][next + 1..next + 1 + inner], &f[5][prev..prev + inner]);
    let (s6, s7) = (
        &f[6][prev + 2..prev + 2 + inner],
        &f[7][next + 2..next + 2 + inner],
    );
    let s8 = &f[8][next..next + inner];

    let dst = row + 1..row + 1 + inner;
    let (d0, d1, d2) = (
        &mut fn0[dst.clone()],
        &mut fn1[dst.clone()],
        &mut fn2[dst.clone()],
    );
    let (d3, d4, d5) = (
        &mut fn3[dst.clone()],
        &mut fn4[dst.clone()],
        &mut fn5[dst.clone()],
    );
    let (d6, d7, d8) = (
        &mut fn6[dst.clone()],
        &mut fn7[dst.clone()],
        &mut fn8[dst.clone()],
    );
    let rho_row = &mut state.rho[dst.clone()];
    let ux_row = &mut state.ux[dst.clone()];
    let uy_row = &mut state.uy[dst];

    let mut non_finite = false;
    for i in 0..inner {
        let p = [
            s0[i], s1[i], s2[i], s3[i], s4[i], s5[i], s6[i], s7[i], s8[i],
        ];
        let (out, local_rho, local_ux, local_uy) = collide_d2q9_cell(collision_model, p);
        rho_row[i] = local_rho;
        ux_row[i] = local_ux;
        uy_row[i] = local_uy;
        non_finite |= !(local_rho + local_ux + local_uy).is_finite();
        d0[i] = out[0];
        d1[i] = out[1];
        d2[i] = out[2];
        d3[i] = out[3];
        d4[i] = out[4];
        d5[i] = out[5];
        d6[i] = out[6];
        d7[i] = out[7];
        d8[i] = out[8];
    }
    !non_finite
}

#[inline(always)]
#[verified_engine::verified]
fn pull_d2q9_obstacle_cell<const Q: usize>(
    state: &LatticeState<Q>,
    idx: usize,
    prev_row: usize,
    row: usize,
    next_row: usize,
    x: usize,
) -> ([f64; 9], f64, f64) {
    let f = &state.f;
    let obs = &state.obstacles;
    let src = [
        row + x,
        row + x - 1,
        prev_row + x,
        row + x + 1,
        next_row + x,
        prev_row + x - 1,
        prev_row + x + 1,
        next_row + x + 1,
        next_row + x - 1,
    ];
    let opp = D2Q9::opposite_indices();
    const CX_F: [f64; 9] = [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0, -1.0, 1.0];
    const CY_F: [f64; 9] = [0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0];

    let mut p = [0.0; 9];
    let mut f_drag = 0.0;
    let mut f_lift = 0.0;
    for k in 0..9 {
        let s_idx = src[k];
        if obs[s_idx] {
            let out_k = opp[k];
            let bounce = f[out_k][idx];
            p[k] = bounce;
            f_drag += 2.0 * bounce * CX_F[out_k];
            f_lift += 2.0 * bounce * CY_F[out_k];
        } else {
            p[k] = f[k][s_idx];
        }
    }
    (p, f_drag, f_lift)
}

#[verified_engine::verified]
fn step_d2q9_obstacle_row<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    y: usize,
) -> (f64, f64, bool) {
    let width = state.width;
    let row = flatten_2d_index(0, y, width);
    let prev = flatten_2d_index(0, y - 1, width);
    let next = flatten_2d_index(0, y + 1, width);
    let mut f_drag = 0.0;
    let mut f_lift = 0.0;
    let mut finite_acc = 0.0;

    for x in 1..width - 1 {
        let idx = row + x;
        if state.obstacles[idx] {
            state.ux[idx] = 0.0;
            state.uy[idx] = 0.0;
            continue;
        }
        let (p, cell_drag, cell_lift) = pull_d2q9_obstacle_cell(state, idx, prev, row, next, x);
        f_drag += cell_drag;
        f_lift += cell_lift;
        let (out, local_rho, local_ux, local_uy) = collide_d2q9_cell(collision_model, p);
        state.rho[idx] = local_rho;
        state.ux[idx] = local_ux;
        state.uy[idx] = local_uy;
        finite_acc += local_rho + local_ux + local_uy;
        for (plane, &val) in state.f_new[..9].iter_mut().zip(&out) {
            plane[idx] = val;
        }
    }
    (f_drag, f_lift, finite_acc.is_finite())
}

#[verified_engine::verified]
fn step_d2q9_boundary_cell<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    x: usize,
    y: usize,
) -> bool {
    let width = state.width;
    let height = state.height;
    let idx = flatten_2d_index(x, y, width);
    if state.obstacles[idx] {
        state.ux[idx] = 0.0;
        state.uy[idx] = 0.0;
        return true;
    }
    let cx = D2Q9::directions_x();
    let cy = D2Q9::directions_y();
    let opp = D2Q9::opposite_indices();
    let mut p = [0.0; 9];

    for k in 0..9 {
        let mut src_x = x as isize - cx[k] as isize;
        let src_y = y as isize - cy[k] as isize;
        if src_x < 0 {
            src_x += width as isize;
        } else if src_x >= width as isize {
            src_x -= width as isize;
        }
        if src_y < 0 || src_y >= height as isize {
            p[k] = state.f[opp[k]][idx];
        } else {
            let src_idx = flatten_2d_index(src_x as usize, src_y as usize, width);
            p[k] = if state.obstacles[src_idx] {
                state.f[opp[k]][idx]
            } else {
                state.f[k][src_idx]
            };
        }
    }
    let (out, local_rho, local_ux, local_uy) = collide_d2q9_cell(collision_model, p);
    state.rho[idx] = local_rho;
    state.ux[idx] = local_ux;
    state.uy[idx] = local_uy;
    for (plane, &val) in state.f_new[..9].iter_mut().zip(&out) {
        plane[idx] = val;
    }
    (local_rho + local_ux + local_uy).is_finite()
}

#[verified_engine::verified]
pub(super) fn step_d2q9_fused<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
) -> (f64, f64, bool) {
    let width = state.width;
    let height = state.height;
    let mut f_drag = 0.0;
    let mut f_lift = 0.0;
    let mut all_finite = true;

    if width > 2 && height > 2 {
        for y in 1..height - 1 {
            let clean = !state.row_has_obstacle[y - 1]
                && !state.row_has_obstacle[y]
                && !state.row_has_obstacle[y + 1];
            if clean {
                all_finite &= step_d2q9_clean_row(state, collision_model, y);
            } else {
                let (d, l, fin) = step_d2q9_obstacle_row(state, collision_model, y);
                f_drag += d;
                f_lift += l;
                all_finite &= fin;
            }
        }
    }

    for y in [0, height - 1] {
        for x in 0..width {
            all_finite &= step_d2q9_boundary_cell(state, collision_model, x, y);
        }
    }
    for y in 1..height.saturating_sub(1) {
        for x in [0, width - 1] {
            all_finite &= step_d2q9_boundary_cell(state, collision_model, x, y);
        }
    }
    (f_drag, f_lift, all_finite)
}
