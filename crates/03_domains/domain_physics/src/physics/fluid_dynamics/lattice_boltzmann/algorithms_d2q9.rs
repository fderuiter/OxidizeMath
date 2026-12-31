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
    let (local_rho, local_ux, local_uy) = engine_pde::lbm::d2q9_macroscopic(&p);
    let mut cell = [0.0; Q];
    cell[..9].copy_from_slice(&p);
    collision_model.apply(&mut cell, local_rho, local_ux, local_uy);
    let out = [
        cell[0], cell[1], cell[2], cell[3], cell[4], cell[5], cell[6], cell[7], cell[8],
    ];
    (out, local_rho, local_ux, local_uy)
}

#[verified_engine::verified]
fn step_d2q9_clean_row_generic<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    cells: usize,
    y: usize,
) -> bool {
    let width = state.width;
    let inner = width - 2;
    let row = flatten_2d_index(0, y, width);
    let prev = flatten_2d_index(0, y - 1, width);
    let next = flatten_2d_index(0, y + 1, width);
    let dst_start = row + 1;
    let f = &state.f[..9 * cells];
    let f_new = &mut state.f_new[..9 * cells];
    let s_base = [
        row + 1,
        cells + row,
        2 * cells + prev + 1,
        3 * cells + row + 2,
        4 * cells + next + 1,
        5 * cells + prev,
        6 * cells + prev + 2,
        7 * cells + next + 2,
        8 * cells + next,
    ];
    let d_base = [
        dst_start,
        cells + dst_start,
        2 * cells + dst_start,
        3 * cells + dst_start,
        4 * cells + dst_start,
        5 * cells + dst_start,
        6 * cells + dst_start,
        7 * cells + dst_start,
        8 * cells + dst_start,
    ];
    let mut finite_acc = 0.0;
    for i in 0..inner {
        let p = [
            f[s_base[0] + i],
            f[s_base[1] + i],
            f[s_base[2] + i],
            f[s_base[3] + i],
            f[s_base[4] + i],
            f[s_base[5] + i],
            f[s_base[6] + i],
            f[s_base[7] + i],
            f[s_base[8] + i],
        ];
        let (out, r, ux, uy) = collide_d2q9_cell(collision_model, p);
        let dst_idx = dst_start + i;
        state.rho[dst_idx] = r;
        state.ux[dst_idx] = ux;
        state.uy[dst_idx] = uy;
        finite_acc += r + ux + uy;
        for k in 0..9 {
            f_new[d_base[k] + i] = out[k];
        }
    }
    finite_acc.is_finite()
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
    let cells = state.cells();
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
            let bounce = f[flatten_2d_index(idx, out_k, cells)];
            p[k] = bounce;
            f_drag += 2.0 * bounce * CX_F[out_k];
            f_lift += 2.0 * bounce * CY_F[out_k];
        } else {
            p[k] = f[flatten_2d_index(s_idx, k, cells)];
        }
    }
    (p, f_drag, f_lift)
}

#[verified_engine::verified]
fn step_d2q9_obstacle_row<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    bgk_omega: Option<f64>,
    y: usize,
) -> (f64, f64, bool) {
    let width = state.width;
    let cells = state.cells();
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
        let (mut p, cell_drag, cell_lift) = pull_d2q9_obstacle_cell(state, idx, prev, row, next, x);
        f_drag += cell_drag;
        f_lift += cell_lift;
        let (out, local_rho, local_ux, local_uy) = if let Some(omega) = bgk_omega {
            let (rho, ux, uy) = engine_pde::lbm::d2q9_bgk_collide_omega(&mut p, omega);
            (p, rho, ux, uy)
        } else {
            collide_d2q9_cell(collision_model, p)
        };
        state.rho[idx] = local_rho;
        state.ux[idx] = local_ux;
        state.uy[idx] = local_uy;
        finite_acc += local_rho + local_ux + local_uy;
        for (k, &val) in out.iter().enumerate() {
            state.f_new[flatten_2d_index(idx, k, cells)] = val;
        }
    }
    (f_drag, f_lift, finite_acc.is_finite())
}

#[verified_engine::verified]
fn step_d2q9_boundary_cell<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    bgk_omega: Option<f64>,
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
            p[k] = state.f[flatten_2d_index(idx, opp[k], cells)];
        } else {
            let src_idx = flatten_2d_index(src_x as usize, src_y as usize, width);
            p[k] = if state.obstacles[src_idx] {
                state.f[flatten_2d_index(idx, opp[k], cells)]
            } else {
                state.f[flatten_2d_index(src_idx, k, cells)]
            };
        }
    }
    let (out, local_rho, local_ux, local_uy) = if let Some(omega) = bgk_omega {
        let (rho, ux, uy) = engine_pde::lbm::d2q9_bgk_collide_omega(&mut p, omega);
        (p, rho, ux, uy)
    } else {
        collide_d2q9_cell(collision_model, p)
    };
    state.rho[idx] = local_rho;
    state.ux[idx] = local_ux;
    state.uy[idx] = local_uy;
    for (k, &val) in out.iter().enumerate() {
        state.f_new[flatten_2d_index(idx, k, cells)] = val;
    }
    (local_rho + local_ux + local_uy).is_finite()
}

#[inline(always)]
fn is_clean_row(row_has_obstacle: &[bool], y: usize) -> bool {
    !row_has_obstacle[y - 1] && !row_has_obstacle[y] && !row_has_obstacle[y + 1]
}

#[verified_engine::verified]
pub(super) fn step_d2q9_fused<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
) -> (f64, f64, bool) {
    let width = state.width;
    let height = state.height;
    let cells = state.cells();
    let f_len = 9 * cells;
    assert!(
        state.f.len() >= f_len && state.f_new.len() >= f_len,
        "D2Q9 distribution buffer too small"
    );
    assert!(
        state.rho.len() >= cells && state.ux.len() >= cells && state.uy.len() >= cells,
        "D2Q9 macroscopic buffer too small"
    );

    let bgk_omega = collision_model.bgk_tau().map(|tau| 1.0 / tau);
    let mut f_drag = 0.0;
    let mut f_lift = 0.0;
    let mut all_finite = true;

    if width > 2 && height > 2 {
        let mut y = 1;
        while y < height - 1 {
            if is_clean_row(&state.row_has_obstacle, y) {
                if let Some(omega) = bgk_omega {
                    let run_start = y;
                    while y < height - 1 && is_clean_row(&state.row_has_obstacle, y) {
                        y += 1;
                    }
                    all_finite &= engine_pde::lbm::d2q9_bgk_step_clean_rows(
                        width,
                        height,
                        run_start,
                        y,
                        omega,
                        &state.f,
                        &mut state.f_new,
                        &mut state.rho,
                        &mut state.ux,
                        &mut state.uy,
                    );
                } else {
                    all_finite &= step_d2q9_clean_row_generic(state, collision_model, cells, y);
                    y += 1;
                }
            } else {
                let (d, l, fin) = step_d2q9_obstacle_row(state, collision_model, bgk_omega, y);
                f_drag += d;
                f_lift += l;
                all_finite &= fin;
                y += 1;
            }
        }
    }

    for y in [0, height - 1] {
        for x in 0..width {
            all_finite &= step_d2q9_boundary_cell(state, collision_model, bgk_omega, x, y);
        }
    }
    for y in 1..height.saturating_sub(1) {
        for x in [0, width - 1] {
            all_finite &= step_d2q9_boundary_cell(state, collision_model, bgk_omega, x, y);
        }
    }
    (f_drag, f_lift, all_finite)
}
