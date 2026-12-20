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

#[inline(always)]
#[verified_engine::verified]
fn step_d2q9_clean_row_slices(
    s: [&[f64]; 9],
    mut d: [&mut [f64]; 9],
    rho_row: &mut [f64],
    ux_row: &mut [f64],
    uy_row: &mut [f64],
    mut collide: impl FnMut([f64; 9]) -> ([f64; 9], f64, f64, f64),
) -> bool {
    let inner = rho_row.len();
    let s2: [&[[f64; 2]]; 9] = std::array::from_fn(|k| s[k].as_chunks::<2>().0);
    let (rho2, rho_rem) = rho_row.as_chunks_mut::<2>();
    let (ux2, ux_rem) = ux_row.as_chunks_mut::<2>();
    let (uy2, uy_rem) = uy_row.as_chunks_mut::<2>();
    let pairs = rho2.len();
    {
        let [d0, d1, d2, d3, d4, d5, d6, d7, d8] = &mut d;
        let dst2: [&mut [[f64; 2]]; 9] = [
            d0.as_chunks_mut::<2>().0,
            d1.as_chunks_mut::<2>().0,
            d2.as_chunks_mut::<2>().0,
            d3.as_chunks_mut::<2>().0,
            d4.as_chunks_mut::<2>().0,
            d5.as_chunks_mut::<2>().0,
            d6.as_chunks_mut::<2>().0,
            d7.as_chunks_mut::<2>().0,
            d8.as_chunks_mut::<2>().0,
        ];
        for p in 0..pairs {
            let [a0, b0] = s2[0][p];
            let [a1, b1] = s2[1][p];
            let [a2, b2] = s2[2][p];
            let [a3, b3] = s2[3][p];
            let [a4, b4] = s2[4][p];
            let [a5, b5] = s2[5][p];
            let [a6, b6] = s2[6][p];
            let [a7, b7] = s2[7][p];
            let [a8, b8] = s2[8][p];
            let (out0, r0, ux0, uy0) = collide([a0, a1, a2, a3, a4, a5, a6, a7, a8]);
            let (out1, r1, ux1, uy1) = collide([b0, b1, b2, b3, b4, b5, b6, b7, b8]);
            rho2[p] = [r0, r1];
            ux2[p] = [ux0, ux1];
            uy2[p] = [uy0, uy1];
            dst2[0][p] = [out0[0], out1[0]];
            dst2[1][p] = [out0[1], out1[1]];
            dst2[2][p] = [out0[2], out1[2]];
            dst2[3][p] = [out0[3], out1[3]];
            dst2[4][p] = [out0[4], out1[4]];
            dst2[5][p] = [out0[5], out1[5]];
            dst2[6][p] = [out0[6], out1[6]];
            dst2[7][p] = [out0[7], out1[7]];
            dst2[8][p] = [out0[8], out1[8]];
        }
    }
    if !rho_rem.is_empty() {
        let i = inner - 1;
        let (out, r, ux, uy) = collide([
            s[0][i], s[1][i], s[2][i], s[3][i], s[4][i], s[5][i], s[6][i], s[7][i], s[8][i],
        ]);
        rho_rem[0] = r;
        ux_rem[0] = ux;
        uy_rem[0] = uy;
        for k in 0..9 {
            d[k][i] = out[k];
        }
    }
    let mut finite_acc = 0.0;
    for ((&r, &vx), &vy) in rho_row.iter().zip(ux_row.iter()).zip(uy_row.iter()) {
        finite_acc += r + vx + vy;
    }
    finite_acc.is_finite()
}

#[inline(never)]
#[verified_engine::verified]
fn step_d2q9_clean_row_with<const Q: usize>(
    state: &mut LatticeState<Q>,
    y: usize,
    collide: impl FnMut([f64; 9]) -> ([f64; 9], f64, f64, f64),
) -> bool {
    let width = state.width;
    let cells = state.cells();
    let inner = width - 2;
    let row = flatten_2d_index(0, y, width);
    let prev = flatten_2d_index(0, y - 1, width);
    let next = flatten_2d_index(0, y + 1, width);
    let dst_start = row + 1;

    let f = &state.f[..9 * cells];
    let s = [
        &f[row + 1..row + 1 + inner],
        &f[cells + row..cells + row + inner],
        &f[2 * cells + prev + 1..2 * cells + prev + 1 + inner],
        &f[3 * cells + row + 2..3 * cells + row + 2 + inner],
        &f[4 * cells + next + 1..4 * cells + next + 1 + inner],
        &f[5 * cells + prev..5 * cells + prev + inner],
        &f[6 * cells + prev + 2..6 * cells + prev + 2 + inner],
        &f[7 * cells + next + 2..7 * cells + next + 2 + inner],
        &f[8 * cells + next..8 * cells + next + inner],
    ];

    let mut dst_planes = state.f_new[..9 * cells].chunks_exact_mut(cells);
    let d: [&mut [f64]; 9] = std::array::from_fn(|_| {
        &mut dst_planes.next().expect("D2Q9 requires 9 planes")[dst_start..dst_start + inner]
    });

    let rho_row = &mut state.rho[dst_start..dst_start + inner];
    let ux_row = &mut state.ux[dst_start..dst_start + inner];
    let uy_row = &mut state.uy[dst_start..dst_start + inner];
    step_d2q9_clean_row_slices(s, d, rho_row, ux_row, uy_row, collide)
}

#[verified_engine::verified]
fn step_d2q9_clean_row<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
    bgk_omega: Option<f64>,
    y: usize,
) -> bool {
    if let Some(omega) = bgk_omega {
        step_d2q9_clean_row_with(state, y, |mut p| {
            let (rho, ux, uy) = engine_pde::lbm::d2q9_bgk_collide_omega(&mut p, omega);
            (p, rho, ux, uy)
        })
    } else {
        step_d2q9_clean_row_with(state, y, |p| collide_d2q9_cell(collision_model, p))
    }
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

#[verified_engine::verified]
pub(super) fn step_d2q9_fused<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>>(
    state: &mut LatticeState<Q>,
    collision_model: &C,
) -> (f64, f64, bool) {
    let width = state.width;
    let height = state.height;
    let bgk_omega = collision_model.bgk_tau().map(|tau| 1.0 / tau);
    let mut f_drag = 0.0;
    let mut f_lift = 0.0;
    let mut all_finite = true;

    if width > 2 && height > 2 {
        for y in 1..height - 1 {
            let clean = !state.row_has_obstacle[y - 1]
                && !state.row_has_obstacle[y]
                && !state.row_has_obstacle[y + 1];
            if clean {
                all_finite &= step_d2q9_clean_row(state, collision_model, bgk_omega, y);
            } else {
                let (d, l, fin) = step_d2q9_obstacle_row(state, collision_model, bgk_omega, y);
                f_drag += d;
                f_lift += l;
                all_finite &= fin;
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
