// [cite:engine_pde]
//! `#![no_std]` zero-allocation 4-wide (`[f64; 4]`) D2Q9 BGK clean-row streaming and collision
//! kernels shared by [`crate::lbm::D2Q9BgkStepper`] and domain-tier solvers.

use crate::lbm::{
    D2Q9_CX, D2Q9_CY, D2Q9_OPPOSITE, LbmBoundaryY, d2q9_bgk_collide_omega,
    d2q9_bgk_collide_with_forcing,
};
use math_commons::math_kernel::types::flatten_2d_index;

#[inline(always)]
fn macroscopic_4(f: [[f64; 4]; 9]) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut rho = [0.0; 4];
    let mut ux = [0.0; 4];
    let mut uy = [0.0; 4];
    for l in 0..4 {
        let r =
            f[0][l] + f[1][l] + f[2][l] + f[3][l] + f[4][l] + f[5][l] + f[6][l] + f[7][l] + f[8][l];
        let jx = (f[1][l] + f[5][l] + f[8][l]) - (f[3][l] + f[6][l] + f[7][l]);
        let jy = (f[2][l] + f[5][l] + f[6][l]) - (f[4][l] + f[7][l] + f[8][l]);
        let pos = if r > 0.0 { 1.0 } else { 0.0 };
        let safe = if r > f64::MIN_POSITIVE {
            r
        } else {
            f64::MIN_POSITIVE
        };
        let inv_r = pos / safe;
        rho[l] = r * pos;
        ux[l] = jx * inv_r;
        uy[l] = jy * inv_r;
    }
    (rho, ux, uy)
}

#[inline(always)]
fn relax_pair_4(
    fa: [f64; 4],
    fb: [f64; 4],
    u2_term: [f64; 4],
    rho_w: [f64; 4],
    dir_u: [f64; 4],
    one_minus_omega: f64,
) -> ([f64; 4], [f64; 4]) {
    let mut oa = [0.0; 4];
    let mut ob = [0.0; 4];
    for l in 0..4 {
        let du = dir_u[l];
        let du3 = 3.0 * du;
        let e = u2_term[l] + 4.5 * du * du;
        oa[l] = one_minus_omega * fa[l] + rho_w[l] * (e + du3);
        ob[l] = one_minus_omega * fb[l] + rho_w[l] * (e - du3);
    }
    (oa, ob)
}

#[inline(always)]
fn split_src_planes(f_src: &[f64], cells: usize) -> [&[f64]; 9] {
    let (p0, r) = f_src.split_at(cells);
    let (p1, r) = r.split_at(cells);
    let (p2, r) = r.split_at(cells);
    let (p3, r) = r.split_at(cells);
    let (p4, r) = r.split_at(cells);
    let (p5, r) = r.split_at(cells);
    let (p6, r) = r.split_at(cells);
    let (p7, p8) = r.split_at(cells);
    [p0, p1, p2, p3, p4, p5, p6, p7, p8]
}

#[inline(always)]
fn split_dst_planes(f_dst: &mut [f64], cells: usize) -> [&mut [f64]; 9] {
    let (p0, r) = f_dst.split_at_mut(cells);
    let (p1, r) = r.split_at_mut(cells);
    let (p2, r) = r.split_at_mut(cells);
    let (p3, r) = r.split_at_mut(cells);
    let (p4, r) = r.split_at_mut(cells);
    let (p5, r) = r.split_at_mut(cells);
    let (p6, r) = r.split_at_mut(cells);
    let (p7, p8) = r.split_at_mut(cells);
    [p0, p1, p2, p3, p4, p5, p6, p7, p8]
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_clean_row_chunks(
    s: [&[[f64; 4]]; 9],
    d: &mut [&mut [[f64; 4]]; 9],
    rho_c: &mut [[f64; 4]],
    ux_c: &mut [[f64; 4]],
    uy_c: &mut [[f64; 4]],
    omega: f64,
    one_minus_omega: f64,
) -> f64 {
    let chunks = rho_c.len();
    let mut finite_acc = [0.0; 4];
    for c in 0..chunks {
        let (f0, f1, f2) = (s[0][c], s[1][c], s[2][c]);
        let (f3, f4, f5) = (s[3][c], s[4][c], s[5][c]);
        let (f6, f7, f8) = (s[6][c], s[7][c], s[8][c]);
        let (rho, ux, uy) = macroscopic_4([f0, f1, f2, f3, f4, f5, f6, f7, f8]);
        rho_c[c] = rho;
        ux_c[c] = ux;
        uy_c[c] = uy;

        let mut u2_term = [0.0; 4];
        let mut rho_ws = [0.0; 4];
        let mut rho_wd = [0.0; 4];
        let mut o0 = [0.0; 4];
        let mut d5 = [0.0; 4];
        let mut d6 = [0.0; 4];
        for l in 0..4 {
            finite_acc[l] += rho[l] + ux[l] + uy[l];
            let u2 = 1.0 - 1.5 * (ux[l] * ux[l] + uy[l] * uy[l]);
            let rw = rho[l] * omega;
            u2_term[l] = u2;
            rho_ws[l] = rw * (1.0 / 9.0);
            rho_wd[l] = rw * (1.0 / 36.0);
            o0[l] = one_minus_omega * f0[l] + (rw * (4.0 / 9.0)) * u2;
            d5[l] = ux[l] + uy[l];
            d6[l] = uy[l] - ux[l];
        }
        d[0][c] = o0;
        let (o1, o3) = relax_pair_4(f1, f3, u2_term, rho_ws, ux, one_minus_omega);
        d[1][c] = o1;
        d[3][c] = o3;
        let (o2, o4) = relax_pair_4(f2, f4, u2_term, rho_ws, uy, one_minus_omega);
        d[2][c] = o2;
        d[4][c] = o4;
        let (o5, o7) = relax_pair_4(f5, f7, u2_term, rho_wd, d5, one_minus_omega);
        d[5][c] = o5;
        d[7][c] = o7;
        let (o6, o8) = relax_pair_4(f6, f8, u2_term, rho_wd, d6, one_minus_omega);
        d[6][c] = o6;
        d[8][c] = o8;
    }
    finite_acc[0] + finite_acc[1] + finite_acc[2] + finite_acc[3]
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_clean_row_core(
    width: usize,
    y: usize,
    omega: f64,
    one_minus_omega: f64,
    sp: [&[f64]; 9],
    dp: &mut [&mut [f64]; 9],
    rho_out: &mut [f64],
    ux_out: &mut [f64],
    uy_out: &mut [f64],
) -> bool {
    let inner = width - 2;
    let row = y * width;
    let prev = row - width;
    let next = row + width;
    let dst_start = row + 1;
    let vec_len = (inner / 4) * 4;
    let dst_end = dst_start + vec_len;
    let s_off = [
        row + 1,
        row,
        prev + 1,
        row + 2,
        next + 1,
        prev,
        prev + 2,
        next + 2,
        next,
    ];

    let s_chunks = core::array::from_fn(|k| sp[k][s_off[k]..s_off[k] + vec_len].as_chunks::<4>().0);
    let mut tail_acc = {
        let [d0, d1, d2, d3, d4, d5, d6, d7, d8] = dp;
        let mut d_chunks = [
            d0[dst_start..dst_end].as_chunks_mut::<4>().0,
            d1[dst_start..dst_end].as_chunks_mut::<4>().0,
            d2[dst_start..dst_end].as_chunks_mut::<4>().0,
            d3[dst_start..dst_end].as_chunks_mut::<4>().0,
            d4[dst_start..dst_end].as_chunks_mut::<4>().0,
            d5[dst_start..dst_end].as_chunks_mut::<4>().0,
            d6[dst_start..dst_end].as_chunks_mut::<4>().0,
            d7[dst_start..dst_end].as_chunks_mut::<4>().0,
            d8[dst_start..dst_end].as_chunks_mut::<4>().0,
        ];
        step_clean_row_chunks(
            s_chunks,
            &mut d_chunks,
            rho_out[dst_start..dst_end].as_chunks_mut::<4>().0,
            ux_out[dst_start..dst_end].as_chunks_mut::<4>().0,
            uy_out[dst_start..dst_end].as_chunks_mut::<4>().0,
            omega,
            one_minus_omega,
        )
    };

    for i in vec_len..inner {
        let mut p = core::array::from_fn(|k| sp[k][s_off[k] + i]);
        let (rho, ux, uy) = d2q9_bgk_collide_omega(&mut p, omega);
        let dst_idx = dst_start + i;
        rho_out[dst_idx] = rho;
        ux_out[dst_idx] = ux;
        uy_out[dst_idx] = uy;
        tail_acc += rho + ux + uy;
        for k in 0..9 {
            dp[k][dst_idx] = p[k];
        }
    }
    tail_acc.is_finite()
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_clean_rows_loop(
    width: usize,
    cells: usize,
    y_start: usize,
    y_end: usize,
    omega: f64,
    f_src: &[f64],
    f_dst: &mut [f64],
    rho_out: &mut [f64],
    ux_out: &mut [f64],
    uy_out: &mut [f64],
) -> bool {
    let sp = split_src_planes(f_src, cells);
    let mut dp = split_dst_planes(f_dst, cells);
    let one_minus_omega = 1.0 - omega;
    let mut all_finite = true;
    for y in y_start..y_end {
        all_finite &= step_clean_row_core(
            width,
            y,
            omega,
            one_minus_omega,
            sp,
            &mut dp,
            rho_out,
            ux_out,
            uy_out,
        );
    }
    all_finite
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn step_clean_rows_avx2_fma(
    width: usize,
    cells: usize,
    y_start: usize,
    y_end: usize,
    omega: f64,
    f_src: &[f64],
    f_dst: &mut [f64],
    rho_out: &mut [f64],
    ux_out: &mut [f64],
    uy_out: &mut [f64],
) -> bool {
    step_clean_rows_loop(
        width, cells, y_start, y_end, omega, f_src, f_dst, rho_out, ux_out, uy_out,
    )
}

/// Steps contiguous obstacle-free interior rows `y_start..y_end` (`x in 1..width - 1`) of a flat
/// SoA D2Q9 BGK lattice in a single 4-wide (`[f64; 4]`) pull-stream + collision pass.
///
/// Returns `true` when all updated macroscopic $(\rho, u_x, u_y)$ values across the processed
/// rows remain finite. Returns `true` immediately when `width <= 2`, `height <= 2`, or
/// `y_start >= y_end`.
///
/// # Panics
///
/// Panics if `y_start < 1`, `y_end >= height` (for non-empty ranges), `9 * width * height`
/// overflows `usize`, or any supplied buffer is smaller than its required flat SoA length.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn d2q9_bgk_step_clean_rows(
    width: usize,
    height: usize,
    y_start: usize,
    y_end: usize,
    omega: f64,
    f_src: &[f64],
    f_dst: &mut [f64],
    rho_out: &mut [f64],
    ux_out: &mut [f64],
    uy_out: &mut [f64],
) -> bool {
    if width <= 2 || height <= 2 || y_start >= y_end {
        return true;
    }
    assert!(
        y_start >= 1 && y_end < height,
        "D2Q9 clean-row range [{y_start}..{y_end}) must lie within interior rows 1..{}",
        height - 1
    );
    let cells = width
        .checked_mul(height)
        .expect("D2Q9 grid dimensions overflow");
    let total = cells
        .checked_mul(9)
        .expect("D2Q9 distribution buffer size overflow");
    assert!(
        f_src.len() >= total && f_dst.len() >= total,
        "D2Q9 distribution buffer too small"
    );
    assert!(
        rho_out.len() >= cells && ux_out.len() >= cells && uy_out.len() >= cells,
        "D2Q9 macroscopic buffer too small"
    );

    let f_src = &f_src[..total];
    let f_dst = &mut f_dst[..total];
    let rho_out = &mut rho_out[..cells];
    let ux_out = &mut ux_out[..cells];
    let uy_out = &mut uy_out[..cells];

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
        return unsafe {
            step_clean_rows_avx2_fma(
                width, cells, y_start, y_end, omega, f_src, f_dst, rho_out, ux_out, uy_out,
            )
        };
    }

    step_clean_rows_loop(
        width, cells, y_start, y_end, omega, f_src, f_dst, rho_out, ux_out, uy_out,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn pull_cell(
    f_src: &[f64],
    obstacles: Option<&[bool]>,
    width: usize,
    height: usize,
    cells: usize,
    x: usize,
    y: usize,
    boundary_y: LbmBoundaryY,
) -> ([f64; 9], f64, f64) {
    let idx = flatten_2d_index(x, y, width);
    let mut p = [0.0; 9];
    let mut drag = 0.0;
    let mut lift = 0.0;
    let wi = width as isize;
    let hi = height as isize;
    for k in 0..9 {
        let sx = (x as isize - D2Q9_CX[k] as isize).rem_euclid(wi) as usize;
        let raw_y = y as isize - D2Q9_CY[k] as isize;
        let out_of_y = raw_y < 0 || raw_y >= hi;
        if out_of_y && matches!(boundary_y, LbmBoundaryY::BounceBack) {
            p[k] = f_src[flatten_2d_index(idx, D2Q9_OPPOSITE[k], cells)];
        } else {
            let sy = raw_y.rem_euclid(hi) as usize;
            let s_idx = flatten_2d_index(sx, sy, width);
            if obstacles.is_some_and(|obs| obs[s_idx]) {
                let opp = D2Q9_OPPOSITE[k];
                let bounce = f_src[flatten_2d_index(idx, opp, cells)];
                p[k] = bounce;
                drag += 2.0 * bounce * (D2Q9_CX[opp] as f64);
                lift += 2.0 * bounce * (D2Q9_CY[opp] as f64);
            } else {
                p[k] = f_src[flatten_2d_index(s_idx, k, cells)];
            }
        }
    }
    (p, drag, lift)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_boundary_cell(
    f_src: &[f64],
    f_dst: &mut [f64],
    rho_out: &mut [f64],
    ux_out: &mut [f64],
    uy_out: &mut [f64],
    width: usize,
    height: usize,
    cells: usize,
    x: usize,
    y: usize,
    boundary_y: LbmBoundaryY,
    omega: f64,
) -> f64 {
    let idx = flatten_2d_index(x, y, width);
    let (mut p, _, _) = pull_cell(f_src, None, width, height, cells, x, y, boundary_y);
    let (rho, ux, uy) = d2q9_bgk_collide_omega(&mut p, omega);
    rho_out[idx] = rho;
    ux_out[idx] = ux;
    uy_out[idx] = uy;
    for (k, &val) in p.iter().enumerate() {
        f_dst[flatten_2d_index(idx, k, cells)] = val;
    }
    rho + ux + uy
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(crate) fn step_soa_clean_boundaries(
    width: usize,
    height: usize,
    cells: usize,
    omega: f64,
    boundary_y: LbmBoundaryY,
    f_src: &[f64],
    f_dst: &mut [f64],
    rho_out: &mut [f64],
    ux_out: &mut [f64],
    uy_out: &mut [f64],
) -> bool {
    let mut all_finite = true;
    for y in [0, height - 1] {
        let mut row_acc = 0.0;
        for x in 0..width {
            row_acc += step_boundary_cell(
                f_src, f_dst, rho_out, ux_out, uy_out, width, height, cells, x, y, boundary_y,
                omega,
            );
        }
        all_finite &= row_acc.is_finite();
    }
    for y in 1..height - 1 {
        let mut row_acc = 0.0;
        for x in [0, width - 1] {
            row_acc += step_boundary_cell(
                f_src, f_dst, rho_out, ux_out, uy_out, width, height, cells, x, y, boundary_y,
                omega,
            );
        }
        all_finite &= row_acc.is_finite();
    }
    all_finite
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(crate) fn step_soa_general(
    width: usize,
    height: usize,
    cells: usize,
    tau: f64,
    omega: f64,
    fx: f64,
    fy: f64,
    has_forcing: bool,
    boundary_y: LbmBoundaryY,
    f_src: &[f64],
    f_dst: &mut [f64],
    obstacles: Option<&[bool]>,
    rho_out: &mut [f64],
    ux_out: &mut [f64],
    uy_out: &mut [f64],
) -> (f64, f64, bool) {
    let mut drag = 0.0;
    let mut lift = 0.0;
    let mut all_finite = true;
    for y in 0..height {
        let mut row_finite_acc = 0.0;
        for x in 0..width {
            let idx = flatten_2d_index(x, y, width);
            if obstacles.is_some_and(|obs| obs[idx]) {
                rho_out[idx] = 0.0;
                ux_out[idx] = 0.0;
                uy_out[idx] = 0.0;
                continue;
            }
            let (mut p, cd, cl) =
                pull_cell(f_src, obstacles, width, height, cells, x, y, boundary_y);
            drag += cd;
            lift += cl;
            let (rho, ux, uy) = if has_forcing {
                d2q9_bgk_collide_with_forcing(&mut p, tau, fx, fy)
            } else {
                d2q9_bgk_collide_omega(&mut p, omega)
            };
            rho_out[idx] = rho;
            ux_out[idx] = ux;
            uy_out[idx] = uy;
            row_finite_acc += rho + ux + uy;
            for (k, &val) in p.iter().enumerate() {
                f_dst[flatten_2d_index(idx, k, cells)] = val;
            }
        }
        all_finite &= row_finite_acc.is_finite();
    }
    (drag, lift, all_finite)
}
