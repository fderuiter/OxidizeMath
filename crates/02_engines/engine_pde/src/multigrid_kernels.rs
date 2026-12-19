// [cite:engine_pde]
//! Internal `#![no_std]` smoothing, restriction, and prolongation kernels for
//! [`crate::multigrid::MultigridPoissonSolver`].

use math_commons::math_kernel::types::flatten_2d_index;
use math_scalars::GridBoundary;

#[inline]
pub(crate) const fn is_node_centered(bc: GridBoundary<f64>) -> bool {
    matches!(
        bc,
        GridBoundary::Dirichlet(_) | GridBoundary::SymmetricNeumann
    )
}

#[inline]
pub(crate) const fn can_coarsen(w: usize, h: usize, node_centered: bool) -> bool {
    if node_centered {
        w >= 5 && h >= 5 && (w - 1).is_multiple_of(2) && (h - 1).is_multiple_of(2)
    } else {
        w >= 4 && h >= 4 && w.is_multiple_of(2) && h.is_multiple_of(2)
    }
}

#[inline]
pub(crate) const fn coarse_dim(n: usize, node_centered: bool) -> usize {
    if node_centered {
        (n - 1) / 2 + 1
    } else {
        n / 2
    }
}

#[inline]
fn is_dirichlet_border(x: usize, y: usize, w: usize, h: usize) -> bool {
    x == 0 || x + 1 == w || y == 0 || y + 1 == h
}

/// One Red-Black Gauss-Seidel sweep for $-\nabla^2_h u = b$ on a `w x h` grid.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(crate) fn rb_gauss_seidel_sweep(
    u: &mut [f64],
    b: &[f64],
    w: usize,
    h: usize,
    inv_dx2: f64,
    inv_dy2: f64,
    bc: GridBoundary<f64>,
) {
    let diag = 2.0 * (inv_dx2 + inv_dy2);
    let inv_diag = 1.0 / diag;
    let dirichlet = bc.is_dirichlet();
    for parity in 0..2 {
        for y in 0..h {
            for x in 0..w {
                if (x + y) % 2 != parity {
                    continue;
                }
                if dirichlet && is_dirichlet_border(x, y, w, h) {
                    continue;
                }
                let (_, l, r, up, dn) = bc.sample_2d(u, w, h, x, y);
                let idx = flatten_2d_index(x, y, w);
                u[idx] = (b[idx] + inv_dx2 * (l + r) + inv_dy2 * (up + dn)) * inv_diag;
            }
        }
    }
}

/// Computes residual $r = b - (-\nabla^2_h u)$ and returns $\|r\|_2^2$.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(crate) fn compute_residual_2d(
    u: &[f64],
    b: &[f64],
    r: &mut [f64],
    w: usize,
    h: usize,
    inv_dx2: f64,
    inv_dy2: f64,
    bc: GridBoundary<f64>,
) -> f64 {
    let dirichlet = bc.is_dirichlet();
    let mut sum_sq = 0.0;
    for y in 0..h {
        for x in 0..w {
            let idx = flatten_2d_index(x, y, w);
            if dirichlet && is_dirichlet_border(x, y, w, h) {
                r[idx] = 0.0;
            } else {
                let (c, l, ri, up, dn) = bc.sample_2d(u, w, h, x, y);
                let neg_lap = -(inv_dx2 * (l - 2.0 * c + ri) + inv_dy2 * (up - 2.0 * c + dn));
                let res = b[idx] - neg_lap;
                r[idx] = res;
                sum_sq += res * res;
            }
        }
    }
    sum_sq
}

/// Restricts fine residual `r_f` (`wf x hf`) onto coarse RHS `b_c` (`wc x hc`).
#[verified_engine::verified]
pub(crate) fn restrict_2d(
    r_f: &[f64],
    b_c: &mut [f64],
    wf: usize,
    hf: usize,
    wc: usize,
    hc: usize,
    bc: GridBoundary<f64>,
) {
    if is_node_centered(bc) {
        restrict_node_centered(r_f, b_c, wf, hf, wc, hc, bc);
    } else {
        restrict_cell_centered(r_f, b_c, wf, wc, hc);
    }
}

#[verified_engine::verified]
fn restrict_node_centered(
    r_f: &[f64],
    b_c: &mut [f64],
    wf: usize,
    hf: usize,
    wc: usize,
    hc: usize,
    bc: GridBoundary<f64>,
) {
    let dirichlet = bc.is_dirichlet();
    for yc in 0..hc {
        let yf = 2 * yc;
        for xc in 0..wc {
            let xf = 2 * xc;
            let ic = flatten_2d_index(xc, yc, wc);
            if dirichlet && is_dirichlet_border(xc, yc, wc, hc) {
                b_c[ic] = 0.0;
                continue;
            }
            let (xm, xp) = bc.axis_neighbors(xf, wf);
            let (ym, yp) = bc.axis_neighbors(yf, hf);
            let center = r_f[flatten_2d_index(xf, yf, wf)];
            let cross = r_f[flatten_2d_index(xm, yf, wf)]
                + r_f[flatten_2d_index(xp, yf, wf)]
                + r_f[flatten_2d_index(xf, ym, wf)]
                + r_f[flatten_2d_index(xf, yp, wf)];
            let diag = r_f[flatten_2d_index(xm, ym, wf)]
                + r_f[flatten_2d_index(xp, ym, wf)]
                + r_f[flatten_2d_index(xm, yp, wf)]
                + r_f[flatten_2d_index(xp, yp, wf)];
            b_c[ic] = 0.25 * center + 0.125 * cross + 0.0625 * diag;
        }
    }
}

#[verified_engine::verified]
fn restrict_cell_centered(r_f: &[f64], b_c: &mut [f64], wf: usize, wc: usize, hc: usize) {
    for yc in 0..hc {
        let yf = 2 * yc;
        for xc in 0..wc {
            let xf = 2 * xc;
            let sum = r_f[flatten_2d_index(xf, yf, wf)]
                + r_f[flatten_2d_index(xf + 1, yf, wf)]
                + r_f[flatten_2d_index(xf, yf + 1, wf)]
                + r_f[flatten_2d_index(xf + 1, yf + 1, wf)];
            b_c[flatten_2d_index(xc, yc, wc)] = 0.25 * sum;
        }
    }
}

/// Prolongates coarse correction `e_c` (`wc x hc`) and adds it to fine grid `u_f` (`wf x hf`).
#[verified_engine::verified]
pub(crate) fn prolongate_add_2d(
    e_c: &[f64],
    u_f: &mut [f64],
    wf: usize,
    hf: usize,
    wc: usize,
    hc: usize,
    bc: GridBoundary<f64>,
) {
    if is_node_centered(bc) {
        prolongate_node_centered(e_c, u_f, wf, hf, wc, hc, bc.is_dirichlet());
    } else {
        prolongate_cell_centered(e_c, u_f, wf, wc, hc);
    }
}

#[verified_engine::verified]
fn prolongate_node_centered(
    e_c: &[f64],
    u_f: &mut [f64],
    wf: usize,
    hf: usize,
    wc: usize,
    hc: usize,
    dirichlet: bool,
) {
    for yf in 0..hf {
        let yc = (yf / 2).min(hc - 1);
        let y_odd = yf % 2 == 1 && yc + 1 < hc;
        for xf in 0..wf {
            if dirichlet && is_dirichlet_border(xf, yf, wf, hf) {
                continue;
            }
            let xc = (xf / 2).min(wc - 1);
            let x_odd = xf % 2 == 1 && xc + 1 < wc;
            let val = match (x_odd, y_odd) {
                (false, false) => e_c[flatten_2d_index(xc, yc, wc)],
                (true, false) => {
                    0.5 * (e_c[flatten_2d_index(xc, yc, wc)]
                        + e_c[flatten_2d_index(xc + 1, yc, wc)])
                }
                (false, true) => {
                    0.5 * (e_c[flatten_2d_index(xc, yc, wc)]
                        + e_c[flatten_2d_index(xc, yc + 1, wc)])
                }
                (true, true) => {
                    0.25 * (e_c[flatten_2d_index(xc, yc, wc)]
                        + e_c[flatten_2d_index(xc + 1, yc, wc)]
                        + e_c[flatten_2d_index(xc, yc + 1, wc)]
                        + e_c[flatten_2d_index(xc + 1, yc + 1, wc)])
                }
            };
            u_f[flatten_2d_index(xf, yf, wf)] += val;
        }
    }
}

#[verified_engine::verified]
fn prolongate_cell_centered(e_c: &[f64], u_f: &mut [f64], wf: usize, wc: usize, hc: usize) {
    for yc in 0..hc {
        let yf = 2 * yc;
        for xc in 0..wc {
            let xf = 2 * xc;
            let val = e_c[flatten_2d_index(xc, yc, wc)];
            u_f[flatten_2d_index(xf, yf, wf)] += val;
            u_f[flatten_2d_index(xf + 1, yf, wf)] += val;
            u_f[flatten_2d_index(xf, yf + 1, wf)] += val;
            u_f[flatten_2d_index(xf + 1, yf + 1, wf)] += val;
        }
    }
}
