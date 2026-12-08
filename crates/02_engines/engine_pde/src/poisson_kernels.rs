// [cite:engine_pde]
//! Internal `#![no_std]` CG and radix-2 spectral kernels for [`crate::poisson::PoissonSolver`].

use crate::error::{PdeError, carve_f64};
use crate::fft::try_fft_2d_inplace;
use crate::poisson::PoissonReport;
use math_commons::math_kernel::types::{Scalar, flatten_2d_index, flatten_3d_index};
use math_memory::SolverWorkspace;

#[inline]
pub(crate) const fn trapezoidal_axis_weight(i: usize, len: usize) -> f64 {
    if i == 0 || i + 1 == len { 0.5 } else { 1.0 }
}

#[inline]
const fn trapezoidal_inv_axis_weight(i: usize, len: usize) -> f64 {
    if i == 0 || i + 1 == len { 2.0 } else { 1.0 }
}

/// Diagonal weighting applied to symmetrize node-centered `SymmetricNeumann` operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CgWeighting {
    /// Unit weights (`W = I`) for Dirichlet, Periodic, and cell-centered Neumann grids.
    Uniform,
    /// 2D tensor-product trapezoidal weights (`0.5` per boundary axis, `0.25` at corners).
    Trapezoidal2D { width: usize, height: usize },
    /// 3D tensor-product trapezoidal weights (`0.5` per boundary axis, `0.125` at corners).
    Trapezoidal3D {
        width: usize,
        height: usize,
        depth: usize,
    },
}

impl CgWeighting {
    #[verified_engine::verified]
    pub(crate) fn unweighted_norm(self, v: &[f64]) -> f64 {
        match self {
            Self::Uniform => Scalar::sqrt(dot_slice(v, v)),
            Self::Trapezoidal2D { width, height } => {
                let mut sum_sq = 0.0;
                for y in 0..height {
                    let inv_wy = trapezoidal_inv_axis_weight(y, height);
                    for x in 0..width {
                        let val = v[flatten_2d_index(x, y, width)]
                            * (inv_wy * trapezoidal_inv_axis_weight(x, width));
                        sum_sq += val * val;
                    }
                }
                Scalar::sqrt(sum_sq)
            }
            Self::Trapezoidal3D {
                width,
                height,
                depth,
            } => {
                let mut sum_sq = 0.0;
                for z in 0..depth {
                    let inv_wz = trapezoidal_inv_axis_weight(z, depth);
                    for y in 0..height {
                        let inv_wyz = inv_wz * trapezoidal_inv_axis_weight(y, height);
                        for x in 0..width {
                            let val = v[flatten_3d_index(x, y, z, width, height)]
                                * (inv_wyz * trapezoidal_inv_axis_weight(x, width));
                            sum_sq += val * val;
                        }
                    }
                }
                Scalar::sqrt(sum_sq)
            }
        }
    }

    #[verified_engine::verified]
    pub(crate) fn project_weighted_zero_mean(self, buf: &mut [f64]) {
        match self {
            Self::Uniform => project_zero_mean(buf),
            Self::Trapezoidal2D { width, height } => {
                let (mut weighted_sum, mut weight_total) = (0.0, 0.0);
                for y in 0..height {
                    let wy = trapezoidal_axis_weight(y, height);
                    for x in 0..width {
                        let w = wy * trapezoidal_axis_weight(x, width);
                        weighted_sum += w * buf[flatten_2d_index(x, y, width)];
                        weight_total += w;
                    }
                }
                if weight_total > 0.0 {
                    let mean = weighted_sum / weight_total;
                    for v in buf.iter_mut() {
                        *v -= mean;
                    }
                }
            }
            Self::Trapezoidal3D {
                width,
                height,
                depth,
            } => {
                let (mut weighted_sum, mut weight_total) = (0.0, 0.0);
                for z in 0..depth {
                    let wz = trapezoidal_axis_weight(z, depth);
                    for y in 0..height {
                        let wyz = wz * trapezoidal_axis_weight(y, height);
                        for x in 0..width {
                            let w = wyz * trapezoidal_axis_weight(x, width);
                            weighted_sum += w * buf[flatten_3d_index(x, y, z, width, height)];
                            weight_total += w;
                        }
                    }
                }
                if weight_total > 0.0 {
                    let mean = weighted_sum / weight_total;
                    for v in buf.iter_mut() {
                        *v -= mean;
                    }
                }
            }
        }
    }

    #[verified_engine::verified]
    pub(crate) fn scale_in_place(self, buf: &mut [f64]) {
        match self {
            Self::Uniform => {}
            Self::Trapezoidal2D { width, height } => {
                for y in 0..height {
                    let wy = trapezoidal_axis_weight(y, height);
                    for x in 0..width {
                        buf[flatten_2d_index(x, y, width)] *=
                            wy * trapezoidal_axis_weight(x, width);
                    }
                }
            }
            Self::Trapezoidal3D {
                width,
                height,
                depth,
            } => {
                for z in 0..depth {
                    let wz = trapezoidal_axis_weight(z, depth);
                    for y in 0..height {
                        let wyz = wz * trapezoidal_axis_weight(y, height);
                        for x in 0..width {
                            buf[flatten_3d_index(x, y, z, width, height)] *=
                                wyz * trapezoidal_axis_weight(x, width);
                        }
                    }
                }
            }
        }
    }
}

#[inline]
#[verified_engine::verified]
pub(crate) fn project_zero_mean(buf: &mut [f64]) {
    if buf.is_empty() {
        return;
    }
    let mean = buf.iter().copied().sum::<f64>() / (buf.len() as f64);
    for v in buf.iter_mut() {
        *v -= mean;
    }
}

#[inline]
#[verified_engine::verified]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(crate) fn run_cg_loop<F>(
    u: &mut [f64],
    b: &[f64],
    r: &mut [f64],
    p: &mut [f64],
    ap: &mut [f64],
    project_mean: bool,
    weighting: CgWeighting,
    tol: f64,
    max_iters: usize,
    mut apply_a: F,
) -> Result<PoissonReport, PdeError>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = u.len();
    for i in 0..n {
        r[i] = b[i] - ap[i];
        p[i] = r[i];
    }
    let b_norm = weighting.unweighted_norm(b);
    let mut rs_old = dot_slice(r, r);
    let stop = tol * if b_norm > 1.0 { b_norm } else { 1.0 };
    let init_res = weighting.unweighted_norm(r);
    if init_res <= stop {
        return Ok(PoissonReport {
            iterations: 0,
            residual_norm: init_res,
        });
    }
    for iter in 1..=max_iters {
        apply_a(p, ap);
        let p_ap = dot_slice(p, ap);
        if !(p_ap > 0.0 && p_ap.is_finite()) {
            return Err(PdeError::ConvergenceFailed { iterations: iter });
        }
        let alpha = rs_old / p_ap;
        for i in 0..n {
            u[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if project_mean {
            project_zero_mean(r);
        }
        let rs_new = dot_slice(r, r);
        let res_norm = weighting.unweighted_norm(r);
        if res_norm <= stop {
            if project_mean {
                project_zero_mean(u);
            }
            return Ok(PoissonReport {
                iterations: iter,
                residual_norm: res_norm,
            });
        }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }
    Err(PdeError::ConvergenceFailed {
        iterations: max_iters,
    })
}

#[verified_engine::verified]
pub(crate) fn solve_spectral_2d(
    rhs: &[f64],
    u: &mut [f64],
    w: usize,
    h: usize,
    dx: f64,
    dy: f64,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<PoissonReport, PdeError> {
    let cells = w * h;
    let mut ws = workspace.reborrow();
    let mut cur = ws.cursor();
    let spec = carve_f64(&mut cur, 2 * cells)?;
    let col_scratch = carve_f64(&mut cur, 2 * h)?;

    for i in 0..cells {
        spec[2 * i] = rhs[i];
        spec[2 * i + 1] = 0.0;
    }
    try_fft_2d_inplace(spec, w, h, col_scratch, false)?;

    let inv_dx2 = 1.0 / (dx * dx);
    let inv_dy2 = 1.0 / (dy * dy);
    let tau = core::f64::consts::TAU;
    for ky in 0..h {
        let lam_y = 2.0 * (Scalar::cos(tau * (ky as f64) / (h as f64)) - 1.0) * inv_dy2;
        for kx in 0..w {
            let idx = flatten_2d_index(kx, ky, w);
            if kx == 0 && ky == 0 {
                spec[2 * idx] = 0.0;
                spec[2 * idx + 1] = 0.0;
            } else {
                let lam_x = 2.0 * (Scalar::cos(tau * (kx as f64) / (w as f64)) - 1.0) * inv_dx2;
                let inv_lam = 1.0 / (lam_x + lam_y);
                spec[2 * idx] *= inv_lam;
                spec[2 * idx + 1] *= inv_lam;
            }
        }
    }
    try_fft_2d_inplace(spec, w, h, col_scratch, true)?;
    for i in 0..cells {
        u[i] = spec[2 * i];
    }
    Ok(PoissonReport {
        iterations: 1,
        residual_norm: 0.0,
    })
}
