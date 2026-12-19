// [cite:engine_pde]
//! `#![no_std]` zero-allocation 1D and 2D Crank-Nicolson parabolic diffusion steppers over [`SolverWorkspace`].

use crate::boundary::BoundaryCondition;
use crate::error::{PdeError, carve_f64};
use crate::poisson_kernels::{CgWeighting, run_cg_loop, trapezoidal_axis_weight};
use crate::stencil::StencilOperators;
use math_commons::math_kernel::types::{StepSize, flatten_2d_index};
use math_memory::{ByteCursor, SolverWorkspace};

/// `#![no_std]` zero-allocation 1D and 2D Crank-Nicolson parabolic stepper for $u_t = D \nabla^2 u$.
///
/// Reference: Crank & Nicolson (1947), *Math. Proc. Cambridge Philos. Soc.* 43(1):50-67,
/// DOI: 10.1017/S0305004100023197; [`docs/math_specs/engine_pde.md`](../../../../docs/math_specs/engine_pde.md).
///
/// # Stability
/// Unconditionally A-stable ($|R(z)| \le 1$ for $\operatorname{Re}(z) \le 0$) and second-order
/// accurate $O(\Delta t^2 + h^2)$ in 1D (exact Thomas / Sherman-Morrison tridiagonal solve) and
/// 2D (matrix-free SPD Conjugate Gradient).
///
/// # Domain of Validity
/// Requires `diffusivity >= 0`, `dt > 0`, `dx > 0` (`dy > 0` in 2D), grid dimensions `>= 2`,
/// and workspace capacity at least [`Self::scratch_len_1d`] or [`Self::scratch_len_2d`].
///
/// # Example
///
/// ```
/// use engine_pde::{BoundaryCondition, CrankNicolsonStepper, ScalarWorkspace};
///
/// let n = 32_usize;
/// let dx = core::f64::consts::TAU / (n as f64);
/// let mut u = [0.0_f64; 32];
/// for i in 0..n {
///     u[i] = ((i as f64) * dx).sin();
/// }
/// let mut scratch = [0.0_f64; 256];
/// let mut ws = ScalarWorkspace::new(&mut scratch);
/// let cn = CrankNicolsonStepper::try_new(1e-12, 200).unwrap();
/// cn.step_1d(&mut u, dx, 0.1, 0.05, BoundaryCondition::Periodic, &mut ws).unwrap();
/// assert!((u[8] - (-0.005_f64).exp()).abs() < 1e-3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrankNicolsonStepper {
    tol: f64,
    max_iters: usize,
}

impl CrankNicolsonStepper {
    /// Fallibly constructs a [`CrankNicolsonStepper`] with 2D CG tolerance `tol` and cap `max_iters`.
    pub fn try_new(tol: f64, max_iters: usize) -> Result<Self, PdeError> {
        if !(tol > 0.0 && tol.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "tol" });
        }
        if max_iters == 0 {
            return Err(PdeError::InvalidParameter {
                parameter: "max_iters",
            });
        }
        Ok(Self { tol, max_iters })
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity for 1D steps (`6 * n`).
    #[inline]
    pub const fn scratch_len_1d(n: usize) -> usize {
        6 * n
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity for 2D steps (`4 * width * height`).
    #[inline]
    pub const fn scratch_len_2d(width: usize, height: usize) -> usize {
        4 * width * height
    }

    /// Advances a 1D field `u` in-place by `dt` under $u_t = \text{diffusivity} \cdot u_{xx}$.
    #[verified_engine::verified]
    pub fn step_1d(
        &self,
        u: &mut [f64],
        dx: f64,
        diffusivity: f64,
        dt: f64,
        bc: BoundaryCondition,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<(), PdeError> {
        let n = u.len();
        if n < 2 {
            return Err(PdeError::InvalidGridDimension { axis: "n", size: n });
        }
        validate_parabolic_params(dx, diffusivity, dt)?;
        let alpha = 0.5 * diffusivity * dt / (dx * dx);
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let rhs = carve_f64(&mut cur, n)?;
        for (i, slot) in rhs.iter_mut().enumerate().take(n) {
            let (prev, curr, next) = bc.sample_1d(u, n, i);
            *slot = match bc {
                BoundaryCondition::Dirichlet(val) if i == 0 || i + 1 == n => val,
                _ => curr + alpha * (prev - 2.0 * curr + next),
            };
        }
        solve_1d_implicit_diffusion(rhs, u, alpha, bc, &mut cur)
    }

    /// Advances a 2D field `u` (`width x height`) in-place by `dt` under $u_t = D \nabla^2 u$.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn step_2d(
        &self,
        u: &mut [f64],
        width: usize,
        height: usize,
        dx: f64,
        dy: f64,
        diffusivity: f64,
        dt: f64,
        bc: BoundaryCondition,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<usize, PdeError> {
        if width < 2 {
            return Err(PdeError::InvalidGridDimension {
                axis: "width",
                size: width,
            });
        }
        if height < 2 {
            return Err(PdeError::InvalidGridDimension {
                axis: "height",
                size: height,
            });
        }
        let cells = width
            .checked_mul(height)
            .ok_or(PdeError::InvalidGridDimension {
                axis: "grid",
                size: width,
            })?;
        if u.len() < cells {
            return Err(PdeError::BufferTooSmall {
                buffer: "u",
                required: cells,
                actual: u.len(),
            });
        }
        validate_parabolic_params(dx, diffusivity, dt)?;
        let ops = StencilOperators::try_new_2d(StepSize(dx), StepSize(dy))?;
        let half_d_dt = 0.5 * diffusivity * dt;

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let b = carve_f64(&mut cur, cells)?;
        let r = carve_f64(&mut cur, cells)?;
        let p = carve_f64(&mut cur, cells)?;
        let ap = carve_f64(&mut cur, cells)?;

        let dirichlet_val = match bc {
            BoundaryCondition::Dirichlet(v) => Some(v),
            _ => None,
        };
        for y in 0..height {
            for x in 0..width {
                let idx = flatten_2d_index(x, y, width);
                if let Some(val) = dirichlet_val
                    && (x == 0 || x + 1 == width || y == 0 || y + 1 == height)
                {
                    b[idx] = val;
                } else {
                    let (c, l, ri, up, dn) = bc.sample_2d(u, width, height, x, y);
                    b[idx] = c + half_d_dt * ops.central_diff_2nd_2d(c, l, ri, up, dn);
                }
            }
        }
        if let Some(val) = dirichlet_val {
            pin_dirichlet_boundary_2d(&mut u[..cells], width, height, val);
        }
        let weighting = if bc == BoundaryCondition::SymmetricNeumann {
            CgWeighting::Trapezoidal2D { width, height }
        } else {
            CgWeighting::Uniform
        };
        weighting.scale_in_place(b);
        let hom_bc = if dirichlet_val.is_some() {
            BoundaryCondition::Dirichlet(0.0)
        } else {
            bc
        };
        apply_cn_lhs_2d(&ops, &u[..cells], ap, width, height, half_d_dt, bc);
        let report = run_cg_loop(
            &mut u[..cells],
            b,
            r,
            p,
            ap,
            false,
            weighting,
            self.tol,
            self.max_iters,
            |src, dst| apply_cn_lhs_2d(&ops, src, dst, width, height, half_d_dt, hom_bc),
        )?;
        Ok(report.iterations)
    }
}

#[inline]
pub(crate) fn validate_parabolic_params(
    dx: f64,
    diffusivity: f64,
    dt: f64,
) -> Result<(), PdeError> {
    if !(dx > 0.0 && dx.is_finite()) {
        return Err(PdeError::InvalidParameter { parameter: "dx" });
    }
    if !(diffusivity >= 0.0 && diffusivity.is_finite()) {
        return Err(PdeError::InvalidParameter {
            parameter: "diffusivity",
        });
    }
    if !(dt > 0.0 && dt.is_finite()) {
        return Err(PdeError::InvalidParameter { parameter: "dt" });
    }
    Ok(())
}

#[verified_engine::verified]
fn pin_dirichlet_boundary_2d(u: &mut [f64], width: usize, height: usize, val: f64) {
    for x in 0..width {
        u[flatten_2d_index(x, 0, width)] = val;
        u[flatten_2d_index(x, height - 1, width)] = val;
    }
    for y in 1..height.saturating_sub(1) {
        u[flatten_2d_index(0, y, width)] = val;
        u[flatten_2d_index(width - 1, y, width)] = val;
    }
}

#[verified_engine::verified]
fn apply_cn_lhs_2d(
    ops: &StencilOperators,
    u: &[f64],
    out: &mut [f64],
    w: usize,
    h: usize,
    half_d_dt: f64,
    bc: BoundaryCondition,
) {
    let dirichlet_pin = bc.is_dirichlet();
    let sym_neumann = bc == BoundaryCondition::SymmetricNeumann;
    for y in 0..h {
        let wy = if sym_neumann {
            trapezoidal_axis_weight(y, h)
        } else {
            1.0
        };
        for x in 0..w {
            let idx = flatten_2d_index(x, y, w);
            if dirichlet_pin && (x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
                out[idx] = u[idx];
            } else {
                let (c, l, r, up, dn) = bc.sample_2d(u, w, h, x, y);
                let val = c - half_d_dt * ops.central_diff_2nd_2d(c, l, r, up, dn);
                out[idx] = if sym_neumann {
                    val * (wy * trapezoidal_axis_weight(x, w))
                } else {
                    val
                };
            }
        }
    }
}

/// Solves $(I - \alpha L_1) x = \text{rhs}$ in $O(n)$ with zero heap allocations.
#[verified_engine::verified]
pub(crate) fn solve_1d_implicit_diffusion(
    rhs: &[f64],
    out: &mut [f64],
    alpha: f64,
    bc: BoundaryCondition,
    cur: &mut ByteCursor<'_>,
) -> Result<(), PdeError> {
    let n = rhs.len();
    if alpha == 0.0 {
        out[..n].copy_from_slice(rhs);
        return Ok(());
    }
    if bc == BoundaryCondition::Periodic && n > 2 {
        return solve_periodic_tridiag(rhs, out, alpha, cur);
    }
    let c_prime = carve_f64(cur, n)?;
    let d_prime = carve_f64(cur, n)?;
    let (a_i, b0, c0, bn, an) = tridiag_endpoints(alpha, bc);
    let diag = 1.0 + 2.0 * alpha;

    c_prime[0] = c0 / b0;
    d_prime[0] = rhs[0] / b0;
    for i in 1..n {
        let lower = if i + 1 == n { an } else { a_i };
        let b_i = if i + 1 == n { bn } else { diag };
        let upper = if i + 1 == n { 0.0 } else { a_i };
        let denom = b_i - lower * c_prime[i - 1];
        c_prime[i] = upper / denom;
        d_prime[i] = (rhs[i] - lower * d_prime[i - 1]) / denom;
    }
    out[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = d_prime[i] - c_prime[i] * out[i + 1];
    }
    Ok(())
}

#[inline]
fn tridiag_endpoints(alpha: f64, bc: BoundaryCondition) -> (f64, f64, f64, f64, f64) {
    match bc {
        BoundaryCondition::Dirichlet(_) => (-alpha, 1.0, 0.0, 1.0, 0.0),
        BoundaryCondition::Neumann => (-alpha, 1.0 + alpha, -alpha, 1.0 + alpha, -alpha),
        BoundaryCondition::SymmetricNeumann => (
            -alpha,
            1.0 + 2.0 * alpha,
            -2.0 * alpha,
            1.0 + 2.0 * alpha,
            -2.0 * alpha,
        ),
        BoundaryCondition::Periodic => (
            -alpha,
            1.0 + 2.0 * alpha,
            -2.0 * alpha,
            1.0 + 2.0 * alpha,
            -2.0 * alpha,
        ),
    }
}

#[verified_engine::verified]
fn solve_periodic_tridiag(
    rhs: &[f64],
    out: &mut [f64],
    alpha: f64,
    cur: &mut ByteCursor<'_>,
) -> Result<(), PdeError> {
    let n = rhs.len();
    let diag = 1.0 + 2.0 * alpha;
    let gamma = -diag;
    let c_p = carve_f64(cur, n)?;
    let d_p = carve_f64(cur, n)?;
    let z = carve_f64(cur, n)?;
    let u_vec = carve_f64(cur, n)?;
    let off = -alpha;

    u_vec.fill(0.0);
    u_vec[0] = gamma;
    u_vec[n - 1] = off;

    // Solve A' y = rhs and A' z = u via Thomas where A'_00 = diag - gamma, A'_{n-1,n-1} = diag - off^2/gamma
    let b0 = diag - gamma;
    let bn = diag - (off * off) / gamma;
    thomas_modified(rhs, out, off, diag, b0, bn, c_p, d_p);
    thomas_modified(u_vec, z, off, diag, b0, bn, c_p, d_p);

    let v_dot_y = out[0] + (off / gamma) * out[n - 1];
    let v_dot_z = z[0] + (off / gamma) * z[n - 1];
    let factor = v_dot_y / (1.0 + v_dot_z);
    for i in 0..n {
        out[i] -= factor * z[i];
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn thomas_modified(
    rhs: &[f64],
    out: &mut [f64],
    off: f64,
    diag: f64,
    b0: f64,
    bn: f64,
    c_p: &mut [f64],
    d_p: &mut [f64],
) {
    let n = rhs.len();
    c_p[0] = off / b0;
    d_p[0] = rhs[0] / b0;
    for i in 1..n {
        let b_i = if i + 1 == n { bn } else { diag };
        let upper = if i + 1 == n { 0.0 } else { off };
        let denom = b_i - off * c_p[i - 1];
        c_p[i] = upper / denom;
        d_p[i] = (rhs[i] - off * d_p[i - 1]) / denom;
    }
    out[n - 1] = d_p[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = d_p[i] - c_p[i] * out[i + 1];
    }
}
