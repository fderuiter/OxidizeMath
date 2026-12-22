// [cite:engine_pde]
//! `#![no_std]` zero-allocation geometric V-cycle multigrid 2D Poisson solver (`\nabla^2 u = f`)
//! reusing [`math_scalars::GridBoundary`] and [`crate::PoissonReport`].

use crate::error::{PdeError, carve_f64};
use crate::multigrid_kernels::{
    can_coarsen, coarse_dim, compute_residual_2d, is_node_centered, prolongate_add_2d,
    rb_gauss_seidel_sweep, restrict_2d,
};
use crate::poisson::PoissonReport;
use crate::poisson_kernels::{CgWeighting, project_zero_mean};
use math_commons::math_kernel::types::{Scalar, flatten_2d_index};
use math_memory::SolverWorkspace;
use math_scalars::GridBoundary;

const MAX_MG_LEVELS: usize = 20;
const COARSE_SOLVE_SWEEPS: usize = 64;

#[derive(Clone, Copy)]
struct LevelDesc {
    w: usize,
    h: usize,
    inv_dx2: f64,
    inv_dy2: f64,
    u_off: usize,
    b_off: usize,
    r_off: usize,
}

/// `#![no_std]` zero-allocation geometric V-cycle multigrid solver for 2D Poisson $\nabla^2 u = f$.
///
/// Uses an iterative Red-Black Gauss-Seidel V-cycle hierarchy over a flat [`SolverWorkspace`]
/// buffer with full-weighting/cell-average restriction and bilinear prolongation.
///
/// Reference: Briggs, Henson & McCormick (2000), *A Multigrid Tutorial*, 2nd ed.,
/// DOI: 10.1137/1.9780898719505; [`docs/math_specs/engine_pde.md`](../../../../docs/math_specs/engine_pde.md).
///
/// # Stability
/// Red-Black Gauss-Seidel has a smoothing factor $\rho \approx 0.25$ for the 5-point discrete
/// Laplacian, yielding $O(N)$ mesh-independent convergence on $2^k + 1$ (Dirichlet/SymmetricNeumann)
/// and $2^k$ (Periodic/Neumann) grids.
///
/// # Domain of Validity
/// Requires finite `dx > 0`, `dy > 0`, `tol > 0`, `max_cycles >= 1`, grid extents `>= 2`,
/// and workspace capacity at least [`Self::scratch_len_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultigridPoissonSolver {
    tol: f64,
    max_cycles: usize,
    pre_smooth: usize,
    post_smooth: usize,
}

impl MultigridPoissonSolver {
    /// Fallibly constructs a geometric V-cycle [`MultigridPoissonSolver`].
    pub fn try_new(
        tol: f64,
        max_cycles: usize,
        pre_smooth: usize,
        post_smooth: usize,
    ) -> Result<Self, PdeError> {
        if !(tol > 0.0 && tol.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "tol" });
        }
        if max_cycles == 0 {
            return Err(PdeError::InvalidParameter {
                parameter: "max_cycles",
            });
        }
        Ok(Self {
            tol,
            max_cycles,
            pre_smooth: pre_smooth.max(1),
            post_smooth: post_smooth.max(1),
        })
    }

    /// Relative residual convergence tolerance.
    #[inline]
    #[must_use]
    pub const fn tol(&self) -> f64 {
        self.tol
    }

    /// Maximum number of V-cycles before returning [`PdeError::ConvergenceFailed`].
    #[inline]
    #[must_use]
    pub const fn max_cycles(&self) -> usize {
        self.max_cycles
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity required for a `width x height` 2D multigrid solve.
    #[inline]
    #[must_use]
    pub const fn scratch_len_2d(width: usize, height: usize) -> usize {
        let cells = width * height;
        // Level 0 stores (b, r) = 2 * cells; coarse levels store (u, b, r) with geometric ratio <= 1/4.
        // Conservative upper bound covering both 2^k and 2^k + 1 hierarchies:
        4 * cells + 64
    }

    /// Solves the 2D Poisson equation $\nabla^2 u = \text{rhs}$ on a `width x height` grid.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn solve_2d(
        &self,
        rhs: &[f64],
        u: &mut [f64],
        width: usize,
        height: usize,
        dx: f64,
        dy: f64,
        bc: GridBoundary<f64>,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<PoissonReport, PdeError> {
        let cells = validate_mg_inputs(rhs.len(), u.len(), width, height, dx, dy)?;
        let (levels, num_levels, total_buf) = build_hierarchy(width, height, dx, dy, bc);

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let buf = carve_f64(&mut cur, total_buf)?;

        let dirichlet_val = match bc {
            GridBoundary::Dirichlet(v) => Some(v),
            _ => None,
        };
        let singular = dirichlet_val.is_none();
        let b0 = &mut buf[levels[0].b_off..levels[0].b_off + cells];
        init_fine_system(rhs, u, b0, width, height, bc);
        let b_norm = l2_norm(b0);
        let target = self.tol * if b_norm > 1.0 { b_norm } else { 1.0 };

        let mut res_norm = fine_residual_norm(&u[..cells], buf, levels[0], bc);
        if res_norm <= target {
            return Ok(PoissonReport {
                iterations: 0,
                residual_norm: res_norm,
            });
        }
        let coarse_bc = if dirichlet_val.is_some() {
            GridBoundary::Dirichlet(0.0)
        } else {
            bc
        };
        for cycle in 1..=self.max_cycles {
            self.v_cycle(
                &mut u[..cells],
                buf,
                &levels[..num_levels],
                bc,
                coarse_bc,
                singular,
            );
            res_norm = fine_residual_norm(&u[..cells], buf, levels[0], bc);
            if !res_norm.is_finite() {
                return Err(PdeError::ConvergenceFailed { iterations: cycle });
            }
            if res_norm <= target {
                return Ok(PoissonReport {
                    iterations: cycle,
                    residual_norm: res_norm,
                });
            }
        }
        Err(PdeError::ConvergenceFailed {
            iterations: self.max_cycles,
        })
    }

    #[verified_engine::verified]
    fn v_cycle(
        &self,
        u0: &mut [f64],
        buf: &mut [f64],
        levels: &[LevelDesc],
        fine_bc: GridBoundary<f64>,
        coarse_bc: GridBoundary<f64>,
        singular: bool,
    ) {
        let last = levels.len() - 1;
        // Downward leg: pre-smooth, compute residual, restrict to next coarser level.
        for lvl in 0..last {
            let cur = levels[lvl];
            let next = levels[lvl + 1];
            let bc_lvl = if lvl == 0 { fine_bc } else { coarse_bc };
            smooth_and_restrict(u0, buf, cur, next, lvl, self.pre_smooth, bc_lvl);
            let n_next = next.w * next.h;
            buf[next.u_off..next.u_off + n_next].fill(0.0);
        }

        // Coarsest level solve.
        let c = levels[last];
        let c_bc = if last == 0 { fine_bc } else { coarse_bc };
        smooth_level(u0, buf, c, last, COARSE_SOLVE_SWEEPS, c_bc);
        if singular {
            project_level_zero_mean(u0, buf, c, last);
        }

        // Upward leg: prolongate correction and post-smooth.
        for lvl in (0..last).rev() {
            let cur = levels[lvl];
            let next = levels[lvl + 1];
            let bc_lvl = if lvl == 0 { fine_bc } else { coarse_bc };
            prolongate_and_smooth(u0, buf, cur, next, lvl, self.post_smooth, bc_lvl);
        }
        if singular {
            project_zero_mean(u0);
        }
    }
}

fn validate_mg_inputs(
    rhs_len: usize,
    u_len: usize,
    w: usize,
    h: usize,
    dx: f64,
    dy: f64,
) -> Result<usize, PdeError> {
    if w < 2 {
        return Err(PdeError::InvalidGridDimension {
            axis: "width",
            size: w,
        });
    }
    if h < 2 {
        return Err(PdeError::InvalidGridDimension {
            axis: "height",
            size: h,
        });
    }
    if !(dx > 0.0 && dx.is_finite()) {
        return Err(PdeError::InvalidParameter { parameter: "dx" });
    }
    if !(dy > 0.0 && dy.is_finite()) {
        return Err(PdeError::InvalidParameter { parameter: "dy" });
    }
    let cells = w.checked_mul(h).ok_or(PdeError::InvalidGridDimension {
        axis: "grid",
        size: w,
    })?;
    if rhs_len < cells {
        return Err(PdeError::BufferTooSmall {
            buffer: "rhs",
            required: cells,
            actual: rhs_len,
        });
    }
    if u_len < cells {
        return Err(PdeError::BufferTooSmall {
            buffer: "u",
            required: cells,
            actual: u_len,
        });
    }
    Ok(cells)
}

fn build_hierarchy(
    w0: usize,
    h0: usize,
    dx0: f64,
    dy0: f64,
    bc: GridBoundary<f64>,
) -> ([LevelDesc; MAX_MG_LEVELS], usize, usize) {
    let empty = LevelDesc {
        w: 0,
        h: 0,
        inv_dx2: 0.0,
        inv_dy2: 0.0,
        u_off: 0,
        b_off: 0,
        r_off: 0,
    };
    let mut levels = [empty; MAX_MG_LEVELS];
    let node_centered = is_node_centered(bc);
    let cells0 = w0 * h0;
    levels[0] = LevelDesc {
        w: w0,
        h: h0,
        inv_dx2: 1.0 / (dx0 * dx0),
        inv_dy2: 1.0 / (dy0 * dy0),
        u_off: 0,
        b_off: 0,
        r_off: cells0,
    };
    let mut offset = 2 * cells0;
    let mut count = 1;
    let (mut w, mut h, mut dx, mut dy) = (w0, h0, dx0, dy0);
    while count < MAX_MG_LEVELS && can_coarsen(w, h, node_centered) {
        w = coarse_dim(w, node_centered);
        h = coarse_dim(h, node_centered);
        dx *= 2.0;
        dy *= 2.0;
        let c = w * h;
        levels[count] = LevelDesc {
            w,
            h,
            inv_dx2: 1.0 / (dx * dx),
            inv_dy2: 1.0 / (dy * dy),
            u_off: offset,
            b_off: offset + c,
            r_off: offset + 2 * c,
        };
        offset += 3 * c;
        count += 1;
    }
    (levels, count, offset)
}

#[inline]
const fn level_weighting(w: usize, h: usize, bc: GridBoundary<f64>) -> CgWeighting {
    if matches!(bc, GridBoundary::SymmetricNeumann) {
        CgWeighting::Trapezoidal2D {
            width: w,
            height: h,
        }
    } else {
        CgWeighting::Uniform
    }
}

fn init_fine_system(
    rhs: &[f64],
    u: &mut [f64],
    b0: &mut [f64],
    w: usize,
    h: usize,
    bc: GridBoundary<f64>,
) {
    let dirichlet_val = match bc {
        GridBoundary::Dirichlet(v) => Some(v),
        _ => None,
    };
    for y in 0..h {
        for x in 0..w {
            let idx = flatten_2d_index(x, y, w);
            if let Some(val) = dirichlet_val
                && (x == 0 || x + 1 == w || y == 0 || y + 1 == h)
            {
                u[idx] = val;
                b0[idx] = 0.0;
            } else {
                b0[idx] = -rhs[idx];
            }
        }
    }
    if dirichlet_val.is_none() {
        level_weighting(w, h, bc).project_weighted_zero_mean(b0);
        project_zero_mean(&mut u[..w * h]);
    }
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    let mut s = 0.0;
    for &x in v {
        s += x * x;
    }
    Scalar::sqrt(s)
}

#[inline]
fn fine_residual_norm(u0: &[f64], buf: &mut [f64], lvl0: LevelDesc, bc: GridBoundary<f64>) -> f64 {
    let cells = lvl0.w * lvl0.h;
    let (b_part, r_part) = buf.split_at_mut(lvl0.r_off);
    Scalar::sqrt(compute_residual_2d(
        u0,
        &b_part[lvl0.b_off..lvl0.b_off + cells],
        &mut r_part[..cells],
        lvl0.w,
        lvl0.h,
        lvl0.inv_dx2,
        lvl0.inv_dy2,
        bc,
    ))
}

fn smooth_level(
    u0: &mut [f64],
    buf: &mut [f64],
    lvl: LevelDesc,
    idx: usize,
    sweeps: usize,
    bc: GridBoundary<f64>,
) {
    let n = lvl.w * lvl.h;
    if idx == 0 {
        let b = &buf[lvl.b_off..lvl.b_off + n];
        for _ in 0..sweeps {
            rb_gauss_seidel_sweep(u0, b, lvl.w, lvl.h, lvl.inv_dx2, lvl.inv_dy2, bc);
        }
    } else {
        let (u_part, rest) = buf[lvl.u_off..lvl.b_off + n].split_at_mut(n);
        for _ in 0..sweeps {
            rb_gauss_seidel_sweep(u_part, rest, lvl.w, lvl.h, lvl.inv_dx2, lvl.inv_dy2, bc);
        }
    }
}

fn project_level_zero_mean(u0: &mut [f64], buf: &mut [f64], lvl: LevelDesc, idx: usize) {
    if idx == 0 {
        project_zero_mean(u0);
    } else {
        let n = lvl.w * lvl.h;
        project_zero_mean(&mut buf[lvl.u_off..lvl.u_off + n]);
    }
}

fn smooth_and_restrict(
    u0: &mut [f64],
    buf: &mut [f64],
    cur: LevelDesc,
    next: LevelDesc,
    lvl: usize,
    sweeps: usize,
    bc: GridBoundary<f64>,
) {
    smooth_level(u0, buf, cur, lvl, sweeps, bc);
    let n_cur = cur.w * cur.h;
    let n_next = next.w * next.h;
    if lvl == 0 {
        let (b_part, tail) = buf.split_at_mut(cur.r_off);
        let r_part = &mut tail[..n_cur];
        let _ = compute_residual_2d(
            u0,
            &b_part[cur.b_off..cur.b_off + n_cur],
            r_part,
            cur.w,
            cur.h,
            cur.inv_dx2,
            cur.inv_dy2,
            bc,
        );
    } else {
        let (u_b, tail) = buf.split_at_mut(cur.r_off);
        let u_s = &u_b[cur.u_off..cur.u_off + n_cur];
        let b_s = &u_b[cur.b_off..cur.b_off + n_cur];
        let r_s = &mut tail[..n_cur];
        let _ = compute_residual_2d(u_s, b_s, r_s, cur.w, cur.h, cur.inv_dx2, cur.inv_dy2, bc);
    }
    let (left, right) = buf.split_at_mut(next.b_off);
    let r_f = &left[cur.r_off..cur.r_off + n_cur];
    let b_c = &mut right[..n_next];
    restrict_2d(r_f, b_c, cur.w, cur.h, next.w, next.h, bc);
    if !bc.is_dirichlet() {
        level_weighting(next.w, next.h, bc).project_weighted_zero_mean(b_c);
    }
}

fn prolongate_and_smooth(
    u0: &mut [f64],
    buf: &mut [f64],
    cur: LevelDesc,
    next: LevelDesc,
    lvl: usize,
    sweeps: usize,
    bc: GridBoundary<f64>,
) {
    let n_cur = cur.w * cur.h;
    let n_next = next.w * next.h;
    if lvl == 0 {
        let e_c = &buf[next.u_off..next.u_off + n_next];
        prolongate_add_2d(e_c, u0, cur.w, cur.h, next.w, next.h, bc);
    } else {
        let (left, right) = buf.split_at_mut(next.u_off);
        let u_f = &mut left[cur.u_off..cur.u_off + n_cur];
        let e_c = &right[..n_next];
        prolongate_add_2d(e_c, u_f, cur.w, cur.h, next.w, next.h, bc);
    }
    smooth_level(u0, buf, cur, lvl, sweeps, bc);
}
