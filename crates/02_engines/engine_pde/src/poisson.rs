// [cite:engine_pde]
//! `#![no_std]` zero-allocation 2D and 3D elliptic Poisson solver (`\nabla^2 u = f`)
//! supporting matrix-free Conjugate Gradient and radix-2 spectral periodic solves.

use crate::boundary::BoundaryCondition;
use crate::error::{PdeError, carve_f64};
use crate::poisson_kernels::{
    CgWeighting, project_zero_mean, run_cg_loop, solve_spectral_2d, trapezoidal_axis_weight,
};
use crate::stencil::StencilOperators;
use math_commons::math_kernel::types::{StepSize, flatten_2d_index, flatten_3d_index};
use math_memory::SolverWorkspace;

/// Elliptic linear solver strategy for [`PoissonSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PoissonMethod {
    /// Matrix-free Conjugate Gradient on the discrete SPD operator $-\nabla^2$.
    ConjugateGradient {
        /// Relative residual tolerance $\|r\|_2 \le \text{tol} \cdot \max(\|b\|_2, 1)$.
        tol: f64,
        /// Maximum CG iterations before returning [`PdeError::ConvergenceFailed`].
        max_iters: usize,
    },
    /// Exact radix-2 periodic 2D FFT spectral inversion using discrete 5-point eigenvalues.
    SpectralPeriodic,
}

/// Diagnostic summary returned by [`PoissonSolver::solve_2d`] and [`PoissonSolver::solve_3d`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoissonReport {
    /// Number of CG iterations performed (`1` for direct spectral solves).
    pub iterations: usize,
    /// Final Euclidean residual norm $\|-\nabla^2 u + f\|_2$.
    pub residual_norm: f64,
}

/// `#![no_std]` zero-allocation 2D and 3D Poisson equation solver $\nabla^2 u = f$ over [`SolverWorkspace`].
///
/// Reference: Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed.,
/// DOI: 10.1137/1.9780898718003; [`docs/math_specs/engine_pde.md`](../../../../docs/math_specs/engine_pde.md).
///
/// # Stability
/// The negated 5-point (2D) and 7-point (3D) discrete Laplacian $-\nabla^2_h$ is symmetric
/// positive definite under Dirichlet boundaries and symmetric positive semi-definite with
/// constant nullspace under Periodic/Neumann boundaries; zero-mean projection removes the
/// nullspace mode so CG and spectral solves remain unconditionally stable and $O(h^2)$ accurate.
///
/// # Domain of Validity
/// Requires finite `dx > 0`, `dy > 0` (`dz > 0` in 3D), grid extents `>= 2` (radix-2 powers of two
/// for [`PoissonMethod::SpectralPeriodic`]), and workspace capacity at least
/// [`Self::scratch_len_2d`] or [`Self::scratch_len_3d`].
///
/// # Example
///
/// ```
/// use engine_pde::{BoundaryCondition, PoissonMethod, PoissonSolver, ScalarWorkspace};
///
/// let n = 16_usize;
/// let dx = core::f64::consts::TAU / (n as f64);
/// let mut rhs = [0.0_f64; 256];
/// let mut u = [0.0_f64; 256];
/// for y in 0..n {
///     for x in 0..n {
///         let xv = (x as f64) * dx;
///         rhs[y * n + x] = -xv.sin();
///     }
/// }
/// let mut scratch = [0.0_f64; 1024];
/// let mut ws = ScalarWorkspace::new(&mut scratch);
/// let solver = PoissonSolver::try_new(PoissonMethod::SpectralPeriodic).unwrap();
/// let rep = solver.solve_2d(&rhs, &mut u, n, n, dx, dx, BoundaryCondition::Periodic, &mut ws).unwrap();
/// assert!(rep.residual_norm < 1e-10);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoissonSolver {
    method: PoissonMethod,
}

impl PoissonSolver {
    /// Fallibly constructs a [`PoissonSolver`] with the requested [`PoissonMethod`].
    pub fn try_new(method: PoissonMethod) -> Result<Self, PdeError> {
        if let PoissonMethod::ConjugateGradient { tol, max_iters } = method {
            if !(tol > 0.0 && tol.is_finite()) {
                return Err(PdeError::InvalidParameter { parameter: "tol" });
            }
            if max_iters == 0 {
                return Err(PdeError::InvalidParameter {
                    parameter: "max_iters",
                });
            }
        }
        Ok(Self { method })
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity for 2D solves.
    #[inline]
    pub const fn scratch_len_2d(&self, width: usize, height: usize) -> usize {
        let cells = width * height;
        match self.method {
            PoissonMethod::ConjugateGradient { .. } => 4 * cells,
            PoissonMethod::SpectralPeriodic => 2 * cells + 2 * height,
        }
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity for 3D CG solves (`4 * width * height * depth`).
    #[inline]
    pub const fn scratch_len_3d(&self, width: usize, height: usize, depth: usize) -> usize {
        4 * width * height * depth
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
        bc: BoundaryCondition,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<PoissonReport, PdeError> {
        let cells = validate_grid_2d(rhs.len(), u.len(), width, height)?;
        let ops = StencilOperators::try_new_2d(StepSize(dx), StepSize(dy))?;
        match self.method {
            PoissonMethod::ConjugateGradient { tol, max_iters } => solve_cg_2d(
                &ops, rhs, u, width, height, cells, bc, tol, max_iters, workspace,
            ),
            PoissonMethod::SpectralPeriodic => {
                if bc != BoundaryCondition::Periodic {
                    return Err(PdeError::InvalidParameter { parameter: "bc" });
                }
                solve_spectral_2d(rhs, u, width, height, dx, dy, workspace)
            }
        }
    }

    /// Solves the 3D Poisson equation $\nabla^2 u = \text{rhs}$ on a `width x height x depth` grid via CG.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn solve_3d(
        &self,
        rhs: &[f64],
        u: &mut [f64],
        width: usize,
        height: usize,
        depth: usize,
        dx: f64,
        dy: f64,
        dz: f64,
        bc: BoundaryCondition,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<PoissonReport, PdeError> {
        let cells = validate_grid_3d(rhs.len(), u.len(), width, height, depth)?;
        let ops = StencilOperators::try_new_3d(StepSize(dx), StepSize(dy), StepSize(dz))?;
        let PoissonMethod::ConjugateGradient { tol, max_iters } = self.method else {
            return Err(PdeError::InvalidParameter {
                parameter: "method",
            });
        };
        solve_cg_3d(
            &ops, rhs, u, width, height, depth, cells, bc, tol, max_iters, workspace,
        )
    }
}

#[inline]
fn validate_grid_2d(
    rhs_len: usize,
    u_len: usize,
    width: usize,
    height: usize,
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
    check_slices(rhs_len, u_len, cells)?;
    Ok(cells)
}

#[inline]
fn validate_grid_3d(
    rhs_len: usize,
    u_len: usize,
    w: usize,
    h: usize,
    d: usize,
) -> Result<usize, PdeError> {
    for (axis, size) in [("width", w), ("height", h), ("depth", d)] {
        if size < 2 {
            return Err(PdeError::InvalidGridDimension { axis, size });
        }
    }
    let cells = w.checked_mul(h).and_then(|wh| wh.checked_mul(d)).ok_or(
        PdeError::InvalidGridDimension {
            axis: "grid",
            size: w,
        },
    )?;
    check_slices(rhs_len, u_len, cells)?;
    Ok(cells)
}

#[inline]
fn check_slices(rhs_len: usize, u_len: usize, cells: usize) -> Result<(), PdeError> {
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
    Ok(())
}

#[verified_engine::verified]
fn apply_neg_laplacian_2d(
    ops: &StencilOperators,
    u: &[f64],
    out: &mut [f64],
    w: usize,
    h: usize,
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
                out[idx] = 0.0;
            } else {
                let (c, l, r, up, dn) = bc.sample_2d(u, w, h, x, y);
                let val = -ops.central_diff_2nd_2d(c, l, r, up, dn);
                out[idx] = if sym_neumann {
                    val * (wy * trapezoidal_axis_weight(x, w))
                } else {
                    val
                };
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn apply_neg_laplacian_3d(
    ops: &StencilOperators,
    u: &[f64],
    out: &mut [f64],
    w: usize,
    h: usize,
    d: usize,
    bc: BoundaryCondition,
) {
    let dirichlet_pin = bc.is_dirichlet();
    let sym_neumann = bc == BoundaryCondition::SymmetricNeumann;
    for z in 0..d {
        let wz = if sym_neumann {
            trapezoidal_axis_weight(z, d)
        } else {
            1.0
        };
        for y in 0..h {
            let wyz = if sym_neumann {
                wz * trapezoidal_axis_weight(y, h)
            } else {
                1.0
            };
            for x in 0..w {
                let idx = flatten_3d_index(x, y, z, w, h);
                if dirichlet_pin
                    && (x == 0 || x + 1 == w || y == 0 || y + 1 == h || z == 0 || z + 1 == d)
                {
                    out[idx] = 0.0;
                } else {
                    let (c, nb) = bc.sample_3d(u, w, h, d, x, y, z);
                    let val = -ops.central_diff_2nd_3d(c, nb);
                    out[idx] = if sym_neumann {
                        val * (wyz * trapezoidal_axis_weight(x, w))
                    } else {
                        val
                    };
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn solve_cg_2d(
    ops: &StencilOperators,
    rhs: &[f64],
    u: &mut [f64],
    w: usize,
    h: usize,
    cells: usize,
    bc: BoundaryCondition,
    tol: f64,
    max_iters: usize,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<PoissonReport, PdeError> {
    let mut ws = workspace.reborrow();
    let mut cur = ws.cursor();
    let b = carve_f64(&mut cur, cells)?;
    let r = carve_f64(&mut cur, cells)?;
    let p = carve_f64(&mut cur, cells)?;
    let ap = carve_f64(&mut cur, cells)?;

    let dirichlet_val = match bc {
        BoundaryCondition::Dirichlet(val) => Some(val),
        _ => None,
    };
    for y in 0..h {
        for x in 0..w {
            let idx = flatten_2d_index(x, y, w);
            if let Some(val) = dirichlet_val
                && (x == 0 || x + 1 == w || y == 0 || y + 1 == h)
            {
                u[idx] = val;
                b[idx] = 0.0;
            } else {
                b[idx] = -rhs[idx];
            }
        }
    }
    let singular = dirichlet_val.is_none();
    let weighting = if bc == BoundaryCondition::SymmetricNeumann {
        CgWeighting::Trapezoidal2D {
            width: w,
            height: h,
        }
    } else {
        CgWeighting::Uniform
    };
    if singular {
        weighting.project_weighted_zero_mean(b);
        weighting.scale_in_place(b);
        project_zero_mean(&mut u[..cells]);
    }
    let homogeneous_bc = if dirichlet_val.is_some() {
        BoundaryCondition::Dirichlet(0.0)
    } else {
        bc
    };
    apply_neg_laplacian_2d(ops, &u[..cells], ap, w, h, bc);
    run_cg_loop(
        &mut u[..cells],
        b,
        r,
        p,
        ap,
        singular,
        weighting,
        tol,
        max_iters,
        |src, dst| apply_neg_laplacian_2d(ops, src, dst, w, h, homogeneous_bc),
    )
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn solve_cg_3d(
    ops: &StencilOperators,
    rhs: &[f64],
    u: &mut [f64],
    w: usize,
    h: usize,
    d: usize,
    cells: usize,
    bc: BoundaryCondition,
    tol: f64,
    max_iters: usize,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<PoissonReport, PdeError> {
    let mut ws = workspace.reborrow();
    let mut cur = ws.cursor();
    let b = carve_f64(&mut cur, cells)?;
    let r = carve_f64(&mut cur, cells)?;
    let p = carve_f64(&mut cur, cells)?;
    let ap = carve_f64(&mut cur, cells)?;

    let dirichlet_val = match bc {
        BoundaryCondition::Dirichlet(val) => Some(val),
        _ => None,
    };
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let idx = flatten_3d_index(x, y, z, w, h);
                if let Some(val) = dirichlet_val
                    && (x == 0 || x + 1 == w || y == 0 || y + 1 == h || z == 0 || z + 1 == d)
                {
                    u[idx] = val;
                    b[idx] = 0.0;
                } else {
                    b[idx] = -rhs[idx];
                }
            }
        }
    }
    let singular = dirichlet_val.is_none();
    let weighting = if bc == BoundaryCondition::SymmetricNeumann {
        CgWeighting::Trapezoidal3D {
            width: w,
            height: h,
            depth: d,
        }
    } else {
        CgWeighting::Uniform
    };
    if singular {
        weighting.project_weighted_zero_mean(b);
        weighting.scale_in_place(b);
        project_zero_mean(&mut u[..cells]);
    }
    let homogeneous_bc = if dirichlet_val.is_some() {
        BoundaryCondition::Dirichlet(0.0)
    } else {
        bc
    };
    apply_neg_laplacian_3d(ops, &u[..cells], ap, w, h, d, bc);
    run_cg_loop(
        &mut u[..cells],
        b,
        r,
        p,
        ap,
        singular,
        weighting,
        tol,
        max_iters,
        |src, dst| apply_neg_laplacian_3d(ops, src, dst, w, h, d, homogeneous_bc),
    )
}
