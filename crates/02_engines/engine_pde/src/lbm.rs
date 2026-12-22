// [cite:engine_pde]
//! `#![no_std]` zero-allocation D2Q9 Bhatnagar-Gross-Krook (BGK) Lattice Boltzmann kernel
//! promoted from `domain_physics` per ADR 20261127.

use crate::error::{PdeError, carve_f64};
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::SolverWorkspace;

/// D2Q9 quadrature weights $w_i$ satisfying $\sum_{i=0}^8 w_i = 1$.
pub const D2Q9_WEIGHTS: [f64; 9] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// D2Q9 discrete horizontal lattice velocity components $c_{ix} \in \{-1, 0, 1\}$.
pub const D2Q9_CX: [i32; 9] = [0, 1, 0, -1, 0, 1, -1, -1, 1];

/// D2Q9 discrete vertical lattice velocity components $c_{iy} \in \{-1, 0, 1\}$.
pub const D2Q9_CY: [i32; 9] = [0, 0, 1, 0, -1, 1, 1, -1, -1];

/// D2Q9 opposite direction lookup table $\bar{i}$ such that $\mathbf{c}_{\bar{i}} = -\mathbf{c}_i$.
pub const D2Q9_OPPOSITE: [usize; 9] = [0, 3, 4, 1, 2, 7, 8, 5, 6];

/// Vertical ($y$-axis) boundary condition for [`D2Q9BgkStepper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LbmBoundaryY {
    /// Halfway no-slip bounce-back walls at $y = -1/2$ and $y = H - 1/2$ (channel / Poiseuille flow).
    #[default]
    BounceBack,
    /// Periodic wrap-around along the $y$-axis.
    Periodic,
}

/// Diagnostic summary returned by [`D2Q9BgkStepper::step_soa`] and [`D2Q9BgkStepper::step_in_place`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LbmStepReport {
    /// Total hydrodynamic drag force accumulated on bounce-back obstacle cells.
    pub drag_force: f64,
    /// Total hydrodynamic lift force accumulated on bounce-back obstacle cells.
    pub lift_force: f64,
    /// `true` when all updated macroscopic density and velocity fields remain finite.
    pub all_finite: bool,
}

/// Evaluates the D2Q9 truncated Maxwell-Boltzmann equilibrium distribution $f_i^{\text{eq}}(\rho, \mathbf{u})$.
#[inline(always)]
#[verified_engine::verified]
#[must_use]
pub fn d2q9_equilibrium(rho: f64, ux: f64, uy: f64) -> [f64; 9] {
    let u2_term = 1.0 - 1.5 * (ux * ux + uy * uy);
    let rho_w0 = rho * (4.0 / 9.0);
    let rho_ws = rho * (1.0 / 9.0);
    let rho_wd = rho * (1.0 / 36.0);
    let ux3 = 3.0 * ux;
    let uy3 = 3.0 * uy;
    let e13 = u2_term + 4.5 * ux * ux;
    let e24 = u2_term + 4.5 * uy * uy;
    let d5 = ux + uy;
    let d6 = uy - ux;
    let d5_3 = 3.0 * d5;
    let d6_3 = 3.0 * d6;
    let e57 = u2_term + 4.5 * d5 * d5;
    let e68 = u2_term + 4.5 * d6 * d6;

    [
        rho_w0 * u2_term,
        rho_ws * (e13 + ux3),
        rho_ws * (e24 + uy3),
        rho_ws * (e13 - ux3),
        rho_ws * (e24 - uy3),
        rho_wd * (e57 + d5_3),
        rho_wd * (e68 + d6_3),
        rho_wd * (e57 - d5_3),
        rho_wd * (e68 - d6_3),
    ]
}

/// Computes macroscopic density and velocity $(\rho, u_x, u_y)$ branchlessly, returning
/// `(0.0, 0.0, 0.0)` when $\rho \le 0$ without producing `NaN`.
#[inline(always)]
#[verified_engine::verified]
#[must_use]
pub fn d2q9_macroscopic_branchless(f: &[f64; 9]) -> (f64, f64, f64) {
    let rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    let jx = (f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7]);
    let jy = (f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8]);
    let positive = if rho > 0.0 { 1.0 } else { 0.0 };
    let safe_rho = if rho > f64::MIN_POSITIVE {
        rho
    } else {
        f64::MIN_POSITIVE
    };
    let inv_rho = positive / safe_rho;
    (rho * positive, jx * inv_rho, jy * inv_rho)
}

/// Computes macroscopic density and velocity $(\rho, u_x, u_y)$ from 9 local D2Q9 populations.
#[inline(always)]
#[verified_engine::verified]
#[must_use]
pub fn d2q9_macroscopic(f: &[f64; 9]) -> (f64, f64, f64) {
    d2q9_macroscopic_branchless(f)
}

/// Applies single-relaxation-time BGK relaxation $f_k \leftarrow (1 - \omega) f_k + \omega f_k^{\text{eq}}$
/// for an arbitrary $Q$-velocity population slice.
#[inline(always)]
#[verified_engine::verified]
pub fn bgk_relax<const Q: usize>(f: &mut [f64; Q], eq: &[f64; Q], tau: f64) {
    let omega = 1.0 / tau;
    let one_minus_omega = 1.0 - omega;
    for k in 0..Q {
        f[k] = one_minus_omega * f[k] + omega * eq[k];
    }
}

/// Performs fused branchless D2Q9 BGK collision in place using precomputed $\omega = 1 / \tau$
/// and returns $(\rho, u_x, u_y)$.
#[inline(always)]
#[verified_engine::verified]
pub fn d2q9_bgk_collide_omega(f: &mut [f64; 9], omega: f64) -> (f64, f64, f64) {
    let (rho, ux, uy) = d2q9_macroscopic_branchless(f);
    let one_minus_omega = 1.0 - omega;
    let omega_eq = d2q9_equilibrium(rho * omega, ux, uy);
    for k in 0..9 {
        f[k] = one_minus_omega * f[k] + omega_eq[k];
    }
    (rho, ux, uy)
}

/// Performs local D2Q9 BGK collision in place and returns $(\rho, u_x, u_y)$.
#[inline(always)]
#[verified_engine::verified]
pub fn d2q9_bgk_collide(f: &mut [f64; 9], tau: f64) -> (f64, f64, f64) {
    d2q9_bgk_collide_omega(f, 1.0 / tau)
}

/// Performs local D2Q9 BGK collision with Guo (2002) body-force scheme $(F_x, F_y)$ in place
/// and returns physical $(\rho, u_x, u_y)$ with $u = (\sum c_i f_i + \frac{1}{2} F) / \rho$.
#[inline(always)]
#[verified_engine::verified]
pub fn d2q9_bgk_collide_with_forcing(
    f: &mut [f64; 9],
    tau: f64,
    fx: f64,
    fy: f64,
) -> (f64, f64, f64) {
    let rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    let jx = (f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7]);
    let jy = (f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8]);
    let inv_rho = if rho > 0.0 { 1.0 / rho } else { 0.0 };
    let ux = (jx + 0.5 * fx) * inv_rho;
    let uy = (jy + 0.5 * fy) * inv_rho;
    let eq = d2q9_equilibrium(rho, ux, uy);
    let omega = 1.0 / tau;
    let one_minus_omega = 1.0 - omega;
    let force_prefactor = 1.0 - 0.5 * omega;
    for k in 0..9 {
        let cx = D2Q9_CX[k] as f64;
        let cy = D2Q9_CY[k] as f64;
        let cu = cx * ux + cy * uy;
        let sx = 3.0 * (cx - ux) + 9.0 * cu * cx;
        let sy = 3.0 * (cy - uy) + 9.0 * cu * cy;
        let source_k = force_prefactor * D2Q9_WEIGHTS[k] * (sx * fx + sy * fy);
        f[k] = one_minus_omega * f[k] + omega * eq[k] + source_k;
    }
    (rho, ux, uy)
}

/// `#![no_std]` zero-allocation D2Q9 BGK Lattice Boltzmann stepper operating on flat SoA planes.
///
/// Populations are stored in 9 contiguous planes of length `width * height` (`9 * width * height`
/// total `f64`s), with plane `k` occupying `[k * cells .. (k + 1) * cells]`.
///
/// Reference: Qian, d'Humières & Lallemand (1992), DOI: `10.1209/0295-5075/17/6/001`;
/// Guo, Zheng & Shi (2002), DOI: `10.1103/PhysRevE.65.046308`;
/// [`docs/math_specs/engine_pde.md`](../../../../docs/math_specs/engine_pde.md).
///
/// # Stability
/// Requires relaxation time $\tau > 0.5$ ($\nu = (\tau - 0.5) / 3 > 0$) and low lattice Mach
/// number $|\mathbf{u}| \ll c_s = 1/\sqrt{3}$.
///
/// # Domain of Validity
/// Weakly compressible 2D isothermal Newtonian flows with periodic $x$-boundaries and configurable
/// `BounceBack` or `Periodic` $y$-boundaries plus optional obstacle masks.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct D2Q9BgkStepper {
    tau: f64,
    fx: f64,
    fy: f64,
    boundary_y: LbmBoundaryY,
}

impl D2Q9BgkStepper {
    /// Fallibly constructs a zero-forcing D2Q9 BGK stepper with relaxation time `tau > 0.5`.
    pub fn try_new(tau: f64, boundary_y: LbmBoundaryY) -> Result<Self, PdeError> {
        Self::try_new_with_forcing(tau, 0.0, 0.0, boundary_y)
    }

    /// Fallibly constructs a D2Q9 BGK stepper with Guo body force `(fx, fy)`.
    pub fn try_new_with_forcing(
        tau: f64,
        fx: f64,
        fy: f64,
        boundary_y: LbmBoundaryY,
    ) -> Result<Self, PdeError> {
        if !(tau > 0.5 && tau.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "tau" });
        }
        if !fx.is_finite() {
            return Err(PdeError::InvalidParameter { parameter: "fx" });
        }
        if !fy.is_finite() {
            return Err(PdeError::InvalidParameter { parameter: "fy" });
        }
        Ok(Self {
            tau,
            fx,
            fy,
            boundary_y,
        })
    }

    /// Relaxation time $\tau$.
    #[inline]
    #[must_use]
    pub const fn tau(&self) -> f64 {
        self.tau
    }

    /// Kinematic lattice viscosity $\nu = (\tau - 0.5) / 3$.
    #[inline]
    #[must_use]
    pub const fn viscosity(&self) -> f64 {
        (self.tau - 0.5) / 3.0
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity required by [`Self::step_in_place`] (`9 * width * height`).
    #[inline]
    #[must_use]
    pub const fn scratch_len(width: usize, height: usize) -> usize {
        9 * width * height
    }

    /// Initializes flat SoA distribution buffer `f_planes` (`9 * width * height`) to uniform equilibrium.
    #[verified_engine::verified]
    pub fn init_equilibrium(
        width: usize,
        height: usize,
        rho0: f64,
        ux0: f64,
        uy0: f64,
        f_planes: &mut [f64],
    ) -> Result<(), PdeError> {
        for (parameter, val) in [("rho0", rho0), ("ux0", ux0), ("uy0", uy0)] {
            if !val.is_finite() {
                return Err(PdeError::InvalidParameter { parameter });
            }
        }
        let cells = validate_lbm_dims(width, height)?;
        let req = checked_lbm_total(cells)?;
        if f_planes.len() < req {
            return Err(PdeError::BufferTooSmall {
                buffer: "f_dst",
                required: req,
                actual: f_planes.len(),
            });
        }
        let eq = d2q9_equilibrium(rho0, ux0, uy0);
        for (k, &val) in eq.iter().enumerate() {
            f_planes[k * cells..(k + 1) * cells].fill(val);
        }
        Ok(())
    }

    /// Executes one fused pull-stream + BGK collision step from `f_src` into `f_dst` (`9 * cells`).
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn step_soa(
        &self,
        width: usize,
        height: usize,
        f_src: &[f64],
        f_dst: &mut [f64],
        obstacles: Option<&[bool]>,
        rho_out: &mut [f64],
        ux_out: &mut [f64],
        uy_out: &mut [f64],
    ) -> Result<LbmStepReport, PdeError> {
        let cells = validate_lbm_buffers(
            width,
            height,
            f_src.len(),
            f_dst.len(),
            obstacles.map(<[bool]>::len),
            rho_out.len(),
            ux_out.len(),
            uy_out.len(),
        )?;
        let has_forcing = self.fx != 0.0 || self.fy != 0.0;
        let omega = 1.0 / self.tau;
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
                let (mut p, cd, cl) = pull_cell(
                    f_src,
                    obstacles,
                    width,
                    height,
                    cells,
                    x,
                    y,
                    self.boundary_y,
                );
                drag += cd;
                lift += cl;
                let (rho, ux, uy) = if has_forcing {
                    d2q9_bgk_collide_with_forcing(&mut p, self.tau, self.fx, self.fy)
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
        all_finite &= drag.is_finite() && lift.is_finite();
        Ok(LbmStepReport {
            drag_force: drag,
            lift_force: lift,
            all_finite,
        })
    }

    /// Executes one fused pull-stream + BGK collision step in place on `f_planes` using [`SolverWorkspace`].
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn step_in_place(
        &self,
        width: usize,
        height: usize,
        f_planes: &mut [f64],
        obstacles: Option<&[bool]>,
        rho_out: &mut [f64],
        ux_out: &mut [f64],
        uy_out: &mut [f64],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<LbmStepReport, PdeError> {
        let cells = validate_lbm_dims(width, height)?;
        let total = checked_lbm_total(cells)?;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let f_tmp = carve_f64(&mut cur, total)?;
        let rep = self.step_soa(
            width, height, f_planes, f_tmp, obstacles, rho_out, ux_out, uy_out,
        )?;
        f_planes[..total].copy_from_slice(f_tmp);
        Ok(rep)
    }
}

fn validate_lbm_dims(width: usize, height: usize) -> Result<usize, PdeError> {
    if width == 0 {
        return Err(PdeError::InvalidGridDimension {
            axis: "width",
            size: width,
        });
    }
    if height == 0 {
        return Err(PdeError::InvalidGridDimension {
            axis: "height",
            size: height,
        });
    }
    width
        .checked_mul(height)
        .ok_or(PdeError::InvalidGridDimension {
            axis: "grid",
            size: width,
        })
}

fn checked_lbm_total(cells: usize) -> Result<usize, PdeError> {
    cells.checked_mul(9).ok_or(PdeError::InvalidGridDimension {
        axis: "grid",
        size: cells,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_lbm_buffers(
    width: usize,
    height: usize,
    src_len: usize,
    dst_len: usize,
    obs_len: Option<usize>,
    rho_len: usize,
    ux_len: usize,
    uy_len: usize,
) -> Result<usize, PdeError> {
    let cells = validate_lbm_dims(width, height)?;
    let req9 = checked_lbm_total(cells)?;
    for (buffer, required, actual) in [
        ("f_src", req9, src_len),
        ("f_dst", req9, dst_len),
        ("rho", cells, rho_len),
        ("ux", cells, ux_len),
        ("uy", cells, uy_len),
    ] {
        if actual < required {
            return Err(PdeError::BufferTooSmall {
                buffer,
                required,
                actual,
            });
        }
    }
    if let Some(ol) = obs_len
        && ol < cells
    {
        return Err(PdeError::BufferTooSmall {
            buffer: "obstacles",
            required: cells,
            actual: ol,
        });
    }
    Ok(cells)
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
