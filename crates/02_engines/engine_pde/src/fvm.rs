// [cite:engine_pde]
//! `#![no_std]` zero-allocation 1D and 2D conservative Finite Volume Method (FVM) steppers
//! with MUSCL TVD slope limiters, Rusanov numerical fluxes, and SSP-RK2 time integration.

use crate::error::{PdeError, carve_f64};
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::SolverWorkspace;
use math_scalars::GridBoundary;

/// TVD slope limiter for MUSCL piecewise-linear finite-volume face reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FluxLimiter {
    /// First-order piecewise-constant Godunov / Rusanov reconstruction ($\phi(r) = 0$).
    None,
    /// Minmod TVD limiter ($\phi(r) = \max(0, \min(1, r))$).
    #[default]
    Minmod,
    /// Van Leer smooth TVD limiter ($\phi(r) = (r + |r|) / (1 + |r|)$).
    VanLeer,
    /// Superbee compressive TVD limiter ($\phi(r) = \max(0, \min(2r, 1), \min(r, 2))$).
    Superbee,
}

impl FluxLimiter {
    /// Evaluates the limited slope for left difference `dl` and right difference `dr`.
    #[inline]
    #[must_use]
    pub fn limited_slope(self, dl: f64, dr: f64) -> f64 {
        if matches!(self, Self::None) || dl * dr <= 0.0 {
            return 0.0;
        }
        let abs_l = dl.abs();
        let abs_r = dr.abs();
        let sign = if dl > 0.0 { 1.0 } else { -1.0 };
        match self {
            Self::None => 0.0,
            Self::Minmod => sign * abs_l.min(abs_r),
            Self::VanLeer => (2.0 * dl * dr) / (dl + dr),
            Self::Superbee => {
                let s1 = (2.0 * abs_l).min(abs_r);
                let s2 = abs_l.min(2.0 * abs_r);
                sign * s1.max(s2)
            }
        }
    }
}

/// `#![no_std]` zero-allocation 1D and 2D conservative Finite Volume Method stepper for
/// $\partial_t u + \nabla \cdot \mathbf{f}(u) = 0$.
///
/// Combines MUSCL TVD slope-limited reconstruction, local Lax-Friedrichs (Rusanov) numerical
/// interface fluxes, and Strong Stability Preserving RK2 (Heun) time integration.
///
/// Reference: LeVeque (2002), *Finite Volume Methods for Hyperbolic Problems*,
/// DOI: 10.1017/CBO9780511791253; [`docs/math_specs/engine_pde.md`](../../../../docs/math_specs/engine_pde.md).
///
/// # Stability
/// Total Variation Diminishing (TVD) and strictly mass-conserving under `Periodic` and `Neumann`
/// boundaries when the Courant number $\nu = \Delta t \max |f'(u)| / \Delta x \le 1$ (or $\le 0.5$ in 2D).
///
/// # Domain of Validity
/// Requires finite `dx > 0` (`dy > 0` in 2D), `dt > 0`, grid extents `>= 2`, and workspace capacity
/// at least [`Self::scratch_len_1d`] or [`Self::scratch_len_2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FvmConservationStepper {
    limiter: FluxLimiter,
}

impl FvmConservationStepper {
    /// Constructs a conservative FVM stepper using the requested TVD [`FluxLimiter`].
    #[inline]
    #[must_use]
    pub const fn new(limiter: FluxLimiter) -> Self {
        Self { limiter }
    }

    /// Configured TVD slope limiter.
    #[inline]
    #[must_use]
    pub const fn limiter(&self) -> FluxLimiter {
        self.limiter
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity for 1D steps (`3 * n`).
    #[inline]
    #[must_use]
    pub const fn scratch_len_1d(n: usize) -> usize {
        3 * n
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity for 2D steps (`3 * width * height`).
    #[inline]
    #[must_use]
    pub const fn scratch_len_2d(width: usize, height: usize) -> usize {
        3 * width * height
    }

    /// Advances a 1D cell-averaged scalar field `u` in place by `dt` under $\partial_t u + \partial_x f(u) = 0$.
    ///
    /// Returns the maximum observed Courant number $\max(|f'(u)|) \Delta t / \Delta x$.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn step_1d<F, S>(
        &self,
        u: &mut [f64],
        dx: f64,
        dt: f64,
        bc: GridBoundary<f64>,
        flux: F,
        wave_speed: S,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<f64, PdeError>
    where
        F: Fn(f64) -> f64,
        S: Fn(f64) -> f64,
    {
        let n = u.len();
        if n < 2 {
            return Err(PdeError::InvalidGridDimension { axis: "n", size: n });
        }
        validate_step_params(dx, 1.0, dt)?;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let stage = carve_f64(&mut cur, n)?;
        let rhs1 = carve_f64(&mut cur, n)?;
        let rhs2 = carve_f64(&mut cur, n)?;

        let cfl1 = eval_rhs_1d(u, rhs1, dx, bc, self.limiter, &flux, &wave_speed) * dt;
        if matches!(self.limiter, FluxLimiter::None) {
            for i in 0..n {
                u[i] += dt * rhs1[i];
            }
            return Ok(cfl1);
        }
        for i in 0..n {
            stage[i] = u[i] + dt * rhs1[i];
        }
        let cfl2 = eval_rhs_1d(stage, rhs2, dx, bc, self.limiter, &flux, &wave_speed) * dt;
        for i in 0..n {
            u[i] = 0.5 * u[i] + 0.5 * (stage[i] + dt * rhs2[i]);
        }
        Ok(cfl1.max(cfl2))
    }

    /// Advances a 2D cell-averaged scalar field `u` (`width x height`) in place by `dt` under
    /// $\partial_t u + \partial_x f(u) + \partial_y g(u) = 0$.
    ///
    /// Returns the maximum observed combined Courant number.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn step_2d<Fx, Fy, Sx, Sy>(
        &self,
        u: &mut [f64],
        width: usize,
        height: usize,
        dx: f64,
        dy: f64,
        dt: f64,
        bc: GridBoundary<f64>,
        flux_x: Fx,
        flux_y: Fy,
        speed_x: Sx,
        speed_y: Sy,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<f64, PdeError>
    where
        Fx: Fn(f64) -> f64,
        Fy: Fn(f64) -> f64,
        Sx: Fn(f64) -> f64,
        Sy: Fn(f64) -> f64,
    {
        let cells = validate_2d_fvm(u.len(), width, height, dx, dy, dt)?;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let stage = carve_f64(&mut cur, cells)?;
        let rhs1 = carve_f64(&mut cur, cells)?;
        let rhs2 = carve_f64(&mut cur, cells)?;

        let cfl1 = eval_rhs_2d(
            &u[..cells],
            rhs1,
            width,
            height,
            dx,
            dy,
            bc,
            self.limiter,
            &flux_x,
            &flux_y,
            &speed_x,
            &speed_y,
        ) * dt;
        if matches!(self.limiter, FluxLimiter::None) {
            for i in 0..cells {
                u[i] += dt * rhs1[i];
            }
            return Ok(cfl1);
        }
        for i in 0..cells {
            stage[i] = u[i] + dt * rhs1[i];
        }
        let cfl2 = eval_rhs_2d(
            stage,
            rhs2,
            width,
            height,
            dx,
            dy,
            bc,
            self.limiter,
            &flux_x,
            &flux_y,
            &speed_x,
            &speed_y,
        ) * dt;
        for i in 0..cells {
            u[i] = 0.5 * u[i] + 0.5 * (stage[i] + dt * rhs2[i]);
        }
        Ok(cfl1.max(cfl2))
    }
}

fn validate_step_params(dx: f64, dy: f64, dt: f64) -> Result<(), PdeError> {
    if !(dx > 0.0 && dx.is_finite()) {
        return Err(PdeError::InvalidParameter { parameter: "dx" });
    }
    if !(dy > 0.0 && dy.is_finite()) {
        return Err(PdeError::InvalidParameter { parameter: "dy" });
    }
    if !(dt > 0.0 && dt.is_finite()) {
        return Err(PdeError::InvalidParameter { parameter: "dt" });
    }
    Ok(())
}

fn validate_2d_fvm(
    u_len: usize,
    width: usize,
    height: usize,
    dx: f64,
    dy: f64,
    dt: f64,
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
    validate_step_params(dx, dy, dt)?;
    let cells = width
        .checked_mul(height)
        .ok_or(PdeError::InvalidGridDimension {
            axis: "grid",
            size: width,
        })?;
    if u_len < cells {
        return Err(PdeError::BufferTooSmall {
            buffer: "u",
            required: cells,
            actual: u_len,
        });
    }
    Ok(cells)
}

#[inline]
fn rusanov_flux<F, S>(ul: f64, ur: f64, flux: &F, speed: &S) -> (f64, f64)
where
    F: Fn(f64) -> f64,
    S: Fn(f64) -> f64,
{
    let alpha = speed(ul).abs().max(speed(ur).abs());
    let f = 0.5 * (flux(ul) + flux(ur)) - 0.5 * alpha * (ur - ul);
    (f, alpha)
}

#[inline]
fn sample_1d_cell(u: &[f64], i: isize, bc: GridBoundary<f64>) -> f64 {
    let n = u.len() as isize;
    if i >= 0 && i < n {
        return u[i as usize];
    }
    match bc {
        GridBoundary::Periodic => {
            let wrapped = i.rem_euclid(n) as usize;
            u[wrapped]
        }
        GridBoundary::Neumann | GridBoundary::SymmetricNeumann => {
            let clamped = i.clamp(0, n - 1) as usize;
            u[clamped]
        }
        GridBoundary::Dirichlet(v) => v,
    }
}

#[verified_engine::verified]
fn eval_rhs_1d<F, S>(
    u: &[f64],
    rhs: &mut [f64],
    dx: f64,
    bc: GridBoundary<f64>,
    limiter: FluxLimiter,
    flux: &F,
    speed: &S,
) -> f64
where
    F: Fn(f64) -> f64,
    S: Fn(f64) -> f64,
{
    let n = u.len();
    let inv_dx = 1.0 / dx;
    rhs.fill(0.0);
    let mut max_alpha = 0.0_f64;

    // Loop over interior + boundary interfaces j = 0..=n (face between j-1 and j).
    for face in 0..=n {
        if matches!(bc, GridBoundary::Periodic) && face == n {
            continue;
        }
        let j = face as isize;
        let u_mm = sample_1d_cell(u, j - 2, bc);
        let u_m = sample_1d_cell(u, j - 1, bc);
        let u_p = sample_1d_cell(u, j, bc);
        let u_pp = sample_1d_cell(u, j + 1, bc);

        let slope_l = limiter.limited_slope(u_m - u_mm, u_p - u_m);
        let slope_r = limiter.limited_slope(u_p - u_m, u_pp - u_p);
        let ul = u_m + 0.5 * slope_l;
        let ur = u_p - 0.5 * slope_r;

        let (f_face, alpha) = rusanov_flux(ul, ur, flux, speed);
        max_alpha = max_alpha.max(alpha);

        if face > 0 {
            rhs[face - 1] -= inv_dx * f_face;
        } else if matches!(bc, GridBoundary::Periodic) {
            rhs[n - 1] -= inv_dx * f_face;
        }
        if face < n {
            rhs[face] += inv_dx * f_face;
        }
    }
    max_alpha * inv_dx
}

#[inline]
fn sample_2d_cell(u: &[f64], w: usize, h: usize, x: isize, y: isize, bc: GridBoundary<f64>) -> f64 {
    let wi = w as isize;
    let hi = h as isize;
    let resolve = |coord: isize, len: isize| -> Option<usize> {
        if coord >= 0 && coord < len {
            Some(coord as usize)
        } else {
            match bc {
                GridBoundary::Periodic => Some(coord.rem_euclid(len) as usize),
                GridBoundary::Neumann | GridBoundary::SymmetricNeumann => {
                    Some(coord.clamp(0, len - 1) as usize)
                }
                GridBoundary::Dirichlet(_) => None,
            }
        }
    };
    match (resolve(x, wi), resolve(y, hi)) {
        (Some(rx), Some(ry)) => u[flatten_2d_index(rx, ry, w)],
        _ => match bc {
            GridBoundary::Dirichlet(v) => v,
            _ => 0.0,
        },
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn eval_rhs_2d<Fx, Fy, Sx, Sy>(
    u: &[f64],
    rhs: &mut [f64],
    w: usize,
    h: usize,
    dx: f64,
    dy: f64,
    bc: GridBoundary<f64>,
    limiter: FluxLimiter,
    flux_x: &Fx,
    flux_y: &Fy,
    speed_x: &Sx,
    speed_y: &Sy,
) -> f64
where
    Fx: Fn(f64) -> f64,
    Fy: Fn(f64) -> f64,
    Sx: Fn(f64) -> f64,
    Sy: Fn(f64) -> f64,
{
    rhs.fill(0.0);
    let max_x = sweep_x_faces_2d(u, rhs, w, h, 1.0 / dx, bc, limiter, flux_x, speed_x);
    let max_y = sweep_y_faces_2d(u, rhs, w, h, 1.0 / dy, bc, limiter, flux_y, speed_y);
    max_x + max_y
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn sweep_x_faces_2d<F, S>(
    u: &[f64],
    rhs: &mut [f64],
    w: usize,
    h: usize,
    inv_dx: f64,
    bc: GridBoundary<f64>,
    limiter: FluxLimiter,
    flux: &F,
    speed: &S,
) -> f64
where
    F: Fn(f64) -> f64,
    S: Fn(f64) -> f64,
{
    let mut max_alpha = 0.0_f64;
    for y in 0..h {
        let yi = y as isize;
        for face in 0..=w {
            if matches!(bc, GridBoundary::Periodic) && face == w {
                continue;
            }
            let xi = face as isize;
            let u_mm = sample_2d_cell(u, w, h, xi - 2, yi, bc);
            let u_m = sample_2d_cell(u, w, h, xi - 1, yi, bc);
            let u_p = sample_2d_cell(u, w, h, xi, yi, bc);
            let u_pp = sample_2d_cell(u, w, h, xi + 1, yi, bc);
            let ul = u_m + 0.5 * limiter.limited_slope(u_m - u_mm, u_p - u_m);
            let ur = u_p - 0.5 * limiter.limited_slope(u_p - u_m, u_pp - u_p);
            let (f_face, alpha) = rusanov_flux(ul, ur, flux, speed);
            max_alpha = max_alpha.max(alpha);
            if face > 0 {
                rhs[flatten_2d_index(face - 1, y, w)] -= inv_dx * f_face;
            } else if matches!(bc, GridBoundary::Periodic) {
                rhs[flatten_2d_index(w - 1, y, w)] -= inv_dx * f_face;
            }
            if face < w {
                rhs[flatten_2d_index(face, y, w)] += inv_dx * f_face;
            }
        }
    }
    max_alpha * inv_dx
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn sweep_y_faces_2d<F, S>(
    u: &[f64],
    rhs: &mut [f64],
    w: usize,
    h: usize,
    inv_dy: f64,
    bc: GridBoundary<f64>,
    limiter: FluxLimiter,
    flux: &F,
    speed: &S,
) -> f64
where
    F: Fn(f64) -> f64,
    S: Fn(f64) -> f64,
{
    let mut max_alpha = 0.0_f64;
    for x in 0..w {
        let xi = x as isize;
        for face in 0..=h {
            if matches!(bc, GridBoundary::Periodic) && face == h {
                continue;
            }
            let yi = face as isize;
            let u_mm = sample_2d_cell(u, w, h, xi, yi - 2, bc);
            let u_m = sample_2d_cell(u, w, h, xi, yi - 1, bc);
            let u_p = sample_2d_cell(u, w, h, xi, yi, bc);
            let u_pp = sample_2d_cell(u, w, h, xi, yi + 1, bc);
            let ul = u_m + 0.5 * limiter.limited_slope(u_m - u_mm, u_p - u_m);
            let ur = u_p - 0.5 * limiter.limited_slope(u_p - u_m, u_pp - u_p);
            let (f_face, alpha) = rusanov_flux(ul, ur, flux, speed);
            max_alpha = max_alpha.max(alpha);
            if face > 0 {
                rhs[flatten_2d_index(x, face - 1, w)] -= inv_dy * f_face;
            } else if matches!(bc, GridBoundary::Periodic) {
                rhs[flatten_2d_index(x, h - 1, w)] -= inv_dy * f_face;
            }
            if face < h {
                rhs[flatten_2d_index(x, face, w)] += inv_dy * f_face;
            }
        }
    }
    max_alpha * inv_dy
}
