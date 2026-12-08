// [cite:engine_pde]
//! `#![no_std]` zero-allocation 2D damped wave equation Verlet stepper with variable-step ratio scaling.

use crate::boundary::BoundaryCondition;
use crate::error::{PdeError, carve_f64};
use crate::stencil::StencilOperators;
use math_commons::math_kernel::types::{StepSize, flatten_2d_index};
use math_memory::SolverWorkspace;

/// `#![no_std]` zero-allocation 2D hyperbolic wave equation stepper
/// $u_{tt} + \gamma u_t = c^2 \nabla^2 u$ with exact step-ratio Verlet scaling $r = \Delta t / \Delta t_{\text{prev}}$.
///
/// Reference: LeVeque (2007), *Finite Difference Methods for Ordinary and Partial Differential Equations*,
/// DOI: 10.1137/1.9780898717839; [`docs/math_specs/engine_pde.md`](../../../../docs/math_specs/engine_pde.md).
///
/// # Stability
/// Second-order accurate in space and time across variable time-step changes when satisfying the
/// 2D CFL bound $c\,\Delta t \sqrt{\Delta x^{-2} + \Delta y^{-2}} \le 1$.
///
/// # Domain of Validity
/// Requires `width >= 2`, `height >= 2`, `dx > 0`, `dy > 0`, `wave_speed >= 0`, `damping >= 0`,
/// `dt > 0`, and workspace capacity at least [`Self::scratch_len`]`(width, height)`.
///
/// # Example
///
/// ```
/// use engine_pde::{BoundaryCondition, ScalarWorkspace, VerletWave2DStepper};
///
/// let n = 16_usize;
/// let dx = 1.0 / ((n - 1) as f64);
/// let mut u_prev = [0.0_f64; 256];
/// let mut u_curr = [0.0_f64; 256];
/// let mut u_next = [0.0_f64; 256];
/// for y in 0..n {
///     for x in 0..n {
///         let val = (core::f64::consts::PI * (x as f64) * dx).sin()
///             * (core::f64::consts::PI * (y as f64) * dx).sin();
///         u_curr[y * n + x] = val;
///         u_prev[y * n + x] = val;
///     }
/// }
/// let mut scratch = [0.0_f64; 512];
/// let mut ws = ScalarWorkspace::new(&mut scratch);
/// let stepper = VerletWave2DStepper::try_new(dx, dx, 1.0, 0.0, BoundaryCondition::Dirichlet(0.0)).unwrap();
/// stepper.step_stationary(&u_curr, &mut u_next, n, n, 0.01, &mut ws).unwrap();
/// assert!(u_next[8 * n + 8] < u_curr[8 * n + 8]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VerletWave2DStepper {
    ops: StencilOperators,
    wave_speed: f64,
    damping: f64,
    bc: BoundaryCondition,
}

impl VerletWave2DStepper {
    /// Fallibly constructs a [`VerletWave2DStepper`].
    pub fn try_new(
        dx: f64,
        dy: f64,
        wave_speed: f64,
        damping: f64,
        bc: BoundaryCondition,
    ) -> Result<Self, PdeError> {
        let ops = StencilOperators::try_new_2d(StepSize(dx), StepSize(dy))?;
        if !(wave_speed >= 0.0 && wave_speed.is_finite()) {
            return Err(PdeError::InvalidParameter {
                parameter: "wave_speed",
            });
        }
        if !(damping >= 0.0 && damping.is_finite()) {
            return Err(PdeError::InvalidParameter {
                parameter: "damping",
            });
        }
        Ok(Self {
            ops,
            wave_speed,
            damping,
            bc,
        })
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity (`width * height`).
    #[inline]
    pub const fn scratch_len(width: usize, height: usize) -> usize {
        width * height
    }

    /// First step from a stationary initial condition ($u_t(0) = 0$) using half-step Taylor update.
    #[verified_engine::verified]
    pub fn step_stationary(
        &self,
        u_curr: &[f64],
        u_next: &mut [f64],
        width: usize,
        height: usize,
        dt: f64,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<(), PdeError> {
        let cells = validate_wave_dims(u_curr.len(), u_curr.len(), u_next.len(), width, height)?;
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "dt" });
        }
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let lap = carve_f64(&mut cur, cells)?;
        self.ops
            .compute_laplacian_2d(u_curr, width, height, self.bc, lap);
        let c2 = self.wave_speed * self.wave_speed;
        let gamma = 0.5 * self.damping * dt;
        let coeff = 0.5 * dt * dt / (1.0 + gamma);
        let dirichlet_val = match self.bc {
            BoundaryCondition::Dirichlet(v) => Some(v),
            _ => None,
        };
        for y in 0..height {
            for x in 0..width {
                let idx = flatten_2d_index(x, y, width);
                if let Some(val) = dirichlet_val
                    && (x == 0 || x + 1 == width || y == 0 || y + 1 == height)
                {
                    u_next[idx] = val;
                } else {
                    u_next[idx] = u_curr[idx] + coeff * (c2 * lap[idx]);
                }
            }
        }
        Ok(())
    }

    /// Advances the 2D wave field by `dt` given previous step `prev_dt` using step-ratio scaling
    /// $r = \Delta t / \Delta t_{\text{prev}}$:
    /// $$u^{n+1} = \frac{(1 + r) u^n - (r - \alpha) u^{n-1} + \frac{1}{2}\Delta t(\Delta t + \Delta t_{\text{prev}}) c^2 \nabla^2 u^n}{1 + \alpha}.$$
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn step_variable_dt(
        &self,
        u_prev: &[f64],
        u_curr: &[f64],
        u_next: &mut [f64],
        width: usize,
        height: usize,
        dt: f64,
        prev_dt: f64,
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<(), PdeError> {
        let cells = validate_wave_dims(u_prev.len(), u_curr.len(), u_next.len(), width, height)?;
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "dt" });
        }
        if !(prev_dt > 0.0 && prev_dt.is_finite()) {
            return Err(PdeError::InvalidParameter {
                parameter: "prev_dt",
            });
        }
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let lap = carve_f64(&mut cur, cells)?;
        self.ops
            .compute_laplacian_2d(u_curr, width, height, self.bc, lap);

        let r = dt / prev_dt;
        let alpha = 0.5 * self.damping * dt;
        let inv_denom = 1.0 / (1.0 + alpha);
        let dt_eff_sq = 0.5 * dt * (dt + prev_dt);
        let c2 = self.wave_speed * self.wave_speed;
        let dirichlet_val = match self.bc {
            BoundaryCondition::Dirichlet(v) => Some(v),
            _ => None,
        };

        for y in 0..height {
            for x in 0..width {
                let idx = flatten_2d_index(x, y, width);
                if let Some(val) = dirichlet_val
                    && (x == 0 || x + 1 == width || y == 0 || y + 1 == height)
                {
                    u_next[idx] = val;
                } else {
                    let num = (1.0 + r) * u_curr[idx] - (r - alpha) * u_prev[idx]
                        + dt_eff_sq * c2 * lap[idx];
                    u_next[idx] = num * inv_denom;
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn validate_wave_dims(
    prev_len: usize,
    curr_len: usize,
    next_len: usize,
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
    for (buffer, actual) in [
        ("u_prev", prev_len),
        ("u_curr", curr_len),
        ("u_next", next_len),
    ] {
        if actual < cells {
            return Err(PdeError::BufferTooSmall {
                buffer,
                required: cells,
                actual,
            });
        }
    }
    Ok(cells)
}
