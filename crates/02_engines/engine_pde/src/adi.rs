// [cite:engine_pde]
//! `#![no_std]` zero-allocation 2D Peaceman-Rachford Alternating Direction Implicit (`ADI`) parabolic stepper.

use crate::boundary::BoundaryCondition;
use crate::crank_nicolson::{solve_1d_implicit_diffusion, validate_parabolic_params};
use crate::error::{PdeError, carve_f64};
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::SolverWorkspace;

/// `#![no_std]` zero-allocation 2D Peaceman-Rachford Alternating Direction Implicit (`ADI`) stepper
/// for $u_t = D(u_{xx} + u_{yy})$ over [`SolverWorkspace`].
///
/// Reference: Peaceman & Rachford (1955), *J. Soc. Ind. Appl. Math.* 3(1):28-41,
/// DOI: 10.1137/0103003; [`docs/math_specs/engine_pde.md`](../../../../docs/math_specs/engine_pde.md).
///
/// # Stability
/// Unconditionally A-stable in 2D with $O(\Delta t^2 + \Delta x^2 + \Delta y^2)$ accuracy and
/// $O(N_x N_y)$ direct tridiagonal cost per step.
///
/// # Domain of Validity
/// Requires `width >= 2`, `height >= 2`, `dx > 0`, `dy > 0`, `diffusivity >= 0`, `dt > 0`, and
/// workspace capacity at least [`Self::scratch_len`]`(width, height)`.
///
/// # Example
///
/// ```
/// use engine_pde::{AdiParabolicStepper, BoundaryCondition, ScalarWorkspace};
///
/// let n = 16_usize;
/// let dx = core::f64::consts::TAU / (n as f64);
/// let mut u = [0.0_f64; 256];
/// for y in 0..n {
///     for x in 0..n {
///         u[y * n + x] = ((x as f64) * dx).sin() * ((y as f64) * dx).cos();
///     }
/// }
/// let mut scratch = [0.0_f64; 1024];
/// let mut ws = ScalarWorkspace::new(&mut scratch);
/// AdiParabolicStepper::new()
///     .step_2d(&mut u, n, n, dx, dx, 0.1, 0.05, BoundaryCondition::Periodic, &mut ws)
///     .unwrap();
/// assert!((u[4] - (-0.01_f64).exp()).abs() < 2e-2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdiParabolicStepper;

impl AdiParabolicStepper {
    /// Creates an [`AdiParabolicStepper`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity (`width * height + 7 * max(width, height)`).
    #[inline]
    pub const fn scratch_len(width: usize, height: usize) -> usize {
        let m = if width > height { width } else { height };
        width * height + 7 * m
    }

    /// Advances 2D field `u` (`width x height`) in-place by `dt` via Peaceman-Rachford ADI.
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
    ) -> Result<(), PdeError> {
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
        assert!(width >= 2 && height >= 2 && u.len() >= cells);
        validate_parabolic_params(dx, diffusivity, dt)?;
        if !(dy > 0.0 && dy.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "dy" });
        }

        let ax = 0.5 * diffusivity * dt / (dx * dx);
        let ay = 0.5 * diffusivity * dt / (dy * dy);
        let m = width.max(height);

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let half = carve_f64(&mut cur, cells)?;
        let line_rhs = carve_f64(&mut cur, m)?;
        let line_out = carve_f64(&mut cur, m)?;
        let tri_buf = carve_f64(&mut cur, 5 * m)?;

        // Half-step 1: (I - ax L_x) u^* = (I + ay L_y) u^n
        for y in 0..height {
            for (x, slot) in line_rhs.iter_mut().enumerate().take(width) {
                let (c, _l, _r, up, dn) = bc.sample_2d(u, width, height, x, y);
                *slot = match bc {
                    BoundaryCondition::Dirichlet(val)
                        if x == 0 || x + 1 == width || y == 0 || y + 1 == height =>
                    {
                        val
                    }
                    _ => c + ay * (up - 2.0 * c + dn),
                };
            }
            let mut tri_ws = math_scalars::ScalarWorkspace::new(tri_buf);
            let mut tri_cur = tri_ws.cursor();
            solve_1d_implicit_diffusion(
                &line_rhs[..width],
                &mut line_out[..width],
                ax,
                bc,
                &mut tri_cur,
            )?;
            for (x, &val) in line_out.iter().enumerate().take(width) {
                half[flatten_2d_index(x, y, width)] = val;
            }
        }

        // Half-step 2: (I - ay L_y) u^{n+1} = (I + ax L_x) u^*
        for x in 0..width {
            for (y, slot) in line_rhs.iter_mut().enumerate().take(height) {
                let (c, l, r, _up, _dn) = bc.sample_2d(half, width, height, x, y);
                *slot = match bc {
                    BoundaryCondition::Dirichlet(val)
                        if x == 0 || x + 1 == width || y == 0 || y + 1 == height =>
                    {
                        val
                    }
                    _ => c + ax * (l - 2.0 * c + r),
                };
            }
            let mut tri_ws = math_scalars::ScalarWorkspace::new(tri_buf);
            let mut tri_cur = tri_ws.cursor();
            solve_1d_implicit_diffusion(
                &line_rhs[..height],
                &mut line_out[..height],
                ay,
                bc,
                &mut tri_cur,
            )?;
            for y in 0..height {
                u[flatten_2d_index(x, y, width)] = line_out[y];
            }
        }
        Ok(())
    }
}
