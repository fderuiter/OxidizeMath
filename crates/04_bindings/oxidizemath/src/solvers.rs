//! Fallible slice-based boundary helpers wrapping OxidizeMath's Tier 2 numerical engines
//! (`engine_linalg`, `engine_opt`, `engine_diffeq`, and `engine_pde`) with unified
//! [`crate::error::Result`] diagnostics.
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_pde]

#[cfg(feature = "alloc")]
use crate::error::{DiffeqError, LinalgError};
use crate::error::{FitError, PdeError, Result};
#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use engine_diffeq::{OdeSystem, Rk4Stepper};
#[cfg(feature = "alloc")]
use engine_linalg::{
    cholesky_solve, cholesky_workspace_len, lu_solve, lu_workspace_len,
    qr_least_squares_workspace_len, qr_solve_least_squares,
};
use engine_opt::fit::{CurveFit, FitModel, fit_model};
use engine_pde::try_fft_1d_inplace;
#[cfg(feature = "alloc")]
use engine_pde::{BoundaryCondition, CrankNicolsonStepper};
#[cfg(feature = "alloc")]
use math_scalars::ScalarWorkspace;

#[cfg(feature = "alloc")]
fn ensure_all_finite_f64(values: &[f64]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(LinalgError::InvalidInput.into())
    }
}

#[cfg(feature = "alloc")]
fn ensure_all_finite_f32(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(LinalgError::InvalidInput.into())
    }
}

/// Solves a dense square linear system $A x = b$ (`f64`) via partial-pivoting LU decomposition.
///
/// Validates dimensions (`n > 0`, `a.len() == n * n`, `b.len() == n`, `x.len() == n`) and
/// finiteness of all inputs before invoking [`engine_linalg::lu_solve`].
///
/// # Example
///
/// ```rust
/// use oxidizemath::solvers::solve_lu_f64;
///
/// let a = [2.0_f64, 1.0, 5.0, 3.0];
/// let b = [3.0_f64, 8.0];
/// let mut x = [0.0_f64; 2];
/// solve_lu_f64(&a, &b, &mut x, 2).expect("nonsingular system");
/// assert!((x[0] - 1.0).abs() < 1e-12);
/// assert!((x[1] - 1.0).abs() < 1e-12);
/// ```
#[cfg(feature = "alloc")]
pub fn solve_lu_f64(a: &[f64], b: &[f64], x: &mut [f64], n: usize) -> Result<()> {
    if n == 0 || n.checked_mul(n) != Some(a.len()) || b.len() != n || x.len() != n {
        return Err(LinalgError::DimensionMismatch.into());
    }
    ensure_all_finite_f64(a)?;
    ensure_all_finite_f64(b)?;
    let mut pivots = vec![0_usize; n];
    let mut scratch = vec![0.0_f64; lu_workspace_len(n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    lu_solve(a, b, x, n, &mut pivots, &mut ws)?;
    Ok(())
}

/// Solves a dense square linear system $A x = b$ (`f32`) via partial-pivoting LU decomposition.
///
/// Validates dimensions (`n > 0`, `a.len() == n * n`, `b.len() == n`, `x.len() == n`) and
/// finiteness of all inputs before invoking [`engine_linalg::lu_solve`].
///
/// # Example
///
/// ```rust
/// use oxidizemath::solvers::solve_lu_f32;
///
/// let a = [2.0_f32, 1.0, 5.0, 3.0];
/// let b = [3.0_f32, 8.0];
/// let mut x = [0.0_f32; 2];
/// solve_lu_f32(&a, &b, &mut x, 2).expect("nonsingular f32 system");
/// assert!((x[0] - 1.0).abs() < 1e-5);
/// assert!((x[1] - 1.0).abs() < 1e-5);
/// ```
#[cfg(feature = "alloc")]
pub fn solve_lu_f32(a: &[f32], b: &[f32], x: &mut [f32], n: usize) -> Result<()> {
    if n == 0 || n.checked_mul(n) != Some(a.len()) || b.len() != n || x.len() != n {
        return Err(LinalgError::DimensionMismatch.into());
    }
    ensure_all_finite_f32(a)?;
    ensure_all_finite_f32(b)?;
    let mut pivots = vec![0_usize; n];
    let mut scratch = vec![0.0_f32; lu_workspace_len(n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    lu_solve(a, b, x, n, &mut pivots, &mut ws)?;
    Ok(())
}

/// Solves a symmetric positive-definite linear system $A x = b$ (`f64`) via Cholesky ($L L^T$).
///
/// # Example
///
/// ```rust
/// use oxidizemath::solvers::solve_cholesky_f64;
///
/// let a = [4.0_f64, 1.0, 1.0, 3.0];
/// let b = [1.0_f64, 2.0];
/// let mut x = [0.0_f64; 2];
/// solve_cholesky_f64(&a, &b, &mut x, 2).expect("SPD solve");
/// assert!((4.0 * x[0] + x[1] - 1.0).abs() < 1e-12);
/// assert!((x[0] + 3.0 * x[1] - 2.0).abs() < 1e-12);
/// ```
#[cfg(feature = "alloc")]
pub fn solve_cholesky_f64(a: &[f64], b: &[f64], x: &mut [f64], n: usize) -> Result<()> {
    if n == 0 || n.checked_mul(n) != Some(a.len()) || b.len() != n || x.len() != n {
        return Err(LinalgError::DimensionMismatch.into());
    }
    ensure_all_finite_f64(a)?;
    ensure_all_finite_f64(b)?;
    let mut scratch = vec![0.0_f64; cholesky_workspace_len(n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    cholesky_solve(a, b, x, n, &mut ws)?;
    Ok(())
}

/// Solves the linear least-squares problem $\min_x \|A x - b\|_2$ via Householder QR with
/// column pivoting, returning the numerical rank of $A$.
///
/// # Example
///
/// ```rust
/// use oxidizemath::solvers::solve_qr_least_squares_f64;
///
/// let a = [1.0_f64, 0.0, 1.0, 1.0, 1.0, 2.0];
/// let b = [1.0_f64, 3.0, 5.0];
/// let mut x = [0.0_f64; 2];
/// let rank = solve_qr_least_squares_f64(&a, 3, 2, &b, &mut x).expect("QR least squares");
/// assert_eq!(rank, 2);
/// assert!((x[0] - 1.0).abs() < 1e-12);
/// assert!((x[1] - 2.0).abs() < 1e-12);
/// ```
#[cfg(feature = "alloc")]
pub fn solve_qr_least_squares_f64(
    a: &[f64],
    m: usize,
    n: usize,
    b: &[f64],
    x: &mut [f64],
) -> Result<usize> {
    if m == 0 || n == 0 || m.checked_mul(n) != Some(a.len()) || b.len() != m || x.len() != n {
        return Err(LinalgError::DimensionMismatch.into());
    }
    ensure_all_finite_f64(a)?;
    ensure_all_finite_f64(b)?;
    let mut col_perm = vec![0_usize; n];
    let mut scratch = vec![0.0_f64; qr_least_squares_workspace_len(m, n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let rank = qr_solve_least_squares(a, m, n, b, x, &mut col_perm, &mut ws)?;
    Ok(rank)
}

/// Fits a canonical parametric [`FitModel`] to paired `(xs, ys)` samples via `engine_opt`.
///
/// # Example
///
/// ```rust
/// use oxidizemath::engine_opt::fit::FitModel;
/// use oxidizemath::solvers::fit_curve_f64;
///
/// let xs = [0.0_f64, 1.0, 2.0, 3.0];
/// let ys = [1.0_f64, 3.0, 5.0, 7.0];
/// let fit = fit_curve_f64(&xs, &ys, FitModel::Linear, false).expect("linear fit");
/// assert!((fit.eval(2.5) - 6.0).abs() < 1e-12);
/// assert!(fit.r_squared > 0.999_999);
/// ```
pub fn fit_curve_f64(xs: &[f64], ys: &[f64], model: FitModel, log_mode: bool) -> Result<CurveFit> {
    if xs.len() != ys.len() {
        return Err(FitError::InvalidDomain {
            reason: "xs and ys slices must have equal length",
        }
        .into());
    }
    if xs.len() < 2 {
        return Err(FitError::InsufficientPoints {
            required: 2,
            actual: xs.len(),
        }
        .into());
    }
    if !xs.iter().all(|v| v.is_finite()) || !ys.iter().all(|v| v.is_finite()) {
        return Err(FitError::InvalidDomain {
            reason: "curve fitting inputs must be finite",
        }
        .into());
    }
    let result = fit_model(&(xs, ys), model, log_mode)?;
    Ok(result)
}

#[cfg(feature = "alloc")]
struct AffineOdeSystem<'a> {
    dim: usize,
    a: &'a [f64],
    b: &'a [f64],
}

#[cfg(feature = "alloc")]
impl OdeSystem<f64> for AffineOdeSystem<'_> {
    fn state_dim(&self) -> usize {
        self.dim
    }

    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        for (i, slot) in out.iter_mut().enumerate().take(self.dim) {
            let row = &self.a[i * self.dim..(i + 1) * self.dim];
            let mut acc = self.b[i];
            for (aij, &yj) in row.iter().zip(y.iter()) {
                acc += aij * yj;
            }
            *slot = acc;
        }
    }
}

/// Integrates a linear/affine ODE system $y' = A y + b$ in-place for `steps` steps of size `dt`
/// using the classical 4th-order Runge-Kutta ([`Rk4Stepper`]) integrator.
///
/// # Example
///
/// ```rust
/// use oxidizemath::solvers::integrate_linear_ode_rk4_f64;
///
/// let a = [-1.0_f64];
/// let b = [0.0_f64];
/// let mut y = [1.0_f64];
/// integrate_linear_ode_rk4_f64(&a, &b, &mut y, 1, 0.0, 0.01, 100).expect("RK4 decay");
/// assert!((y[0] - (-1.0_f64).exp()).abs() < 1e-8);
/// ```
#[cfg(feature = "alloc")]
pub fn integrate_linear_ode_rk4_f64(
    a: &[f64],
    b: &[f64],
    y: &mut [f64],
    dim: usize,
    t0: f64,
    dt: f64,
    steps: usize,
) -> Result<f64> {
    if dim == 0 || dim.checked_mul(dim) != Some(a.len()) || b.len() != dim || y.len() != dim {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "state",
            required: dim,
            actual: y.len(),
        }
        .into());
    }
    if !(t0.is_finite() && dt > 0.0 && dt.is_finite()) || steps == 0 {
        return Err(DiffeqError::InvalidStepSize.into());
    }
    if !a.iter().all(|v| v.is_finite())
        || !b.iter().all(|v| v.is_finite())
        || !y.iter().all(|v| v.is_finite())
    {
        return Err(DiffeqError::InvalidParameter { parameter: "state" }.into());
    }
    let system = AffineOdeSystem { dim, a, b };
    let stepper = Rk4Stepper::new();
    let mut scratch = vec![0.0_f64; Rk4Stepper::scratch_len(dim)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut t = t0;
    for _ in 0..steps {
        let outcome = stepper.try_step(&system, t, dt, y, &mut ws)?;
        t += outcome.dt_used;
        if !y.iter().all(|v| v.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "state" }.into());
        }
    }
    Ok(t)
}

/// Advances a 1D parabolic diffusion field $u_t = D u_{xx}$ in-place by `steps` Crank-Nicolson
/// steps of size `dt` with grid spacing `dx` and boundary condition `bc`.
///
/// # Example
///
/// ```rust
/// use oxidizemath::engine_pde::BoundaryCondition;
/// use oxidizemath::solvers::step_crank_nicolson_1d_f64;
///
/// let n = 32_usize;
/// let dx = std::f64::consts::TAU / (n as f64);
/// let mut u: Vec<f64> = (0..n).map(|i| ((i as f64) * dx).sin()).collect();
/// step_crank_nicolson_1d_f64(&mut u, dx, 0.1, 0.05, 1, BoundaryCondition::Periodic)
///     .expect("Crank-Nicolson 1D step");
/// assert!((u[8] - (-0.005_f64).exp()).abs() < 1e-3);
/// ```
#[cfg(feature = "alloc")]
pub fn step_crank_nicolson_1d_f64(
    u: &mut [f64],
    dx: f64,
    diffusivity: f64,
    dt: f64,
    steps: usize,
    bc: BoundaryCondition,
) -> Result<()> {
    let n = u.len();
    if n < 2 {
        return Err(PdeError::InvalidGridDimension { axis: "n", size: n }.into());
    }
    if steps == 0 {
        return Err(PdeError::InvalidParameter { parameter: "steps" }.into());
    }
    if !u.iter().all(|v| v.is_finite()) {
        return Err(PdeError::InvalidParameter { parameter: "u" }.into());
    }
    let stepper = CrankNicolsonStepper::try_new(1e-12, 200)?;
    let mut scratch = vec![0.0_f64; CrankNicolsonStepper::scratch_len_1d(n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    for _ in 0..steps {
        stepper.step_1d(u, dx, diffusivity, dt, bc, &mut ws)?;
    }
    Ok(())
}

/// Computes an in-place radix-2 1D Fast Fourier Transform on an interleaved `[re, im, ...]` slice
/// of length `2 * n` where `n` is a power of two (`n >= 2`).
///
/// # Example
///
/// ```rust
/// use oxidizemath::solvers::fft_1d_inplace_f64;
///
/// let mut buf = [1.0_f64, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0];
/// fft_1d_inplace_f64(&mut buf, false).expect("forward FFT");
/// fft_1d_inplace_f64(&mut buf, true).expect("inverse FFT");
/// assert!((buf[0] - 1.0).abs() < 1e-12);
/// assert!((buf[6] - 4.0).abs() < 1e-12);
/// ```
pub fn fft_1d_inplace_f64(interleaved: &mut [f64], inverse: bool) -> Result<()> {
    if interleaved.len() < 4 || !interleaved.len().is_multiple_of(2) {
        return Err(PdeError::InvalidGridDimension {
            axis: "interleaved",
            size: interleaved.len(),
        }
        .into());
    }
    if !interleaved.iter().all(|v| v.is_finite()) {
        return Err(PdeError::InvalidParameter {
            parameter: "interleaved",
        }
        .into());
    }
    let n = interleaved.len() / 2;
    try_fft_1d_inplace(interleaved, n, inverse)?;
    Ok(())
}

#[cfg(test)]
#[path = "solvers/tests.rs"]
mod tests;
