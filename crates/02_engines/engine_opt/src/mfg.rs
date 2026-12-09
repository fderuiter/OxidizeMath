// [cite:engine_opt]
//! Monotone 1D Mean-Field Game (HJB / Fokker-Planck) Mann fixed-point solver over `SolverWorkspace`.

mod fp;
mod hjb;

use crate::error::OptError;
use engine_pde::StencilOperators;
use fp::forward_fp_sweep;
use hjb::backward_hjb_sweep;
use math_scalars::workspace::ScalarWorkspace;

const CFL_SAFETY: f64 = 0.45;
const MAX_SUBSTEPS: usize = 65_536;
const MIN_MASS_SUM: f64 = 1.0e-15;
const F64_EXP_MASK: u64 = 0x7ff0_0000_0000_0000;

#[inline(always)]
#[verified_engine::verified]
pub(super) fn non_finite_flag(x: f64) -> u64 {
    u64::from((x.to_bits() & F64_EXP_MASK) == F64_EXP_MASK)
}

/// Convex differentiable Hamiltonian $H(p)$ governing optimal agent drift $v = -H'(p)$.
///
/// $$
/// H(p) = \sup_{\alpha \in \mathbb{R}} \bigl(-\alpha p - L(\alpha)\bigr)
/// $$
///
/// Reference: Achdou & Capuzzo-Dolcetta (2010), DOI: 10.1137/090758477.
///
/// # Stability
/// Convexity $H''(p) \ge 0$ guarantees monotonicity of the Godunov numerical Hamiltonian across arbitrary drift minima.
///
/// # Domain of Validity
/// Defined for all finite momentum gradients $p \in \mathbb{R}$.
pub trait MfgHamiltonian {
    /// Evaluates $H(p)$.
    fn eval(&self, p: f64) -> f64;
    /// Evaluates the derivative $H'(p)$.
    fn deriv(&self, p: f64) -> f64;

    /// Returns the mobility coefficient $c \ge 0$ when this Hamiltonian has exact quadratic form
    /// $H(p) = \frac{1}{2} c p^2$, enabling the branchless closed-form Godunov fast path.
    ///
    /// $$
    /// H_G(D^- u, D^+ u) = \frac{c}{2} \max\!\bigl(\max(D^- u, 0)^2,\, \min(D^+ u, 0)^2\bigr)
    /// $$
    ///
    /// Reference: Achdou & Capuzzo-Dolcetta (2010), DOI: 10.1137/090758477.
    ///
    /// # Stability
    /// For $c \ge 0$, the closed-form expression matches the monotone Godunov numerical Hamiltonian
    /// exactly across all gradient sign combinations without per-cell branching.
    ///
    /// # Domain of Validity
    /// Returns `Some(c)` only when $H(p) = \frac{1}{2} c p^2$ with finite $c \ge 0$; returns
    /// `None` for general convex Hamiltonians.
    #[inline]
    fn quadratic_coeff(&self) -> Option<f64> {
        None
    }
}

/// Standard quadratic Hamiltonian $H(p) = \frac{1}{2} c p^2$ with $H'(p) = c p$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuadraticMfgHamiltonian {
    /// Positive mobility coefficient $c > 0$ (defaults to `1.0`).
    pub coeff: f64,
}

impl Default for QuadraticMfgHamiltonian {
    fn default() -> Self {
        Self { coeff: 1.0 }
    }
}

impl MfgHamiltonian for QuadraticMfgHamiltonian {
    #[inline]
    fn eval(&self, p: f64) -> f64 {
        0.5 * self.coeff * p * p
    }

    #[inline]
    fn deriv(&self, p: f64) -> f64 {
        self.coeff * p
    }

    #[inline]
    fn quadratic_coeff(&self) -> Option<f64> {
        if self.coeff.is_finite() && self.coeff >= 0.0 {
            Some(self.coeff)
        } else {
            None
        }
    }
}

/// Numerical and physical configuration for 1D Mann-damped Mean-Field Games.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfgConfig1D {
    /// Left spatial boundary $x_{\min}$.
    pub space_min: f64,
    /// Uniform spatial grid spacing $\Delta x > 0$.
    pub dx: f64,
    /// Macro time step $\Delta t > 0$.
    pub dt: f64,
    /// Diffusion viscosity $\nu \ge 0$ (`0.0` selects the deterministic inviscid limit).
    pub viscosity: f64,
    /// Number of spatial grid nodes $N_x \ge 2$.
    pub nx: usize,
    /// Number of macro time intervals $N_t \ge 1$ (`nt + 1` time slices).
    pub nt: usize,
    /// Maximum Mann fixed-point sweeps.
    pub max_iterations: usize,
    /// Mann damping weight $\alpha \in (0, 1]$ (`1.0` is undamped Picard).
    pub mann_alpha: f64,
    /// Stopping threshold on the $L^\infty_t L^1_x$ density residual.
    pub l1_tolerance: f64,
}

/// Convergence telemetry returned by [`solve_mfg_1d`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MfgStats {
    /// Number of Mann sweeps executed.
    pub iterations: usize,
    /// Final $\max_n \sum_i |\tilde{m}_i^n - m_i^n| \Delta x$ residual.
    pub l1_residual: f64,
    /// Largest adaptive CFL substep count used in backward HJB sweeps.
    pub max_hjb_substeps: usize,
    /// Largest adaptive CFL substep count used in forward Fokker-Planck sweeps.
    pub max_fp_substeps: usize,
    /// Whether `l1_residual <= l1_tolerance` was reached.
    pub converged: bool,
}

/// Returns the exact `SolverWorkspace<f64>` length required by [`solve_mfg_1d`].
#[inline]
#[must_use]
pub const fn mfg_1d_workspace_len(nx: usize, nt: usize) -> usize {
    nx.saturating_mul(nt.saturating_add(1))
        .saturating_add(nx.saturating_mul(4))
        .saturating_add(1)
}

/// Solves a coupled 1D HJB / Fokker-Planck Mean-Field Game into column-major `(u_grid, m_grid)` slices.
///
/// $$
/// -\partial_t u - \nu \partial_{xx} u + H_{\text{EO}}(D^+ u_i, D^- u_i) = F(x_i, m_i), \qquad
/// \partial_t m - \nu \partial_{xx} m + \frac{F_{i+1/2} - F_{i-1/2}}{\Delta x} = 0
/// $$
///
/// Reference: Achdou & Capuzzo-Dolcetta (2010), DOI: 10.1137/090758477.
///
/// # Stability
/// Pairs the monotone Engquist-Osher Hamiltonian with its adjoint donor-cell Fokker-Planck flux,
/// adaptive CFL substepping down to $\nu = 0$, unit integral normalization $\sum_i m_i \Delta x = 1$,
/// and Mann fixed-point damping $m^{(k+1)} = (1 - \alpha) m^{(k)} + \alpha \tilde{m}$.
///
/// # Domain of Validity
/// Requires `nx >= 2`, `nt >= 1`, `dx > 0`, `dt > 0`, `viscosity >= 0`, `mann_alpha` in `(0, 1]`,
/// `u_grid.len() == m_grid.len() == nx * (nt + 1)`, and `ws` length at least [`mfg_1d_workspace_len`].
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn solve_mfg_1d<H, C, G, M0>(
    cfg: &MfgConfig1D,
    hamiltonian: &H,
    running_cost: &C,
    terminal_cost: &G,
    initial_density: &M0,
    u_grid: &mut [f64],
    m_grid: &mut [f64],
    ws: &mut ScalarWorkspace<'_, f64>,
) -> Result<MfgStats, OptError>
where
    H: MfgHamiltonian,
    C: Fn(f64, f64) -> f64,
    G: Fn(f64, f64) -> f64,
    M0: Fn(f64) -> f64,
{
    validate_mfg_inputs(cfg, u_grid.len(), m_grid.len())?;
    let req = mfg_1d_workspace_len(cfg.nx, cfg.nt);
    if ws.len() < req {
        return Err(OptError::WorkspaceTooSmall {
            required: req,
            available: ws.len(),
        });
    }
    let (xs, mut r1) = ws.try_split(cfg.nx)?;
    let (work_a, mut r2) = r1.try_split(cfg.nx)?;
    let (work_b, mut r3) = r2.try_split(cfg.nx)?;
    let (v_faces, _) = r3.try_split(cfg.nx + 1)?;
    debug_assert_eq!(xs.len(), cfg.nx);
    debug_assert_eq!(v_faces.len(), cfg.nx + 1);

    init_grid_and_m0(cfg, initial_density, xs, m_grid)?;
    let stencil = StencilOperators::try_new_1d_f64(cfg.dx).ok_or(OptError::InvalidParameter)?;
    let mut stats = MfgStats {
        iterations: 0,
        l1_residual: 0.0,
        max_hjb_substeps: 1,
        max_fp_substeps: 1,
        converged: cfg.max_iterations == 0,
    };
    if cfg.max_iterations == 0 {
        fill_terminal_u(cfg, terminal_cost, xs, m_grid, u_grid)?;
        return Ok(stats);
    }

    for iter in 0..cfg.max_iterations {
        let hjb_sub = backward_hjb_sweep(
            cfg,
            &stencil,
            hamiltonian,
            running_cost,
            terminal_cost,
            xs,
            m_grid,
            u_grid,
            work_a,
            work_b,
        )?;
        let (fp_sub, l1_residual) = forward_fp_sweep(
            cfg,
            &stencil,
            hamiltonian,
            u_grid,
            m_grid,
            work_a,
            work_b,
            v_faces,
        )?;
        stats.max_hjb_substeps = stats.max_hjb_substeps.max(hjb_sub);
        stats.max_fp_substeps = stats.max_fp_substeps.max(fp_sub);
        stats.l1_residual = l1_residual;
        debug_assert!(stats.l1_residual.is_finite() && stats.l1_residual >= 0.0);
        debug_assert!(stats.max_hjb_substeps >= 1 && stats.max_fp_substeps >= 1);
        stats.iterations = iter + 1;
        if stats.l1_residual <= cfg.l1_tolerance {
            let _ = backward_hjb_sweep(
                cfg,
                &stencil,
                hamiltonian,
                running_cost,
                terminal_cost,
                xs,
                m_grid,
                u_grid,
                work_a,
                work_b,
            )?;
            stats.converged = true;
            break;
        }
    }
    debug_assert!(stats.iterations <= cfg.max_iterations);
    Ok(stats)
}

#[verified_engine::verified]
fn validate_mfg_inputs(cfg: &MfgConfig1D, u_len: usize, m_len: usize) -> Result<(), OptError> {
    if cfg.nx < 2 || cfg.nt < 1 {
        return Err(OptError::InvalidDimension);
    }
    let expected = cfg
        .nx
        .checked_mul(cfg.nt.saturating_add(1))
        .ok_or(OptError::InvalidDimension)?;
    if u_len != expected || m_len != expected {
        return Err(OptError::InvalidDimension);
    }
    if !cfg.space_min.is_finite()
        || !cfg.dx.is_finite()
        || !cfg.dt.is_finite()
        || !cfg.viscosity.is_finite()
        || !cfg.mann_alpha.is_finite()
        || !cfg.l1_tolerance.is_finite()
    {
        return Err(OptError::NonFiniteInput);
    }
    if cfg.dx <= 0.0
        || cfg.dt <= 0.0
        || cfg.viscosity < 0.0
        || cfg.mann_alpha <= 0.0
        || cfg.mann_alpha > 1.0
        || cfg.l1_tolerance < 0.0
    {
        return Err(OptError::InvalidParameter);
    }
    Ok(())
}

#[verified_engine::verified]
fn normalize_density_slice(col: &mut [f64], dx: f64) -> Result<(), OptError> {
    let mut sum = 0.0;
    for slot in col.iter_mut() {
        if !slot.is_finite() {
            return Err(OptError::NumericalInstability);
        }
        *slot = (*slot).max(0.0);
        sum += *slot;
    }
    let integral = sum * dx;
    if !integral.is_finite() || integral <= MIN_MASS_SUM {
        return Err(OptError::InvalidParameter);
    }
    let scale = 1.0 / integral;
    for slot in col.iter_mut() {
        *slot *= scale;
    }
    Ok(())
}

#[verified_engine::verified]
fn init_grid_and_m0<M0: Fn(f64) -> f64>(
    cfg: &MfgConfig1D,
    initial_density: &M0,
    xs: &mut [f64],
    m_grid: &mut [f64],
) -> Result<(), OptError> {
    for (i, x_slot) in xs.iter_mut().enumerate() {
        let x = cfg.space_min + (i as f64) * cfg.dx;
        *x_slot = x;
        let m0 = initial_density(x);
        if !m0.is_finite() || m0 < 0.0 {
            return Err(OptError::InvalidParameter);
        }
        m_grid[i] = m0;
    }
    normalize_density_slice(&mut m_grid[..cfg.nx], cfg.dx)?;
    for n in 1..=cfg.nt {
        let (first, rest) = m_grid.split_at_mut(n * cfg.nx);
        rest[..cfg.nx].copy_from_slice(&first[..cfg.nx]);
    }
    Ok(())
}

#[verified_engine::verified]
pub(super) fn fill_terminal_u<G: Fn(f64, f64) -> f64>(
    cfg: &MfgConfig1D,
    terminal_cost: &G,
    xs: &[f64],
    m_grid: &[f64],
    u_grid: &mut [f64],
) -> Result<(), OptError> {
    let base = cfg.nt * cfg.nx;
    for i in 0..cfg.nx {
        let val = terminal_cost(xs[i], m_grid[base + i]);
        if !val.is_finite() {
            return Err(OptError::NumericalInstability);
        }
        u_grid[base + i] = val;
    }
    Ok(())
}
