//! Powell-Hestenes-Rockafellar (`PHR`) smooth Augmented Lagrangian nonlinear solver
//! with inner box-constrained [`LbfgsBSolver`] subproblems and preallocated workspaces.

use super::{
    BoxBounds, LbfgsBConfig, LbfgsBSolver, LbfgsBWorkspace, OptimizationError, project_box_slice,
    projected_gradient_inf_norm,
};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Configuration for [`AugmentedLagrangianSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugmentedLagrangianConfig {
    /// Maximum outer multiplier/penalty updates.
    pub max_outer_iterations: usize,
    /// Maximum inner `L-BFGS-B` iterations per outer step.
    pub max_inner_iterations: usize,
    /// Primal constraint violation tolerance $\max(g_+, |h|) \le \tau_{\text{feas}}$.
    pub feasibility_tolerance: f64,
    /// Stationarity tolerance $\tau_{\text{opt}}$ on the projected Lagrangian gradient.
    pub optimality_tolerance: f64,
    /// Initial quadratic penalty parameter $\rho_0 > 0$.
    pub initial_penalty: f64,
    /// Multiplicative penalty growth factor $\gamma > 1$.
    pub penalty_growth: f64,
    /// Upper safeguard ceiling on $\rho_k$.
    pub max_penalty: f64,
}

impl Default for AugmentedLagrangianConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_outer_iterations: 40,
            max_inner_iterations: 150,
            feasibility_tolerance: 1e-6,
            optimality_tolerance: 1e-6,
            initial_penalty: 10.0,
            penalty_growth: 5.0,
            max_penalty: 1e8,
        }
    }
}

/// Copy convergence summary returned by [`AugmentedLagrangianSolver::solve_with_workspace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugmentedLagrangianStats {
    /// Final objective value $f(x^*)$.
    pub objective: f64,
    /// Final maximum constraint violation $\max(\max_i \max(0, g_i(x^*)), \max_j |h_j(x^*)|)$.
    pub max_violation: f64,
    /// Outer multiplier updates executed.
    pub outer_iterations: usize,
    /// Cumulative inner `L-BFGS-B` iterations executed.
    pub inner_iterations: usize,
    /// Whether both primal feasibility and stationarity tolerances were met.
    pub converged: bool,
}

/// Owned solution returned by [`AugmentedLagrangianSolver::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct AugmentedLagrangianSolution {
    /// Optimal primal decision vector $x^* \in [l, u]$.
    pub x: DVector<f64>,
    /// Final objective value $f(x^*)$.
    pub objective: f64,
    /// Inequality KKT multipliers $\mu^* \ge 0$.
    pub inequality_multipliers: DVector<f64>,
    /// Equality Lagrange multipliers $\lambda^*$.
    pub equality_multipliers: DVector<f64>,
    /// Final maximum constraint violation.
    pub max_violation: f64,
    /// Outer multiplier iterations executed.
    pub outer_iterations: usize,
    /// Cumulative inner `L-BFGS-B` iterations executed.
    pub inner_iterations: usize,
    /// Whether feasibility and optimality tolerances were met.
    pub converged: bool,
}

/// Reusable preallocated workspace for zero-allocation [`AugmentedLagrangianSolver`] runs.
#[derive(Debug, Clone)]
pub struct AugmentedLagrangianWorkspace {
    grad_f: DVector<f64>,
    g_val: DVector<f64>,
    jac_g: DMatrix<f64>,
    h_val: DVector<f64>,
    jac_h: DMatrix<f64>,
    x_curr: DVector<f64>,
    lbfgs_ws: LbfgsBWorkspace,
    /// Latest outer-loop inequality multipliers $\boldsymbol{\mu} \ge \mathbf{0}$.
    pub inequality_multipliers: DVector<f64>,
    /// Latest outer-loop equality multipliers $\boldsymbol{\lambda}$.
    pub equality_multipliers: DVector<f64>,
}

impl AugmentedLagrangianWorkspace {
    /// Preallocates inner `L-BFGS-B`, multiplier, and Jacobian buffers for `dim` variables,
    /// `num_ineq` inequalities $g(x) \le 0$, and `num_eq` equalities $h(x) = 0$.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(dim: usize, num_ineq: usize, num_eq: usize) -> Self {
        Self {
            grad_f: DVector::zeros(dim),
            g_val: DVector::zeros(num_ineq),
            jac_g: DMatrix::zeros(num_ineq, dim),
            h_val: DVector::zeros(num_eq),
            jac_h: DMatrix::zeros(num_eq, dim),
            x_curr: DVector::zeros(dim),
            lbfgs_ws: LbfgsBWorkspace::new(dim, 8),
            inequality_multipliers: DVector::zeros(num_ineq),
            equality_multipliers: DVector::zeros(num_eq),
        }
    }
}

struct PhrScratch<'a> {
    mu: &'a [f64],
    lambda: &'a [f64],
    grad_f: &'a mut [f64],
    g_val: &'a mut [f64],
    jac_g: &'a mut DMatrix<f64>,
    h_val: &'a mut [f64],
    jac_h: &'a mut DMatrix<f64>,
}

#[verified_engine::verified]
fn eval_phr_lagrangian<E>(
    eval_problem: &mut E,
    x: &[f64],
    grad_out: &mut [f64],
    rho: f64,
    bufs: &mut PhrScratch<'_>,
) -> f64
where
    E: FnMut(
        &[f64],
        &mut [f64],
        &mut [f64],
        &mut DMatrix<f64>,
        &mut [f64],
        &mut DMatrix<f64>,
    ) -> f64,
{
    let fx = eval_problem(
        x,
        bufs.grad_f,
        bufs.g_val,
        bufs.jac_g,
        bufs.h_val,
        bufs.jac_h,
    );
    if !fx.is_finite()
        || !bufs.g_val.iter().all(|v| v.is_finite())
        || !bufs.h_val.iter().all(|v| v.is_finite())
    {
        return f64::NAN;
    }
    grad_out.copy_from_slice(bufs.grad_f);
    let mut aug = fx;
    for (i, (&gi, &mui)) in bufs.g_val.iter().zip(bufs.mu.iter()).enumerate() {
        let shifted = gi + mui / rho;
        if shifted > 0.0 {
            aug += 0.5 * rho * shifted * shifted;
            let mult = rho * shifted;
            for (c, go) in grad_out.iter_mut().enumerate() {
                *go += mult * bufs.jac_g[(i, c)];
            }
        }
    }
    for (j, (&hj, &lj)) in bufs.h_val.iter().zip(bufs.lambda.iter()).enumerate() {
        aug += lj * hj + 0.5 * rho * hj * hj;
        let mult = lj + rho * hj;
        for (c, go) in grad_out.iter_mut().enumerate() {
            *go += mult * bufs.jac_h[(j, c)];
        }
    }
    aug
}

#[verified_engine::verified]
fn max_constraint_violation(g_val: &[f64], h_val: &[f64]) -> f64 {
    let mut viol = 0.0_f64;
    for &g in g_val {
        if g.is_nan() {
            return f64::NAN;
        }
        viol = viol.max(g.max(0.0));
    }
    for &h in h_val {
        if h.is_nan() {
            return f64::NAN;
        }
        viol = viol.max(h.abs());
    }
    viol
}

#[verified_engine::verified]
fn update_dual_multipliers(ws: &mut AugmentedLagrangianWorkspace, rho: f64) {
    for (mu, &g) in ws.inequality_multipliers.iter_mut().zip(ws.g_val.iter()) {
        if g.is_finite() {
            *mu = (*mu + rho * g).clamp(0.0, 1e8);
        }
    }
    for (lam, &h) in ws.equality_multipliers.iter_mut().zip(ws.h_val.iter()) {
        if h.is_finite() {
            *lam = (*lam + rho * h).clamp(-1e8, 1e8);
        }
    }
}

#[verified_engine::verified]
fn is_kkt_converged(
    x: &[f64],
    fx: f64,
    viol: f64,
    bounds: &BoxBounds,
    ws: &mut AugmentedLagrangianWorkspace,
    config: &AugmentedLagrangianConfig,
) -> bool {
    if !fx.is_finite()
        || !viol.is_finite()
        || viol > config.feasibility_tolerance
        || !ws.grad_f.iter().all(|v| v.is_finite())
        || !ws.g_val.iter().all(|v| v.is_finite())
        || !ws.h_val.iter().all(|v| v.is_finite())
    {
        return false;
    }
    for (&mu, &g) in ws.inequality_multipliers.iter().zip(ws.g_val.iter()) {
        let comp_tol = 10.0 * config.feasibility_tolerance * (1.0 + mu.abs());
        if (mu * g).abs() > comp_tol {
            return false;
        }
    }
    let n = x.len();
    for (i, &mu) in ws.inequality_multipliers.iter().enumerate() {
        if mu != 0.0 {
            for c in 0..n {
                ws.grad_f[c] += mu * ws.jac_g[(i, c)];
            }
        }
    }
    for (j, &lam) in ws.equality_multipliers.iter().enumerate() {
        if lam != 0.0 {
            for c in 0..n {
                ws.grad_f[c] += lam * ws.jac_h[(j, c)];
            }
        }
    }
    let proj_grad = projected_gradient_inf_norm(x, ws.grad_f.as_slice(), bounds);
    proj_grad.is_finite() && proj_grad <= 10.0 * config.optimality_tolerance
}

/// Smooth Powell-Hestenes-Rockafellar (`PHR`) Augmented Lagrangian solver for general nonlinear programs:
///
/// $$
/// \mathcal{L}_\rho(\mathbf{x}, \boldsymbol{\mu}, \boldsymbol{\lambda}) = f(\mathbf{x}) + \frac{\rho}{2}\sum_{i=1}^{m_g} \max\!\left(0, g_i(\mathbf{x}) + \frac{\mu_i}{\rho}\right)^2 + \sum_{j=1}^{m_h} \lambda_j h_j(\mathbf{x}) + \frac{\rho}{2}\sum_{j=1}^{m_h} h_j(\mathbf{x})^2
/// $$
///
/// Reference: Conn, Gould & Toint (1991), *A Globally Convergent Augmented Lagrangian Algorithm
/// for Optimization with General Constraints and Simple Bounds*, DOI: 10.1137/0728030;
/// Birgin & Martínez (2014), DOI: 10.1137/1.9781611973365;
/// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Enforces box bounds $\mathbf{l} \le \mathbf{x} \le \mathbf{u}$ exactly inside each inner [`LbfgsBSolver`]
/// subproblem, clamps dual multipliers to $[-10^8, 10^8]$ and penalty $\rho_k \le \rho_{\max}$ against
/// ill-conditioning, and performs zero heap allocations inside [`AugmentedLagrangianSolver::solve_with_workspace`].
///
/// # Domain of Validity
/// Valid for $C^1$ objective $f$, inequality constraints $g(\mathbf{x}) \le \mathbf{0}$, and equality
/// constraints $h(\mathbf{x}) = \mathbf{0}$ satisfying Mangasarian-Fromovitz or LICQ regularity.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AugmentedLagrangianSolver {
    /// Solver hyperparameters.
    pub config: AugmentedLagrangianConfig,
}

impl AugmentedLagrangianSolver {
    /// Constructs a new [`AugmentedLagrangianSolver`].
    #[verified_engine::verified]
    pub const fn new(config: AugmentedLagrangianConfig) -> Self {
        Self { config }
    }

    /// Solves the constrained nonlinear program in-place with zero heap allocations, storing dual
    /// multipliers in `ws.inequality_multipliers` and `ws.equality_multipliers`.
    #[verified_engine::verified]
    pub fn solve_with_workspace<E>(
        &self,
        mut eval_problem: E,
        x0: &DVector<f64>,
        bounds: &BoxBounds,
        ws: &mut AugmentedLagrangianWorkspace,
        x_out: &mut DVector<f64>,
    ) -> Result<AugmentedLagrangianStats, OptimizationError>
    where
        E: FnMut(
            &[f64],
            &mut [f64],
            &mut [f64],
            &mut DMatrix<f64>,
            &mut [f64],
            &mut DMatrix<f64>,
        ) -> f64,
    {
        let n = bounds.dim();
        let mg = ws.g_val.len();
        let mh = ws.h_val.len();
        if x0.len() != n
            || x_out.len() != n
            || ws.grad_f.len() != n
            || ws.inequality_multipliers.len() != mg
            || ws.equality_multipliers.len() != mh
        {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: x0.len(),
            });
        }
        if !self.config.feasibility_tolerance.is_finite()
            || self.config.feasibility_tolerance <= 0.0
            || !self.config.optimality_tolerance.is_finite()
            || self.config.optimality_tolerance <= 0.0
            || !self.config.initial_penalty.is_finite()
            || self.config.initial_penalty <= 0.0
            || !self.config.penalty_growth.is_finite()
            || self.config.penalty_growth <= 1.0
            || !self.config.max_penalty.is_finite()
            || self.config.max_penalty < self.config.initial_penalty
            || !x0.iter().all(|v| v.is_finite())
        {
            return Err(OptimizationError::InvalidInput {
                reason:
                    "AugmentedLagrangian config and x0 must be finite with valid positive bounds"
                        .to_owned(),
            });
        }

        project_box_slice(
            x0.as_slice(),
            bounds.lower.as_slice(),
            bounds.upper.as_slice(),
            ws.x_curr.as_mut_slice(),
        )?;
        x_out.copy_from(&ws.x_curr);
        ws.inequality_multipliers.fill(0.0);
        ws.equality_multipliers.fill(0.0);

        let mut rho = self.config.initial_penalty;
        let mut prev_violation = f64::INFINITY;
        let mut total_inner = 0;

        for outer in 0..self.config.max_outer_iterations {
            let inner_tol =
                (1e-2 / (outer as f64 + 1.0).powi(2)).max(self.config.optimality_tolerance);
            let inner_solver = LbfgsBSolver::new(LbfgsBConfig {
                max_iterations: self.config.max_inner_iterations,
                tolerance: inner_tol,
                memory: 8,
                armijo_c1: 1e-4,
                backtrack_beta: 0.5,
            });
            let mut scratch = PhrScratch {
                mu: ws.inequality_multipliers.as_slice(),
                lambda: ws.equality_multipliers.as_slice(),
                grad_f: ws.grad_f.as_mut_slice(),
                g_val: ws.g_val.as_mut_slice(),
                jac_g: &mut ws.jac_g,
                h_val: ws.h_val.as_mut_slice(),
                jac_h: &mut ws.jac_h,
            };
            let inner_stats = inner_solver.solve_with_workspace(
                |x_in, grad_out| {
                    eval_phr_lagrangian(&mut eval_problem, x_in, grad_out, rho, &mut scratch)
                },
                &ws.x_curr,
                bounds,
                &mut ws.lbfgs_ws,
                x_out,
            )?;
            total_inner += inner_stats.iterations;
            ws.x_curr.copy_from(x_out);

            let fx = eval_problem(
                x_out.as_slice(),
                ws.grad_f.as_mut_slice(),
                ws.g_val.as_mut_slice(),
                &mut ws.jac_g,
                ws.h_val.as_mut_slice(),
                &mut ws.jac_h,
            );
            let viol = max_constraint_violation(ws.g_val.as_slice(), ws.h_val.as_slice());
            update_dual_multipliers(ws, rho);

            if is_kkt_converged(x_out.as_slice(), fx, viol, bounds, ws, &self.config) {
                return Ok(AugmentedLagrangianStats {
                    objective: fx,
                    max_violation: viol,
                    outer_iterations: outer + 1,
                    inner_iterations: total_inner,
                    converged: true,
                });
            }
            if !viol.is_finite()
                || (viol > 0.25 * prev_violation && viol > self.config.feasibility_tolerance)
            {
                rho = (rho * self.config.penalty_growth).min(self.config.max_penalty);
            }
            if viol.is_finite() {
                prev_violation = viol;
            }
        }

        let fx = eval_problem(
            x_out.as_slice(),
            ws.grad_f.as_mut_slice(),
            ws.g_val.as_mut_slice(),
            &mut ws.jac_g,
            ws.h_val.as_mut_slice(),
            &mut ws.jac_h,
        );
        let viol = max_constraint_violation(ws.g_val.as_slice(), ws.h_val.as_slice());
        let converged = is_kkt_converged(x_out.as_slice(), fx, viol, bounds, ws, &self.config);
        Ok(AugmentedLagrangianStats {
            objective: fx,
            max_violation: viol,
            outer_iterations: self.config.max_outer_iterations,
            inner_iterations: total_inner,
            converged,
        })
    }

    /// Convenience wrapper allocating [`AugmentedLagrangianWorkspace`] and returning [`AugmentedLagrangianSolution`].
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve<E>(
        &self,
        eval_problem: E,
        x0: &DVector<f64>,
        bounds: &BoxBounds,
        num_ineq: usize,
        num_eq: usize,
    ) -> Result<AugmentedLagrangianSolution, OptimizationError>
    where
        E: FnMut(
            &[f64],
            &mut [f64],
            &mut [f64],
            &mut DMatrix<f64>,
            &mut [f64],
            &mut DMatrix<f64>,
        ) -> f64,
    {
        let mut ws = AugmentedLagrangianWorkspace::new(bounds.dim(), num_ineq, num_eq);
        let mut x = DVector::zeros(bounds.dim());
        let stats = self.solve_with_workspace(eval_problem, x0, bounds, &mut ws, &mut x)?;
        Ok(AugmentedLagrangianSolution {
            x,
            objective: stats.objective,
            inequality_multipliers: ws.inequality_multipliers,
            equality_multipliers: ws.equality_multipliers,
            max_violation: stats.max_violation,
            outer_iterations: stats.outer_iterations,
            inner_iterations: stats.inner_iterations,
            converged: stats.converged,
        })
    }
}

// [cite:pure_math]
