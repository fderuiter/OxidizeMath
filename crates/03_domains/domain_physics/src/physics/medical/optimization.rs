//! Inverse Planning Optimization and Multi-Objective Clinical Pareto Trade-Off Solvers.

use nalgebra::{DMatrix, DVector};
use pure_math::pure_math::analysis::optimization::{
    BoxBounds, LbfgsBConfig, LbfgsBSolver, LbfgsBWorkspace, OptimizationError, ParetoWorkspace,
    extract_pareto_frontier_indices_into,
};

/// Clinical dose-deposition model and target/OAR prescription parameters for IMRT inverse planning.
#[derive(Debug, Clone, Copy)]
pub struct ImrtProblem<'a> {
    /// Non-negative dose-deposition matrix $K \in \mathbb{R}_{\ge 0}^{V \times B}$ (Gy per unit fluence).
    pub influence: &'a DMatrix<f64>,
    /// Voxel indices $\mathcal{T}$ belonging to the planning target volume (`PTV`).
    pub tumor_indices: &'a [usize],
    /// Voxel indices $\mathcal{O}$ belonging to organs at risk (`OAR`).
    pub organ_indices: &'a [usize],
    /// Target tumor prescription dose $D_{\text{Rx}} \ge 0$ (Gy).
    pub prescription: f64,
    /// Maximum tolerated OAR dose threshold $D_{\text{lim}} \ge 0$ (Gy).
    pub limit: f64,
    /// Tumor tracking penalty weight $\alpha > 0$.
    pub alpha: f64,
}

/// Configuration for constrained IMRT fluence optimization (`0 <= w_b <= max_beam_weight`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImrtOptConfig {
    /// Maximum `L-BFGS-B` iterations.
    pub max_iterations: usize,
    /// Projected-gradient convergence tolerance $\tau > 0$.
    pub tolerance: f64,
    /// Upper LINAC fluence weight bound $w_{\max} > 0$.
    pub max_beam_weight: f64,
}

impl Default for ImrtOptConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_iterations: 250,
            tolerance: 1e-6,
            max_beam_weight: 10.0,
        }
    }
}

/// Preallocated workspace for zero-allocation [`solve_imrt_weights_with_workspace`] solves.
#[derive(Debug, Clone)]
pub struct ImrtOptWorkspace {
    dose: DVector<f64>,
    bounds: BoxBounds,
    lbfgs_ws: LbfgsBWorkspace,
}

impl ImrtOptWorkspace {
    /// Allocates reusable dose and `L-BFGS-B` buffers for `num_voxels` and `num_beams`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(num_voxels: usize, num_beams: usize, max_beam_weight: f64) -> Self {
        let b_dim = num_beams.max(1);
        let bounds =
            BoxBounds::uniform(b_dim, 0.0, max_beam_weight.max(1e-6)).unwrap_or_else(|_| {
                BoxBounds {
                    lower: DVector::zeros(b_dim),
                    upper: DVector::from_element(b_dim, 10.0),
                }
            });
        Self {
            dose: DVector::zeros(num_voxels),
            bounds,
            lbfgs_ws: LbfgsBWorkspace::new(b_dim, 8),
        }
    }
}

/// Converged IMRT beamlet weights and clinical DVH summary metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct ImrtOptSolution {
    /// Optimal non-negative beamlet weights $\mathbf{w}^* \in [0, w_{\max}]^B$.
    pub weights: DVector<f64>,
    /// Final weighted quadratic penalty objective $J(\mathbf{w}^*)$.
    pub cost: f64,
    /// Root-mean-square tumor prescription error $\sqrt{\frac{1}{|\mathcal{T}|}\sum_{i \in \mathcal{T}} (D_i - D_{\text{Rx}})^2}$ (Gy).
    pub tumor_rmse_gy: f64,
    /// Maximum dose delivered to any organ-at-risk voxel $\max_{j \in \mathcal{O}} D_j$ (Gy).
    pub oar_max_gy: f64,
    /// Mean squared OAR overdose $\frac{1}{|\mathcal{O}|}\sum_{j \in \mathcal{O}} \max(0, D_j - D_{\text{lim}})^2$ ($\text{Gy}^2$).
    pub oar_overdose_mse: f64,
    /// Number of `L-BFGS-B` iterations executed.
    pub iterations: usize,
    /// Whether the projected-gradient tolerance was reached.
    pub converged: bool,
}

/// Clinical trade-off sample along the non-dominated `(tumor_rmse_gy, oar_max_gy)` Pareto frontier.
#[derive(Debug, Clone, PartialEq)]
pub struct ImrtParetoPoint {
    /// OAR penalty weight $\beta \ge 0$ used to generate this plan.
    pub oar_weight_beta: f64,
    /// Optimal beamlet weights $\mathbf{w}^*(\beta) \in [0, w_{\max}]^B$.
    pub weights: DVector<f64>,
    /// Tumor prescription RMSE (Gy, minimized).
    pub tumor_rmse_gy: f64,
    /// Maximum OAR hotspot dose (Gy, minimized).
    pub oar_max_gy: f64,
}

/// Calculates the quadratic objective function cost.
#[verified_engine::verified]
pub fn calculate_cost(
    current_dose: &DVector<f64>,
    tumor_indices: &[usize],
    organ_indices: &[usize],
    prescription: f64,
    limit: f64,
    alpha: f64,
    beta: f64,
) -> f64 {
    let mut cost = 0.0;
    for &idx in tumor_indices {
        if idx < current_dose.len() {
            let diff = current_dose[idx] - prescription;
            cost += alpha * diff * diff;
        }
    }
    for &idx in organ_indices {
        if idx < current_dose.len() {
            let dose = current_dose[idx];
            if dose > limit {
                let diff = dose - limit;
                cost += beta * diff * diff;
            }
        }
    }
    cost
}

/// Performs a single Gradient Descent step to update beamlet weights, clipped to `w >= 0`.
#[verified_engine::verified]
pub fn update_weights(
    current_weights: &DVector<f64>,
    gradient: &DVector<f64>,
    eta: f64,
) -> DVector<f64> {
    let raw_update = current_weights - (gradient * eta);
    raw_update.map(|w| if w < 0.0 { 0.0 } else { w })
}

#[verified_engine::verified]
fn eval_imrt_cost_and_grad(
    p: &ImrtProblem<'_>,
    beta: f64,
    w: &[f64],
    dose_buf: &mut [f64],
    grad_out: &mut [f64],
) -> f64 {
    dose_buf.fill(0.0);
    for (b, &wb) in w.iter().enumerate() {
        if wb != 0.0 {
            let col = p.influence.column(b);
            for (v, d) in dose_buf.iter_mut().enumerate() {
                *d += col[v] * wb;
            }
        }
    }
    grad_out.fill(0.0);
    let mut cost = 0.0;
    for &idx in p.tumor_indices {
        if idx < dose_buf.len() {
            let diff = dose_buf[idx] - p.prescription;
            cost += p.alpha * diff * diff;
            let scale = 2.0 * p.alpha * diff;
            for (b, g) in grad_out.iter_mut().enumerate() {
                *g += scale * p.influence[(idx, b)];
            }
        }
    }
    for &idx in p.organ_indices {
        if idx < dose_buf.len() {
            let over = dose_buf[idx] - p.limit;
            if over > 0.0 {
                cost += beta * over * over;
                let scale = 2.0 * beta * over;
                for (b, g) in grad_out.iter_mut().enumerate() {
                    *g += scale * p.influence[(idx, b)];
                }
            }
        }
    }
    cost
}

#[verified_engine::verified]
fn summarize_imrt_dose(dose: &[f64], p: &ImrtProblem<'_>) -> (f64, f64, f64) {
    let mut t_sq = 0.0;
    let mut t_cnt = 0usize;
    for &idx in p.tumor_indices {
        if idx < dose.len() {
            let diff = dose[idx] - p.prescription;
            t_sq += diff * diff;
            t_cnt += 1;
        }
    }
    let tumor_rmse = if t_cnt > 0 {
        (t_sq / (t_cnt as f64)).sqrt()
    } else {
        0.0
    };
    let mut oar_max = 0.0_f64;
    let mut o_sq = 0.0;
    let mut o_cnt = 0usize;
    for &idx in p.organ_indices {
        if idx < dose.len() {
            let d = dose[idx];
            oar_max = oar_max.max(d);
            if d > p.limit {
                let over = d - p.limit;
                o_sq += over * over;
            }
            o_cnt += 1;
        }
    }
    let oar_mse = if o_cnt > 0 {
        o_sq / (o_cnt as f64)
    } else {
        0.0
    };
    (tumor_rmse, oar_max, oar_mse)
}

/// Solves box-constrained IMRT inverse planning via [`LbfgsBSolver`] with zero heap allocations
/// inside the optimization loop:
///
/// $$
/// \min_{\mathbf{0} \le \mathbf{w} \le w_{\max}\mathbf{1}} \; \alpha \sum_{i \in \mathcal{T}} \bigl((K\mathbf{w})_i - D_{\text{Rx}}\bigr)^2 + \beta \sum_{j \in \mathcal{O}} \max\!\bigl(0, (K\mathbf{w})_j - D_{\text{lim}}\bigr)^2
/// $$
///
/// Reference: Bortfeld (2006), *IMRT: a review and preview*, DOI: 10.1088/0031-9155/51/13/R21;
/// Byrd et al. (1995), DOI: 10.1137/0916069;
/// [`docs/math_specs/domain_physics.md`](../../../../../../docs/math_specs/domain_physics.md).
///
/// # Stability
/// The one-sided quadratic overdose penalty $\max(0, D_j - D_{\text{lim}})^2$ is convex and $C^1$
/// with Lipschitz gradient, ensuring global convergence to a KKT optimal fluence vector $\mathbf{w}^* \ge \mathbf{0}$.
///
/// # Domain of Validity
/// Requires finite non-negative dose-deposition matrix $K \in \mathbb{R}_{\ge 0}^{V \times B}$ ($B \ge 1$),
/// $D_{\text{Rx}} \ge 0$, $D_{\text{lim}} \ge 0$, $\alpha > 0$, $\beta \ge 0$, and $w_{\max} > 0$.
#[verified_engine::verified]
pub fn solve_imrt_weights_with_workspace(
    problem: &ImrtProblem<'_>,
    beta: f64,
    w0: &DVector<f64>,
    config: &ImrtOptConfig,
    ws: &mut ImrtOptWorkspace,
    w_out: &mut DVector<f64>,
) -> Result<(f64, usize, bool), OptimizationError> {
    let nv = problem.influence.nrows();
    let nb = problem.influence.ncols();
    if nb == 0
        || w0.len() != nb
        || w_out.len() != nb
        || ws.dose.len() != nv
        || ws.bounds.dim() != nb
    {
        return Err(OptimizationError::DimensionMismatch {
            expected: nb,
            actual: w0.len(),
        });
    }
    if !problem.prescription.is_finite()
        || problem.prescription < 0.0
        || !problem.limit.is_finite()
        || problem.limit < 0.0
        || !problem.alpha.is_finite()
        || problem.alpha <= 0.0
        || !beta.is_finite()
        || beta < 0.0
        || !config.max_beam_weight.is_finite()
        || config.max_beam_weight <= 0.0
    {
        return Err(OptimizationError::InvalidInput {
            reason: "IMRT prescription, limit, alpha > 0, beta >= 0, and max_beam_weight > 0 must be finite".to_owned(),
        });
    }
    ws.bounds.lower.fill(0.0);
    ws.bounds.upper.fill(config.max_beam_weight);
    let solver = LbfgsBSolver::new(LbfgsBConfig {
        max_iterations: config.max_iterations,
        tolerance: config.tolerance,
        memory: 8,
        armijo_c1: 1e-4,
        backtrack_beta: 0.5,
    });
    let dose_slice = ws.dose.as_mut_slice();
    let stats = solver.solve_with_workspace(
        |w_in, grad_out| eval_imrt_cost_and_grad(problem, beta, w_in, dose_slice, grad_out),
        w0,
        &ws.bounds,
        &mut ws.lbfgs_ws,
        w_out,
    )?;
    Ok((stats.objective, stats.iterations, stats.converged))
}

/// Solves constrained IMRT beamlet weights $\mathbf{w}^* \in \arg\min_{\mathbf{0} \le \mathbf{w} \le \mathbf{w}_{\max}} \mathcal{J}_\beta(\mathbf{w})$
/// via [`solve_imrt_weights_with_workspace`] and returns [`ImrtOptSolution`].
///
/// Reference: Bortfeld (2006), *Phys. Med. Biol.* 51(13), R363–R379, DOI: 10.1088/0031-9155/51/13/R21;
/// [`docs/math_specs/domain_physics.md`](../../../../../../docs/math_specs/domain_physics.md).
///
/// # Stability
/// Enforces exact box projection $w_j \in [0, w_{\max}]$ at every quasi-Newton step.
///
/// # Domain of Validity
/// Valid for finite non-negative influence matrices $K \in \mathbb{R}_{\ge 0}^{M \times N}$ with $\alpha > 0$, $\beta \ge 0$, and $w_{\max} > 0$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn solve_imrt_weights(
    problem: &ImrtProblem<'_>,
    beta: f64,
    w0: &DVector<f64>,
    config: &ImrtOptConfig,
) -> Result<ImrtOptSolution, OptimizationError> {
    let mut ws = ImrtOptWorkspace::new(
        problem.influence.nrows(),
        problem.influence.ncols(),
        config.max_beam_weight,
    );
    let mut weights = DVector::zeros(problem.influence.ncols());
    let (cost, iterations, converged) =
        solve_imrt_weights_with_workspace(problem, beta, w0, config, &mut ws, &mut weights)?;
    let dose = problem.influence * &weights;
    let (tumor_rmse_gy, oar_max_gy, oar_overdose_mse) =
        summarize_imrt_dose(dose.as_slice(), problem);
    Ok(ImrtOptSolution {
        weights,
        cost,
        tumor_rmse_gy,
        oar_max_gy,
        oar_overdose_mse,
        iterations,
        converged,
    })
}

/// Sweeps organ-at-risk trade-off weights `beta_values` across constrained IMRT plans and extracts
/// the non-dominated clinical `(tumor_rmse_gy, oar_max_gy)` Pareto frontier:
///
/// $$
/// \mathcal{F}_{\text{IMRT}} = \operatorname{ParetoMin}_{\beta \in \mathcal{B}} \Bigl\{\bigl(\operatorname{RMSE}_{\mathcal{T}}(\mathbf{w}^*(\beta)),\; D_{\max,\mathcal{O}}(\mathbf{w}^*(\beta))\bigr)\Bigr\}
/// $$
///
/// Reference: Craft, Halabi, Shih & Bortfeld (2006), *Approximating convex Pareto surfaces in
/// multiobjective radiotherapy planning*, DOI: 10.1118/1.2335486;
/// [`docs/math_specs/domain_physics.md`](../../../../../../docs/math_specs/domain_physics.md).
///
/// # Stability
/// Warm-starts each `L-BFGS-B` solve from the previous trade-off solution and filters numerical
/// duplicates with Pareto dominance tolerance $10^{-5}$.
///
/// # Domain of Validity
/// Requires non-empty `beta_values` with finite $\beta \ge 0$, $\alpha > 0$, and conformable `influence`.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn sweep_imrt_pareto_frontier(
    problem: &ImrtProblem<'_>,
    beta_values: &[f64],
    config: &ImrtOptConfig,
) -> Result<Vec<ImrtParetoPoint>, OptimizationError> {
    if beta_values.is_empty() {
        return Ok(Vec::new());
    }
    let nv = problem.influence.nrows();
    let nb = problem.influence.ncols();
    let mut ws = ImrtOptWorkspace::new(nv, nb, config.max_beam_weight);
    let mut w_warm = DVector::from_element(nb, 1.0_f64.min(config.max_beam_weight));
    let mut w_sol = DVector::zeros(nb);
    let mut candidates = Vec::with_capacity(beta_values.len());
    let mut obj_flat = Vec::with_capacity(beta_values.len() * 2);

    for &beta in beta_values {
        solve_imrt_weights_with_workspace(problem, beta, &w_warm, config, &mut ws, &mut w_sol)?;
        w_warm.copy_from(&w_sol);
        ws.dose.fill(0.0);
        for b in 0..nb {
            let wb = w_sol[b];
            if wb != 0.0 {
                for v in 0..nv {
                    ws.dose[v] += problem.influence[(v, b)] * wb;
                }
            }
        }
        let (tumor_rmse_gy, oar_max_gy, _) = summarize_imrt_dose(ws.dose.as_slice(), problem);
        obj_flat.push(tumor_rmse_gy);
        obj_flat.push(oar_max_gy);
        candidates.push(ImrtParetoPoint {
            oar_weight_beta: beta,
            weights: w_sol.clone(),
            tumor_rmse_gy,
            oar_max_gy,
        });
    }

    let mut p_ws = ParetoWorkspace::new(candidates.len());
    let mut indices = vec![0usize; candidates.len()];
    let count = extract_pareto_frontier_indices_into(
        &obj_flat,
        candidates.len(),
        2,
        1e-5,
        &mut p_ws,
        &mut indices,
    )?;
    Ok(indices[..count]
        .iter()
        .map(|&idx| candidates[idx].clone())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_cost_function_logic() {
        let doses = DVector::from_vec(vec![50.0, 40.0, 10.0, 30.0]);
        let tumor_idx = vec![0, 1];
        let organ_idx = vec![2, 3];
        let cost = calculate_cost(&doses, &tumor_idx, &organ_idx, 50.0, 20.0, 1.0, 1.0);
        assert!((cost - 200.0).abs() < math_commons::registry::TOLERANCE_FAST);

        let doses_safe = DVector::from_vec(vec![50.0, 50.0, 10.0, 15.0]);
        let cost_safe = calculate_cost(&doses_safe, &tumor_idx, &organ_idx, 50.0, 20.0, 1.0, 1.0);
        assert_eq!(cost_safe, 0.0);
    }

    #[test]
    #[verified_engine::verified]
    fn test_gradient_update() {
        let w_old = DVector::from_vec(vec![10.0, 5.0]);
        let grad = DVector::from_vec(vec![2.0, -1.0]);
        let w_new = update_weights(&w_old, &grad, 1.0);
        assert!((w_new[0] - 8.0).abs() < math_commons::registry::TOLERANCE_FAST);
        assert!((w_new[1] - 6.0).abs() < math_commons::registry::TOLERANCE_FAST);

        let w_new_clip = update_weights(
            &DVector::from_vec(vec![1.0]),
            &DVector::from_vec(vec![2.0]),
            1.0,
        );
        assert_eq!(w_new_clip[0], 0.0);
    }

    #[test]
    fn test_constrained_imrt_solver_and_pareto_frontier_tradeoff() {
        let k = DMatrix::from_row_slice(3, 2, &[10.0, 10.0, 9.0, 11.0, 2.0, 9.0]);
        let tumor = [0usize, 1];
        let oar = [2usize];
        let problem = ImrtProblem {
            influence: &k,
            tumor_indices: &tumor,
            organ_indices: &oar,
            prescription: 60.0,
            limit: 15.0,
            alpha: 1.0,
        };
        let w0 = DVector::from_vec(vec![3.0, 3.0]);
        let cfg = ImrtOptConfig::default();

        let sol = solve_imrt_weights(&problem, 4.0, &w0, &cfg).expect("IMRT L-BFGS-B solve");
        assert!(sol.converged);
        assert!(sol.weights[0] > 4.5 && sol.weights[1] < 1.0);
        assert!(sol.weights.iter().all(|&w| w >= 0.0));

        let pareto_prob = ImrtProblem {
            limit: 12.0,
            ..problem
        };
        let frontier = sweep_imrt_pareto_frontier(&pareto_prob, &[0.0, 0.5, 2.0, 10.0, 50.0], &cfg)
            .expect("IMRT Pareto sweep");
        assert!(frontier.len() >= 3);
        for pair in frontier.windows(2) {
            assert!(pair[0].tumor_rmse_gy <= pair[1].tumor_rmse_gy + 1e-5);
            assert!(pair[0].oar_max_gy >= pair[1].oar_max_gy - 1e-5);
        }
    }
}

// [cite:medical]
