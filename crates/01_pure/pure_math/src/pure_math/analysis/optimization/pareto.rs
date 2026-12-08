//! Multi-objective Pareto optimality utilities: dominance relation, zero-allocation non-dominated
//! frontier filtering, convex weighted-sum scalarization sweeps, and $\varepsilon$-constraint sweeps.

use super::OptimizationError;
use super::constrained::{
    AugmentedLagrangianConfig, AugmentedLagrangianSolver, AugmentedLagrangianWorkspace, BoxBounds,
    LbfgsBConfig, LbfgsBSolver, LbfgsBWorkspace,
};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Candidate decision vector paired with its multi-objective cost vector $\mathbf{f}(\mathbf{x}) \in \mathbb{R}^M$.
#[derive(Debug, Clone, PartialEq)]
pub struct ParetoPoint {
    /// Decision variables $\mathbf{x} \in \mathbb{R}^n$.
    pub x: DVector<f64>,
    /// Objective values $\mathbf{f}(\mathbf{x}) \in \mathbb{R}^M$ (minimized component-wise).
    pub objectives: Vec<f64>,
}

/// Reusable workspace for zero-allocation non-dominated Pareto index extraction.
#[derive(Debug, Clone)]
pub struct ParetoWorkspace {
    dominated: Vec<bool>,
}

impl ParetoWorkspace {
    /// Preallocates dominance flags for up to `max_candidates` objective vectors.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(max_candidates: usize) -> Self {
        Self {
            dominated: vec![false; max_candidates],
        }
    }
}

/// Returns `true` if objective vector `a` Pareto-dominates `b` under component-wise minimization:
///
/// $$
/// \mathbf{a} \prec \mathbf{b} \iff \bigl(\forall m,\; a_m \le b_m\bigr) \;\wedge\; \bigl(\exists m,\; a_m < b_m - \tau\bigr)
/// $$
///
/// Reference: Ehrgott (2005), *Multicriteria Optimization* (2nd ed.), Definition 2.1,
/// DOI: 10.1007/3-540-27659-9; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Forbids component-wise regressions ($a_m > b_m$) while requiring a strict improvement margin
/// $\tau \ge 0$ on at least one objective, guaranteeing an irreflexive, asymmetric, transitive
/// strict partial order.
///
/// # Domain of Validity
/// Requires non-empty slices `a` and `b` of equal length with finite entries.
#[verified_engine::verified]
pub fn dominates(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    if a.is_empty() || a.len() != b.len() {
        return false;
    }
    let tol = tolerance.max(0.0);
    let mut strictly_better = false;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        if !ai.is_finite() || !bi.is_finite() || ai > bi {
            return false;
        }
        if ai < bi - tol {
            strictly_better = true;
        }
    }
    strictly_better
}

#[verified_engine::verified]
fn row_lex_less(objectives_flat: &[f64], num_objectives: usize, lhs: usize, rhs: usize) -> bool {
    let a = &objectives_flat[lhs * num_objectives..(lhs + 1) * num_objectives];
    let b = &objectives_flat[rhs * num_objectives..(rhs + 1) * num_objectives];
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        if ai < bi {
            return true;
        }
        if ai > bi {
            return false;
        }
    }
    lhs < rhs
}

#[verified_engine::verified]
fn within_chebyshev_tol(
    objectives_flat: &[f64],
    num_objectives: usize,
    lhs: usize,
    rhs: usize,
    tol: f64,
) -> bool {
    let a = &objectives_flat[lhs * num_objectives..(lhs + 1) * num_objectives];
    let b = &objectives_flat[rhs * num_objectives..(rhs + 1) * num_objectives];
    a.iter()
        .zip(b.iter())
        .all(|(&ai, &bi)| (ai - bi).abs() <= tol)
}

/// Extracts the indices of all non-dominated rows of an `num_points x num_objectives` row-major
/// objective matrix `objectives_flat` into caller-owned `out_indices` with zero heap allocations,
/// sorted in ascending order of the first objective $f_0$.
#[verified_engine::verified]
pub fn extract_pareto_frontier_indices_into(
    objectives_flat: &[f64],
    num_points: usize,
    num_objectives: usize,
    tolerance: f64,
    ws: &mut ParetoWorkspace,
    out_indices: &mut [usize],
) -> Result<usize, OptimizationError> {
    if num_objectives == 0 || objectives_flat.len() != num_points * num_objectives {
        return Err(OptimizationError::DimensionMismatch {
            expected: num_points.saturating_mul(num_objectives),
            actual: objectives_flat.len(),
        });
    }
    if ws.dominated.len() < num_points || out_indices.len() < num_points {
        return Err(OptimizationError::DimensionMismatch {
            expected: num_points,
            actual: ws.dominated.len().min(out_indices.len()),
        });
    }
    if !objectives_flat.iter().all(|v| v.is_finite()) || !tolerance.is_finite() || tolerance < 0.0 {
        return Err(OptimizationError::InvalidInput {
            reason: "Pareto objectives must be finite with tolerance >= 0".to_owned(),
        });
    }

    for flag in &mut ws.dominated[..num_points] {
        *flag = false;
    }
    for i in 0..num_points {
        if ws.dominated[i] {
            continue;
        }
        let row_i = &objectives_flat[i * num_objectives..(i + 1) * num_objectives];
        for j in 0..num_points {
            if i == j || ws.dominated[j] {
                continue;
            }
            let row_j = &objectives_flat[j * num_objectives..(j + 1) * num_objectives];
            if dominates(row_j, row_i, tolerance) {
                ws.dominated[i] = true;
                break;
            }
        }
    }

    let mut count = 0;
    for i in 0..num_points {
        if !ws.dominated[i] {
            out_indices[count] = i;
            count += 1;
        }
    }
    for k in 1..count {
        let idx_k = out_indices[k];
        let mut p = k;
        while p > 0 && row_lex_less(objectives_flat, num_objectives, idx_k, out_indices[p - 1]) {
            out_indices[p] = out_indices[p - 1];
            p -= 1;
        }
        out_indices[p] = idx_k;
    }
    let tol = tolerance.max(0.0);
    let mut kept = 0usize;
    for k in 0..count {
        let idx_k = out_indices[k];
        let mut duplicate = false;
        for &prev_idx in &out_indices[..kept] {
            if within_chebyshev_tol(objectives_flat, num_objectives, idx_k, prev_idx, tol) {
                duplicate = true;
                break;
            }
        }
        if !duplicate {
            out_indices[kept] = idx_k;
            kept += 1;
        }
    }
    Ok(kept)
}

/// Filters `candidates` down to its non-dominated Pareto frontier sorted by $f_0$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn extract_pareto_frontier(
    candidates: &[ParetoPoint],
    tolerance: f64,
) -> Result<Vec<ParetoPoint>, OptimizationError> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let m = candidates[0].objectives.len();
    if m == 0 {
        return Err(OptimizationError::InvalidInput {
            reason: "ParetoPoint must contain at least one objective".to_owned(),
        });
    }
    let mut flat = Vec::with_capacity(candidates.len() * m);
    for pt in candidates {
        if pt.objectives.len() != m {
            return Err(OptimizationError::DimensionMismatch {
                expected: m,
                actual: pt.objectives.len(),
            });
        }
        flat.extend_from_slice(&pt.objectives);
    }
    let mut ws = ParetoWorkspace::new(candidates.len());
    let mut indices = vec![0; candidates.len()];
    let count = extract_pareto_frontier_indices_into(
        &flat,
        candidates.len(),
        m,
        tolerance,
        &mut ws,
        &mut indices,
    )?;
    Ok(indices[..count]
        .iter()
        .map(|&idx| candidates[idx].clone())
        .collect())
}

/// Sweeps convex weighted-sum scalarizations $\min_{\mathbf{x} \in [\mathbf{l}, \mathbf{u}]} \sum_{m=1}^M w_m f_m(\mathbf{x})$
/// across `weight_vectors` via [`LbfgsBSolver`] and returns the filtered non-dominated frontier:
///
/// $$
/// \mathbf{x}^*(\mathbf{w}) \in \arg\min_{\mathbf{l} \le \mathbf{x} \le \mathbf{u}} \sum_{m=1}^M w_m f_m(\mathbf{x}), \qquad \mathbf{w} \in \Delta^{M-1}
/// $$
///
/// Reference: Miettinen (1999), *Nonlinear Multiobjective Optimization*, Ch. 3,
/// DOI: 10.1007/978-1-4615-5563-6; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Warm-starts each `L-BFGS-B` solve from the preceding Pareto iterate along the weight sweep
/// and prunes any dominated local optima via [`extract_pareto_frontier`].
///
/// # Domain of Validity
/// Recovers all supported Pareto-optimal points on convex Pareto fronts over $C^1$ objectives
/// $f_1, \dots, f_M$ with non-negative weight vectors $\mathbf{w} \ge \mathbf{0}, \sum_m w_m > 0$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn sweep_weighted_sum<E>(
    mut eval_objectives: E,
    x0: &DVector<f64>,
    bounds: &BoxBounds,
    weight_vectors: &[Vec<f64>],
    tolerance: f64,
) -> Result<Vec<ParetoPoint>, OptimizationError>
where
    E: FnMut(&[f64], &mut [f64], &mut DMatrix<f64>),
{
    if weight_vectors.is_empty() {
        return Ok(Vec::new());
    }
    let m = weight_vectors[0].len();
    let n = bounds.dim();
    if m == 0 || x0.len() != n {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: x0.len(),
        });
    }
    let solver = LbfgsBSolver::new(LbfgsBConfig {
        tolerance: tolerance.max(1e-8),
        ..LbfgsBConfig::default()
    });
    let mut lbfgs_ws = LbfgsBWorkspace::new(n, 8);
    let mut f_buf = vec![0.0; m];
    let mut jac_buf = DMatrix::zeros(m, n);
    let mut x_warm = x0.clone();
    let mut x_sol = DVector::zeros(n);
    let mut candidates = Vec::with_capacity(weight_vectors.len());

    for weights in weight_vectors {
        if weights.len() != m {
            return Err(OptimizationError::DimensionMismatch {
                expected: m,
                actual: weights.len(),
            });
        }
        let w_sum: f64 = weights.iter().copied().sum();
        if !weights.iter().all(|w| w.is_finite() && *w >= 0.0) || w_sum <= 0.0 {
            return Err(OptimizationError::InvalidInput {
                reason: "Pareto weight vector must be finite, non-negative, and non-zero"
                    .to_owned(),
            });
        }
        solver.solve_with_workspace(
            |x_in, grad_out| {
                eval_objectives(x_in, &mut f_buf, &mut jac_buf);
                grad_out.fill(0.0);
                let mut total = 0.0;
                for obj_i in 0..m {
                    let wi = weights[obj_i];
                    total += wi * f_buf[obj_i];
                    for d in 0..n {
                        grad_out[d] += wi * jac_buf[(obj_i, d)];
                    }
                }
                total
            },
            &x_warm,
            bounds,
            &mut lbfgs_ws,
            &mut x_sol,
        )?;
        eval_objectives(x_sol.as_slice(), &mut f_buf, &mut jac_buf);
        x_warm.copy_from(&x_sol);
        candidates.push(ParetoPoint {
            x: x_sol.clone(),
            objectives: f_buf.clone(),
        });
    }
    extract_pareto_frontier(&candidates, tolerance)
}

/// Solves a sequence of bi-objective $\varepsilon$-constraint problems
/// $\min_{\mathbf{x} \in [\mathbf{l}, \mathbf{u}]} f_0(\mathbf{x})$ s.t. $f_1(\mathbf{x}) \le \varepsilon_k$
/// via [`AugmentedLagrangianSolver`], recovering both convex and non-convex Pareto fronts:
///
/// $$
/// \min_{\mathbf{l} \le \mathbf{x} \le \mathbf{u}} f_0(\mathbf{x}) \quad \text{s.t.} \quad f_1(\mathbf{x}) - \varepsilon_k \le 0
/// $$
///
/// Reference: Haimes, Lasdon & Wismer (1971), DOI: 10.1109/TSMC.1971.4308298; Miettinen (1999),
/// Ch. 3.2, DOI: 10.1007/978-1-4615-5563-6; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Retains only feasible solutions satisfying $f_1(\mathbf{x}^*) \le \varepsilon_k + 10\tau$ before
/// extracting the non-dominated Pareto set.
///
/// # Domain of Validity
/// Valid for $C^1$ bi-objective functions $(f_0, f_1)$ over bounded hyper-rectangles $[\mathbf{l}, \mathbf{u}]$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn sweep_epsilon_constraint_2d<E>(
    mut eval_bi_objective: E,
    x0: &DVector<f64>,
    bounds: &BoxBounds,
    epsilons: &[f64],
    tolerance: f64,
) -> Result<Vec<ParetoPoint>, OptimizationError>
where
    E: FnMut(&[f64], &mut [f64; 2], &mut DMatrix<f64>),
{
    let n = bounds.dim();
    if x0.len() != n {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: x0.len(),
        });
    }
    let al_solver = AugmentedLagrangianSolver::new(AugmentedLagrangianConfig {
        feasibility_tolerance: tolerance.max(1e-6),
        optimality_tolerance: tolerance.max(1e-6),
        ..AugmentedLagrangianConfig::default()
    });
    let mut al_ws = AugmentedLagrangianWorkspace::new(n, 1, 0);
    let mut f_pair = [0.0; 2];
    let mut jac_2d = DMatrix::zeros(2, n);
    let mut x_warm = x0.clone();
    let mut x_sol = DVector::zeros(n);
    let mut candidates = Vec::with_capacity(epsilons.len());

    for &eps in epsilons {
        if !eps.is_finite() {
            return Err(OptimizationError::InvalidInput {
                reason: "epsilon-constraint bound must be finite".to_owned(),
            });
        }
        let mut stats = al_solver.solve_with_workspace(
            |x_in, grad_f, g_val, jac_g, _h_val, _jac_h| {
                eval_bi_objective(x_in, &mut f_pair, &mut jac_2d);
                for d in 0..n {
                    grad_f[d] = jac_2d[(0, d)];
                    jac_g[(0, d)] = jac_2d[(1, d)];
                }
                g_val[0] = f_pair[1] - eps;
                f_pair[0]
            },
            &x_warm,
            bounds,
            &mut al_ws,
            &mut x_sol,
        )?;
        if !stats.converged || stats.max_violation > 20.0 * tolerance.max(1e-5) {
            let retry_solver = AugmentedLagrangianSolver::new(AugmentedLagrangianConfig {
                initial_penalty: 200.0,
                feasibility_tolerance: tolerance.max(1e-6),
                optimality_tolerance: tolerance.max(1e-6),
                ..AugmentedLagrangianConfig::default()
            });
            stats = retry_solver.solve_with_workspace(
                |x_in, grad_f, g_val, jac_g, _h_val, _jac_h| {
                    eval_bi_objective(x_in, &mut f_pair, &mut jac_2d);
                    for d in 0..n {
                        grad_f[d] = jac_2d[(0, d)];
                        jac_g[(0, d)] = jac_2d[(1, d)];
                    }
                    g_val[0] = f_pair[1] - eps;
                    f_pair[0]
                },
                x0,
                bounds,
                &mut al_ws,
                &mut x_sol,
            )?;
        }
        eval_bi_objective(x_sol.as_slice(), &mut f_pair, &mut jac_2d);
        if stats.converged && stats.max_violation <= 20.0 * tolerance.max(1e-5) {
            x_warm.copy_from(&x_sol);
            candidates.push(ParetoPoint {
                x: x_sol.clone(),
                objectives: vec![f_pair[0], f_pair[1]],
            });
        }
    }
    extract_pareto_frontier(&candidates, tolerance)
}

// [cite:pure_math]
