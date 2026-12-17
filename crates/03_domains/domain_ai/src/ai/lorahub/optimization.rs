//! Derivative-free Nelder-Mead and proximal `FISTA` weight optimization for [`LoraEnsemble`].

use super::ensemble::LoraEnsemble;
use super::strategies::{CombinationStrategy, ObjectiveStrategy, combine_weighted_slices_tiled};
use super::types::LoraStateDict;
use crate::error::LoraError;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use pure_math::pure_math::analysis::optimization::{
    NelderMeadConfig, NelderMeadSolver, NelderMeadWorkspace, soft_threshold,
};

/// Configuration for [`LoraEnsemble`] adapter weight solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraWeightOptConfig {
    /// Maximum optimizer iterations.
    pub max_iterations: usize,
    /// Convergence tolerance $\tau > 0$.
    pub tolerance: f64,
    /// Inclusive scalar box bounds $[w_{\min}, w_{\max}]$ per adapter weight.
    pub weight_bounds: [f64; 2],
    /// Initial simplex step size for derivative-free Nelder-Mead search.
    pub initial_step: f64,
}

impl Default for LoraWeightOptConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_iterations: 800,
            tolerance: 1e-7,
            weight_bounds: [-1.5, 1.5],
            initial_step: 0.25,
        }
    }
}

/// Converged adapter weights and merged [`LoraStateDict`] returned by [`LoraEnsemble`] solvers.
#[derive(Debug, Clone)]
pub struct LoraWeightOptResult {
    /// Optimal adapter weights $\mathbf{w}^* \in \mathbb{R}^N$.
    pub weights: Vec<f64>,
    /// Combined LoRA state dictionary $\sum_{i=1}^N w_i^* M_i$.
    pub combined: LoraStateDict,
    /// Final regularized objective value.
    pub objective: f64,
    /// Number of solver iterations executed.
    pub iterations: usize,
    /// Whether the solver met `config.tolerance` within `config.max_iterations`.
    pub converged: bool,
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn validate_lora_opt_config(
    modules: &[LoraStateDict],
    alpha: f64,
    config: &LoraWeightOptConfig,
) -> Result<Vec<String>, LoraError> {
    if modules.is_empty() {
        return Err(LoraError::EmptyEnsemble);
    }
    if !alpha.is_finite()
        || alpha < 0.0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.0
        || !config.initial_step.is_finite()
        || config.initial_step <= 0.0
        || !config.weight_bounds[0].is_finite()
        || !config.weight_bounds[1].is_finite()
        || config.weight_bounds[0] > config.weight_bounds[1]
    {
        return Err(LoraError::InvalidParameter(
            "regularization alpha, tolerance, initial_step, and weight_bounds must be valid finite numbers",
        ));
    }
    let mut keys: Vec<String> = modules[0].iter().map(|(k, _)| k.clone()).collect();
    keys.sort();
    for m in modules.iter().skip(1) {
        if m.len() != keys.len() {
            return Err(LoraError::KeyMismatch);
        }
        for key in &keys {
            let Some(t0) = modules[0].get(key) else {
                return Err(LoraError::KeyMismatch);
            };
            let Some(ti) = m.get(key) else {
                return Err(LoraError::KeyMismatch);
            };
            if t0.shape() != ti.shape() {
                return Err(LoraError::TensorShapeMismatch);
            }
        }
    }
    Ok(keys)
}

/// Merged low-rank LoRA factors $A^* = \sum_i w_i A_i$, $B^* = \sum_i w_i B_i$,
/// and resulting weight update $\Delta W = B^* A^*$ per Huang et al. (2023) LoraHub.
#[derive(Debug, Clone)]
pub struct LowRankComposition {
    /// Combined low-rank projection matrix $A^* \in \mathbb{R}^{r \times d_{\mathrm{in}}}$.
    pub a: DMatrix<f64>,
    /// Combined low-rank expansion matrix $B^* \in \mathbb{R}^{d_{\mathrm{out}} \times r}$.
    pub b: DMatrix<f64>,
    /// Materialized merged weight delta $\Delta W = B^* A^* \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$.
    pub delta_w: DMatrix<f64>,
}

/// Composes low-rank LoRA adapter factor pairs $(A_i, B_i)$ via scalar weights $w_i$
/// per Huang et al. (2023) LoraHub: $A^* = \sum_i w_i A_i$, $B^* = \sum_i w_i B_i$, $\Delta W = B^* A^*$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn compose_low_rank_adapters(
    a_matrices: &[DMatrix<f64>],
    b_matrices: &[DMatrix<f64>],
    weights: &[f64],
) -> Result<LowRankComposition, LoraError> {
    if a_matrices.is_empty() || b_matrices.is_empty() {
        return Err(LoraError::EmptyEnsemble);
    }
    if weights.is_empty() {
        return Err(LoraError::EmptyWeights);
    }
    if a_matrices.len() != weights.len() || b_matrices.len() != weights.len() {
        return Err(LoraError::WeightModuleMismatch);
    }
    let a_shape = a_matrices[0].shape();
    let b_shape = b_matrices[0].shape();
    if b_shape.1 != a_shape.0 {
        return Err(LoraError::TensorShapeMismatch);
    }
    let mut a_slices = Vec::with_capacity(a_matrices.len());
    let mut b_slices = Vec::with_capacity(b_matrices.len());
    for ((a_i, b_i), &w) in a_matrices.iter().zip(b_matrices.iter()).zip(weights.iter()) {
        if a_i.shape() != a_shape || b_i.shape() != b_shape {
            return Err(LoraError::TensorShapeMismatch);
        }
        if !w.is_finite() {
            return Err(LoraError::InvalidParameter("weights must be finite"));
        }
        a_slices.push(a_i.as_slice());
        b_slices.push(b_i.as_slice());
    }
    let mut a_merged = DMatrix::zeros(a_shape.0, a_shape.1);
    let mut b_merged = DMatrix::zeros(b_shape.0, b_shape.1);
    combine_weighted_slices_tiled(&a_slices, weights, a_merged.as_mut_slice());
    combine_weighted_slices_tiled(&b_slices, weights, b_merged.as_mut_slice());
    let delta_w = &b_merged * &a_merged;
    Ok(LowRankComposition {
        a: a_merged,
        b: b_merged,
        delta_w,
    })
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn solve_bounded_fista(
    design: &DMatrix<f64>,
    y_vec: &DVector<f64>,
    lambda_eff: f64,
    config: &LoraWeightOptConfig,
) -> (Vec<f64>, usize, bool) {
    let n = design.ncols();
    let [w_min, w_max] = config.weight_bounds;
    let init_w = 0.0_f64.clamp(w_min, w_max);
    let mut w = DVector::from_element(n, init_w);
    let mut y_ex = w.clone();
    let mut w_prev = w.clone();
    let mut w_cand = w.clone();
    let mut l_curr = design.iter().map(|v| v * v).sum::<f64>().max(1e-12);
    let mut t_curr = 1.0_f64;
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..config.max_iterations {
        w_prev.copy_from(&w);
        let res_y = &(design * &y_ex) - y_vec;
        let f_y = 0.5 * res_y.norm_squared();
        let grad_y = design.transpose() * &res_y;
        let mut eta = 0.0_f64;
        let mut accepted = false;
        for _ in 0..60 {
            let step = 1.0 / l_curr;
            let thresh = step * lambda_eff;
            let mut quad_lin = 0.0_f64;
            let mut diff_sq = 0.0_f64;
            for i in 0..n {
                let c = soft_threshold(y_ex[i] - step * grad_y[i], thresh).clamp(w_min, w_max);
                w_cand[i] = c;
                let d = c - y_ex[i];
                quad_lin += grad_y[i] * d;
                diff_sq += d * d;
            }
            let f_cand = 0.5 * (&(design * &w_cand) - y_vec).norm_squared();
            if f_cand.is_finite()
                && f_cand <= f_y + quad_lin + 0.5 * l_curr * diff_sq + 1e-12 * (1.0 + f_y)
            {
                eta = step;
                accepted = true;
                break;
            }
            l_curr *= 2.0;
        }
        iters = iter + 1;
        if !accepted {
            w.copy_from(&w_prev);
            break;
        }
        let mut restart_dot = 0.0_f64;
        for i in 0..n {
            restart_dot += (y_ex[i] - w_cand[i]) * (w_cand[i] - w_prev[i]);
            w[i] = w_cand[i];
        }
        let grad_w = design.transpose() * (&(design * &w) - y_vec);
        let mut pg_inf = 0.0_f64;
        for i in 0..n {
            let p = soft_threshold(w[i] - eta * grad_w[i], eta * lambda_eff).clamp(w_min, w_max);
            pg_inf = pg_inf.max((w[i] - p).abs() / eta);
        }
        if pg_inf <= config.tolerance {
            converged = true;
            break;
        }
        let (t_next, beta) = if restart_dot > 0.0 {
            (1.0, 0.0)
        } else {
            let tn = 0.5 * (1.0 + (1.0 + 4.0 * t_curr * t_curr).sqrt());
            (tn, (t_curr - 1.0) / tn)
        };
        for i in 0..n {
            y_ex[i] = (w[i] + beta * (w[i] - w_prev[i])).clamp(w_min, w_max);
        }
        t_curr = t_next;
    }
    (w.iter().copied().collect(), iters, converged)
}

impl<C: CombinationStrategy, O: ObjectiveStrategy> LoraEnsemble<C, O> {
    /// Optimizes black-box LoRA ensemble weights via derivative-free [`NelderMeadSolver`]:
    ///
    /// $$
    /// \min_{\mathbf{w} \in [w_{\min}, w_{\max}]^N} \mathcal{L}_{\text{task}}\!\left(\sum_{i=1}^N w_i M_i\right) + \frac{\alpha}{N}\sum_{i=1}^N |w_i|
    /// $$
    ///
    /// Reference: Huang et al. (2023), *LoraHub: Efficient Cross-Task Generalization via Dynamic
    /// LoRA Composition*, arXiv:2307.13269;
    /// [`docs/math_specs/domain_applied.md`](../../../../../../docs/math_specs/domain_applied.md).
    ///
    /// # Stability
    /// Reuses a single preallocated [`LoraStateDict`] scratch buffer across simplex evaluations and
    /// clamps candidate weights onto `[w_min, w_max]` with quadratic exterior penalty outside bounds.
    ///
    /// # Domain of Validity
    /// Requires a non-empty ensemble with matching tensor keys and shapes, $\alpha \ge 0$, and
    /// finite scalar `task_loss` evaluations.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn optimize_weights_nelder_mead<F>(
        &self,
        mut task_loss: F,
        alpha: f64,
        config: &LoraWeightOptConfig,
    ) -> Result<LoraWeightOptResult, LoraError>
    where
        F: FnMut(&LoraStateDict) -> f64,
    {
        let _keys = validate_lora_opt_config(&self.modules, alpha, config)?;
        let n = self.modules.len();
        let mut clamped_w = vec![0.0; n];
        let x0 = DVector::zeros(n);
        let solver = NelderMeadSolver::new(NelderMeadConfig {
            max_iterations: config.max_iterations,
            tolerance: config.tolerance,
            initial_step: config.initial_step,
            ..NelderMeadConfig::default()
        });
        let mut ws = NelderMeadWorkspace::new(n);
        let x0_dense = engine_linalg::DenseVector::from_slice(x0.as_slice());
        let mut x_out = engine_linalg::DenseVector::zeros(n);
        let [w_min, w_max] = config.weight_bounds;

        let stats = solver
            .solve_with_workspace(
                |w_raw| {
                    let mut box_pen = 0.0;
                    for i in 0..n {
                        let c = w_raw[i].clamp(w_min, w_max);
                        let diff = w_raw[i] - c;
                        box_pen += 1e4 * diff * diff;
                        clamped_w[i] = c;
                    }
                    let Ok(combined) = self.combine(&clamped_w) else {
                        return f64::INFINITY;
                    };
                    let raw_loss = task_loss(&combined);
                    self.evaluate_objective(&clamped_w, raw_loss, alpha) + box_pen
                },
                &x0_dense,
                &mut ws,
                &mut x_out,
            )
            .map_err(|e| LoraError::OptimizationFailed(e.to_string()))?;

        let weights: Vec<f64> = x_out.iter().map(|w| w.clamp(w_min, w_max)).collect();
        let combined = self.combine(&weights)?;
        let final_loss = task_loss(&combined);
        let objective = self.evaluate_objective(&weights, final_loss, alpha);
        Ok(LoraWeightOptResult {
            weights,
            combined,
            objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }

    /// Optimizes sparse $L_1$-regularized LoRA adapter weights against a target [`LoraStateDict`] via `FISTA`:
    ///
    /// $$
    /// \min_{\mathbf{w} \in \mathbb{R}^N} \frac{1}{2}\left\|\sum_{i=1}^N w_i \operatorname{vec}(M_i) - \operatorname{vec}(T)\right\|_2^2 + \lambda \|\mathbf{w}\|_1
    /// $$
    ///
    /// Reference: Huang et al. (2023), arXiv:2307.13269; Beck & Teboulle (2009), DOI: 10.1137/080716542;
    /// [`docs/math_specs/domain_applied.md`](../../../../../../docs/math_specs/domain_applied.md).
    ///
    /// # Stability
    /// Uses Nesterov-accelerated proximal soft-thresholding (`FISTA`) with adaptive gradient restart
    /// and deterministic key ordering across LoRA state dictionaries.
    ///
    /// # Domain of Validity
    /// Requires non-empty `self.modules` and `target` sharing identical parameter keys and shapes,
    /// with finite entries and regularization weight $\lambda \ge 0$.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn optimize_weights_fista(
        &self,
        target: &LoraStateDict,
        lambda: f64,
        config: &LoraWeightOptConfig,
    ) -> Result<LoraWeightOptResult, LoraError> {
        let keys = validate_lora_opt_config(&self.modules, lambda, config)?;
        if target.len() != keys.len() {
            return Err(LoraError::KeyMismatch);
        }
        let mut total_rows = 0usize;
        for key in &keys {
            let Some(t_target) = target.get(key) else {
                return Err(LoraError::KeyMismatch);
            };
            let Some(t0) = self.modules[0].get(key) else {
                return Err(LoraError::KeyMismatch);
            };
            if t_target.shape() != t0.shape() {
                return Err(LoraError::TensorShapeMismatch);
            }
            total_rows += t_target.len();
        }
        if total_rows == 0 {
            return Err(LoraError::InvalidParameter(
                "LoRA tensors must be non-empty",
            ));
        }

        let n = self.modules.len();
        let mut design = DMatrix::zeros(total_rows, n);
        let mut y_vec = DVector::zeros(total_rows);
        let mut offset = 0usize;
        for key in &keys {
            let t_target = target.get(key).ok_or(LoraError::KeyMismatch)?;
            let len = t_target.len();
            y_vec.as_mut_slice()[offset..offset + len].copy_from_slice(t_target.as_slice());
            for (col_idx, module) in self.modules.iter().enumerate() {
                let m_ten = module.get(key).ok_or(LoraError::KeyMismatch)?;
                for (r, &val) in m_ten.as_slice().iter().enumerate() {
                    design[(offset + r, col_idx)] = val;
                }
            }
            offset += len;
        }

        let lambda_eff = lambda / (n as f64);
        let (weights, iterations, converged) =
            solve_bounded_fista(&design, &y_vec, lambda_eff, config);
        let combined = self.combine(&weights)?;
        let mut raw_loss = 0.0_f64;
        for key in &keys {
            let t_target = target.get(key).ok_or(LoraError::KeyMismatch)?;
            let t_comb = combined.get(key).ok_or(LoraError::KeyMismatch)?;
            raw_loss += 0.5 * (t_comb - t_target).norm_squared();
        }
        let objective = self.evaluate_objective(&weights, raw_loss, lambda);
        Ok(LoraWeightOptResult {
            weights,
            combined,
            objective,
            iterations,
            converged,
        })
    }
}

#[cfg(test)]
#[path = "optimization_tests.rs"]
mod tests;

// [cite:lorahub]
