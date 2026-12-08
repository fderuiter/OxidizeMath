//! Derivative-free Nelder-Mead and proximal `FISTA` weight optimization for [`LoraEnsemble`].

use super::ensemble::LoraEnsemble;
use super::strategies::{CombinationStrategy, ObjectiveStrategy};
use super::types::LoraStateDict;
use crate::error::LoraError;
use nalgebra::{DMatrix, DVector};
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

#[verified_engine::verified]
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
        if m.iter().count() != keys.len() {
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

#[verified_engine::verified]
fn accumulate_weighted_dict_in_place(
    modules: &[LoraStateDict],
    keys: &[String],
    weights: &[f64],
    scratch: &mut LoraStateDict,
) {
    for key in keys {
        if let Some(out_mat) = scratch
            .iter_mut()
            .find_map(|(k, v)| (k == key).then_some(v))
        {
            out_mat.fill(0.0);
            let out_slice = out_mat.as_mut_slice();
            for (mod_i, &wi) in modules.iter().zip(weights.iter()) {
                if wi == 0.0 {
                    continue;
                }
                if let Some(src) = mod_i.get(key) {
                    for (dst, &s) in out_slice.iter_mut().zip(src.as_slice().iter()) {
                        *dst += s * wi;
                    }
                }
            }
        }
    }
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
        let res_y = design * &y_ex - y_vec;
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
            let f_cand = 0.5 * (design * &w_cand - y_vec).norm_squared();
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
        let grad_w = design.transpose() * (design * &w - y_vec);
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
        let keys = validate_lora_opt_config(&self.modules, alpha, config)?;
        let n = self.modules.len();
        let mut scratch = self.modules[0].clone();
        let mut clamped_w = vec![0.0; n];
        let x0 = DVector::zeros(n);
        let solver = NelderMeadSolver::new(NelderMeadConfig {
            max_iterations: config.max_iterations,
            tolerance: config.tolerance,
            initial_step: config.initial_step,
            ..NelderMeadConfig::default()
        });
        let mut ws = NelderMeadWorkspace::new(n);
        let mut x_out = DVector::zeros(n);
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
                    accumulate_weighted_dict_in_place(
                        &self.modules,
                        &keys,
                        &clamped_w,
                        &mut scratch,
                    );
                    let raw_loss = task_loss(&scratch);
                    self.evaluate_objective(&clamped_w, raw_loss, alpha) + box_pen
                },
                &x0,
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
        if target.iter().count() != keys.len() {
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
            y_vec
                .rows_mut(offset, len)
                .copy_from_slice(t_target.as_slice());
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
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn sample_ensemble() -> (LoraEnsemble, LoraStateDict) {
        let mut m0 = LoraStateDict::new();
        m0.insert(
            "q_proj".to_string(),
            DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]),
        );
        let mut m1 = LoraStateDict::new();
        m1.insert(
            "q_proj".to_string(),
            DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]),
        );
        let mut m2 = LoraStateDict::new();
        m2.insert(
            "q_proj".to_string(),
            DMatrix::from_row_slice(2, 2, &[0.5, -0.5, 0.5, -0.5]),
        );

        // Target = 0.6 * m0 - 0.3 * m1 + 0.0 * m2
        let mut target = LoraStateDict::new();
        target.insert(
            "q_proj".to_string(),
            DMatrix::from_row_slice(2, 2, &[0.6, -0.3, -0.3, 0.6]),
        );
        (LoraEnsemble::new(vec![m0, m1, m2]), target)
    }

    #[test]
    fn test_lora_ensemble_nelder_mead_and_fista_recover_sparse_weights() {
        let (ensemble, target) = sample_ensemble();
        let cfg = LoraWeightOptConfig::default();

        let fista_res = ensemble
            .optimize_weights_fista(&target, 0.02, &cfg)
            .expect("FISTA LoRA weights");
        assert!(fista_res.converged);
        assert_relative_eq!(fista_res.weights[2], 0.0, epsilon = 1e-6);
        assert_relative_eq!(fista_res.weights[0], 0.6 - 0.02 / 6.0, epsilon = 1e-4);
        assert_relative_eq!(fista_res.weights[1], -0.3 + 0.02 / 6.0, epsilon = 1e-4);
        let target_mat_fista = target.get("q_proj").unwrap();
        let comb_mat = fista_res.combined.get("q_proj").unwrap();
        let expected_obj = ensemble.evaluate_objective(
            &fista_res.weights,
            0.5 * (comb_mat - target_mat_fista).norm_squared(),
            0.02,
        );
        assert_relative_eq!(fista_res.objective, expected_obj, epsilon = 1e-10);

        let target_mat = target.get("q_proj").unwrap().clone();
        let nm_res = ensemble
            .optimize_weights_nelder_mead(
                |comb| {
                    let mat = comb.get("q_proj").unwrap();
                    0.5 * (mat - &target_mat).norm_squared()
                },
                0.03,
                &cfg,
            )
            .expect("Nelder-Mead LoRA weights");
        assert!(nm_res.converged);
        assert!(nm_res.weights[2].abs() < 1e-3);
        assert!((nm_res.weights[0] - 0.595).abs() < 0.02);
        assert!((nm_res.weights[1] + 0.295).abs() < 0.02);
    }

    #[test]
    fn test_lora_fista_projects_bounds_in_loop_and_reports_exact_objective() {
        let mut m0 = LoraStateDict::new();
        m0.insert(
            "q_proj".to_string(),
            DMatrix::from_row_slice(2, 1, &[1.0, 1.0]),
        );
        let mut m1 = LoraStateDict::new();
        m1.insert(
            "q_proj".to_string(),
            DMatrix::from_row_slice(2, 1, &[1.0, 0.5]),
        );
        // Target = 0.8 * m0 + 0.2 * m1, but w_max = 0.4 forces m1 to compensate
        let mut target = LoraStateDict::new();
        target.insert(
            "q_proj".to_string(),
            DMatrix::from_row_slice(2, 1, &[1.0, 0.9]),
        );
        let ensemble = LoraEnsemble::new(vec![m0, m1]);
        let cfg = LoraWeightOptConfig {
            weight_bounds: [-0.2, 0.4],
            ..LoraWeightOptConfig::default()
        };
        let res = ensemble
            .optimize_weights_fista(&target, 0.0, &cfg)
            .expect("bounded FISTA");
        assert!(res.converged);
        assert!(res.weights.iter().all(|&w| (-0.2..=0.4).contains(&w)));
        assert_relative_eq!(res.weights[0], 0.4, epsilon = 1e-5);
        assert_relative_eq!(res.weights[1], 0.4, epsilon = 1e-5);
        let diff = res.combined.get("q_proj").unwrap() - target.get("q_proj").unwrap();
        let expected_obj =
            ensemble.evaluate_objective(&res.weights, 0.5 * diff.norm_squared(), 0.0);
        assert_relative_eq!(res.objective, expected_obj, epsilon = 1e-10);
    }
}

// [cite:lorahub]
