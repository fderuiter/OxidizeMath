//! Iterative MM and damped Newton-Raphson estimators for Plackett-Luce models.

use super::plackett_luce::{
    RankingFitConfig, RankingFitReport, accumulate_grad_and_fisher, plackett_luce_log_likelihood,
    validate_config, validate_order,
};
use crate::error::RankingError;
use engine_linalg::{cholesky_factor, cholesky_solve_factored};
use math_memory::{OwnedByteArena, SolverWorkspace};

/// Fits Plackett-Luce worths $\hat{\boldsymbol{\gamma}}$ via Hunter's (2004) MM algorithm
/// using `OwnedByteArena` scratch buffers with zero heap allocations during iteration.
///
/// $$\gamma_i^{(t+1)} = \frac{W_i}{\sum_r \sum_{j=1}^{k_r-1} \frac{\mathbf{1}[i \in S_{r,j}]}{\sum_{m=j}^{k_r} \gamma_{\pi_{r,m}}^{(t)}}}$$
///
/// Reference: Hunter, D. R. (2004), DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Monotonically non-decreasing log-likelihood per MM step; normalizes worths to unit mean.
///
/// # Domain of Validity
/// Requires $m \ge 2$, non-empty valid rankings, `worths_out.len() == m`, and arena sized by [`super::plackett_luce::plackett_luce_workspace_bytes`].
#[verified_engine::verified]
pub fn fit_plackett_luce_mm_into(
    num_competitors: usize,
    rankings: &[&[usize]],
    config: &RankingFitConfig,
    arena: &mut OwnedByteArena,
    worths_out: &mut [f64],
) -> Result<RankingFitReport, RankingError> {
    validate_config(config)?;
    if num_competitors < 2 {
        return Err(RankingError::InsufficientCompetitors {
            count: num_competitors,
        });
    }
    if worths_out.len() != num_competitors {
        return Err(RankingError::DimensionMismatch {
            expected: num_competitors,
            actual: worths_out.len(),
        });
    }
    if rankings.is_empty() {
        return Err(RankingError::InvalidRankingLength { len: 0 });
    }
    for &order in rankings {
        validate_order(num_competitors, order)?;
    }

    let mut cursor = arena.cursor();
    let wins = cursor.alloc_slice::<f64>(num_competitors)?;
    let denoms = cursor.alloc_slice::<f64>(num_competitors)?;
    for &order in rankings {
        for &winner in &order[..order.len() - 1] {
            wins[winner] += 1.0;
        }
    }
    worths_out.fill(1.0);

    let mut iterations = 0usize;
    let mut max_delta = f64::INFINITY;
    let mut converged = false;
    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        denoms.fill(0.0);
        for &order in rankings {
            let mut pool = worths_out[order[order.len() - 1]];
            let mut idx = order.len() - 1;
            while idx > 0 {
                idx -= 1;
                pool += worths_out[order[idx]];
                let inv_pool = 1.0 / pool;
                for &c in &order[idx..] {
                    denoms[c] += inv_pool;
                }
            }
        }
        let mut sum_w = 0.0_f64;
        for i in 0..num_competitors {
            let updated = (wins[i] + config.ridge) / (denoms[i] + config.ridge).max(1e-15);
            denoms[i] = updated;
            sum_w += updated;
        }
        let scale = (num_competitors as f64) / sum_w.max(1e-15);
        max_delta = 0.0;
        for i in 0..num_competitors {
            let next_w = denoms[i] * scale;
            let diff = (next_w - worths_out[i]).abs();
            if diff > max_delta {
                max_delta = diff;
            }
            worths_out[i] = next_w;
        }
        if max_delta <= config.tolerance {
            converged = true;
            break;
        }
    }
    let log_likelihood = plackett_luce_log_likelihood(worths_out, rankings)?;
    Ok(RankingFitReport {
        iterations,
        log_likelihood,
        max_delta,
        converged,
    })
}

/// Fits Plackett-Luce worths $\hat{\boldsymbol{\gamma}}$ via ridge-damped Newton-Raphson
/// on log-worths $\boldsymbol{\theta} = \ln \boldsymbol{\gamma}$ over `OwnedByteArena`.
///
/// Reference: Hunter, D. R. (2004), DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Solves $(I(\boldsymbol{\theta}) + \lambda I)\Delta\boldsymbol{\theta} = \nabla \ell$
/// via `engine_linalg::cholesky_factor` with backtracking line search and zero-mean centering.
///
/// # Domain of Validity
/// Requires $m \ge 2$, non-empty valid rankings, `config.ridge > 0`, and arena sized by [`super::plackett_luce::plackett_luce_workspace_bytes`].
#[verified_engine::verified]
pub fn fit_plackett_luce_newton_into(
    num_competitors: usize,
    rankings: &[&[usize]],
    config: &RankingFitConfig,
    arena: &mut OwnedByteArena,
    worths_out: &mut [f64],
) -> Result<RankingFitReport, RankingError> {
    validate_config(config)?;
    if num_competitors < 2 {
        return Err(RankingError::InsufficientCompetitors {
            count: num_competitors,
        });
    }
    if worths_out.len() != num_competitors {
        return Err(RankingError::DimensionMismatch {
            expected: num_competitors,
            actual: worths_out.len(),
        });
    }
    if rankings.is_empty() {
        return Err(RankingError::InvalidRankingLength { len: 0 });
    }
    for &order in rankings {
        validate_order(num_competitors, order)?;
    }

    let m = num_competitors;
    let mut cursor = arena.cursor();
    let theta = cursor.alloc_slice::<f64>(m)?;
    let grad = cursor.alloc_slice::<f64>(m)?;
    let step = cursor.alloc_slice::<f64>(m)?;
    let trial_w = cursor.alloc_slice::<f64>(m)?;
    let fisher = cursor.alloc_slice::<f64>(m * m)?;
    let chol = cursor.alloc_slice::<f64>(m * m)?;
    worths_out.fill(1.0);

    let ridge = config.ridge.max(1e-8);
    let mut iterations = 0usize;
    let mut max_delta = f64::INFINITY;
    let mut converged = false;
    let mut ll = 0.0;

    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        ll = accumulate_grad_and_fisher(worths_out, rankings, grad, fisher);
        for i in 0..m {
            grad[i] -= ridge * theta[i];
            fisher[math_scalars::flatten_2d_index(i, i, m)] += ridge;
        }
        cholesky_factor(fisher, chol, m)?;
        cholesky_solve_factored(chol, grad, step, m)?;

        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..16 {
            let mut mean_t = 0.0;
            for i in 0..m {
                mean_t += theta[i] + alpha * step[i];
            }
            mean_t /= m as f64;
            for i in 0..m {
                trial_w[i] = (theta[i] + alpha * step[i] - mean_t)
                    .clamp(-20.0, 20.0)
                    .exp();
            }
            let trial_ll = plackett_luce_log_likelihood(trial_w, rankings)?;
            if trial_ll >= ll - 1e-12 {
                max_delta = 0.0;
                for i in 0..m {
                    let next_t = (theta[i] + alpha * step[i] - mean_t).clamp(-20.0, 20.0);
                    max_delta = max_delta.max((next_t - theta[i]).abs());
                    theta[i] = next_t;
                    worths_out[i] = trial_w[i];
                }
                ll = trial_ll;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted || max_delta <= config.tolerance {
            converged = max_delta <= config.tolerance;
            break;
        }
    }
    normalize_mean_one(worths_out);
    Ok(RankingFitReport {
        iterations,
        log_likelihood: ll,
        max_delta,
        converged,
    })
}

#[verified_engine::verified]
fn normalize_mean_one(worths: &mut [f64]) {
    let sum: f64 = worths.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        let scale = (worths.len() as f64) / sum;
        for w in worths.iter_mut() {
            *w *= scale;
        }
    }
}
