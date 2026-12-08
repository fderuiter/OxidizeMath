//! Pairwise Bradley-Terry model, Fisher information, and zero-allocation MM / Newton solvers.

use super::plackett_luce::{RankingFitConfig, RankingFitReport, validate_config, validate_worths};
use crate::error::RankingError;
use engine_linalg::{cholesky_factor, cholesky_solve_factored};
use math_memory::{OwnedByteArena, SolverWorkspace};

/// Weighted pairwise comparison outcome between two competitors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairwiseComparison {
    /// Winning competitor index in `0..num_competitors`.
    pub winner: usize,
    /// Losing competitor index in `0..num_competitors`.
    pub loser: usize,
    /// Non-negative observation weight (e.g., win count `1.0`).
    pub weight: f64,
}

impl PairwiseComparison {
    /// Constructs a validated pairwise comparison with `winner != loser` and `weight > 0`.
    #[verified_engine::verified]
    pub fn new(winner: usize, loser: usize, weight: f64) -> Result<Self, RankingError> {
        if winner == loser {
            return Err(RankingError::DuplicateCompetitor { index: winner });
        }
        if !weight.is_finite() || weight <= 0.0 {
            return Err(RankingError::InvalidWorth { value: weight });
        }
        Ok(Self {
            winner,
            loser,
            weight,
        })
    }
}

/// Pairwise Bradley-Terry ranking model with positive competitor strengths $\boldsymbol{\gamma}$.
///
/// The probability that competitor $i$ defeats competitor $j$ is
/// $$P(i \succ j \mid \boldsymbol{\gamma}) = \frac{\gamma_i}{\gamma_i + \gamma_j}$$
///
/// Reference: Bradley, R. A., & Terry, M. E. (1952), *Rank Analysis of Incomplete Block Designs*,
/// *Biometrika* 39(3/4), 324–345, DOI: `10.1093/biomet/39.3-4.324`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Equivalent to the $k = 2$ specialization of Plackett-Luce with strictly positive strengths.
///
/// # Domain of Validity
/// Requires $m \ge 2$ competitors and strictly positive finite strengths $\gamma_i > 0$.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::rankings::BradleyTerryModel;
///
/// let bt = BradleyTerryModel::new(&[3.0, 1.0]).unwrap();
/// assert!((bt.win_probability(0, 1).unwrap() - 0.75).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct BradleyTerryModel {
    worths: Vec<f64>,
}

impl BradleyTerryModel {
    /// Constructs a validated Bradley-Terry model.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn new(worths: &[f64]) -> Result<Self, RankingError> {
        validate_worths(worths)?;
        Ok(Self {
            worths: worths.to_vec(),
        })
    }

    /// Returns the slice of competitor strengths.
    #[verified_engine::verified]
    pub fn worths(&self) -> &[f64] {
        &self.worths
    }

    /// Evaluates pairwise win probability $P(i \succ j) = \gamma_i / (\gamma_i + \gamma_j)$.
    #[verified_engine::verified]
    pub fn win_probability(&self, i: usize, j: usize) -> Result<f64, RankingError> {
        let m = self.worths.len();
        if i >= m {
            return Err(RankingError::CompetitorOutOfBounds {
                index: i,
                num_competitors: m,
            });
        }
        if j >= m {
            return Err(RankingError::CompetitorOutOfBounds {
                index: j,
                num_competitors: m,
            });
        }
        bradley_terry_probability(self.worths[i], self.worths[j])
    }
}

/// Evaluates pairwise Bradley-Terry probability $\gamma_i / (\gamma_i + \gamma_j)$.
///
/// $$P(i \succ j) = \frac{\gamma_i}{\gamma_i + \gamma_j}$$
///
/// Reference: Bradley & Terry (1952), DOI: `10.1093/biomet/39.3-4.324`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Direct ratio of positive finite scalars with zero heap allocations.
///
/// # Domain of Validity
/// Requires $\gamma_i > 0$ and $\gamma_j > 0$ finite.
#[verified_engine::verified]
pub fn bradley_terry_probability(worth_i: f64, worth_j: f64) -> Result<f64, RankingError> {
    if !worth_i.is_finite() || worth_i <= 0.0 {
        return Err(RankingError::InvalidWorth { value: worth_i });
    }
    if !worth_j.is_finite() || worth_j <= 0.0 {
        return Err(RankingError::InvalidWorth { value: worth_j });
    }
    Ok(worth_i / (worth_i + worth_j))
}

#[verified_engine::verified]
fn validate_comparisons(
    num_competitors: usize,
    comparisons: &[PairwiseComparison],
) -> Result<(), RankingError> {
    if comparisons.is_empty() {
        return Err(RankingError::InvalidRankingLength { len: 0 });
    }
    for &c in comparisons {
        if c.winner >= num_competitors {
            return Err(RankingError::CompetitorOutOfBounds {
                index: c.winner,
                num_competitors,
            });
        }
        if c.loser >= num_competitors {
            return Err(RankingError::CompetitorOutOfBounds {
                index: c.loser,
                num_competitors,
            });
        }
        if c.winner == c.loser {
            return Err(RankingError::DuplicateCompetitor { index: c.winner });
        }
        if !c.weight.is_finite() || c.weight <= 0.0 {
            return Err(RankingError::InvalidWorth { value: c.weight });
        }
    }
    Ok(())
}

/// Evaluates the weighted Bradley-Terry log-likelihood across pairwise outcomes.
///
/// $$\ell(\boldsymbol{\theta}) = \sum_{(i, j, w)} w \ln \frac{\gamma_i}{\gamma_i + \gamma_j}$$
///
/// Reference: Bradley & Terry (1952), DOI: `10.1093/biomet/39.3-4.324`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Zero-allocation scalar accumulation in `f64`.
///
/// # Domain of Validity
/// Requires strictly positive worths and non-empty valid pairwise comparisons.
#[verified_engine::verified]
pub fn bradley_terry_log_likelihood(
    worths: &[f64],
    comparisons: &[PairwiseComparison],
) -> Result<f64, RankingError> {
    validate_worths(worths)?;
    validate_comparisons(worths.len(), comparisons)?;
    let mut ll = 0.0;
    for &c in comparisons {
        let wi = worths[c.winner];
        let wj = worths[c.loser];
        ll += c.weight * (wi.ln() - (wi + wj).ln());
    }
    Ok(ll)
}

/// Writes the exact $m \times m$ Bradley-Terry Fisher information matrix into `fisher_out`.
///
/// Reference: Hunter (2004), DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Symmetric positive-semidefinite Laplacian accumulation with zero heap allocations.
///
/// # Domain of Validity
/// Requires `fisher_out.len() == worths.len() * worths.len()` and valid comparisons.
#[verified_engine::verified]
pub fn bradley_terry_fisher_into(
    worths: &[f64],
    comparisons: &[PairwiseComparison],
    fisher_out: &mut [f64],
) -> Result<(), RankingError> {
    validate_worths(worths)?;
    let m = worths.len();
    if fisher_out.len() != m * m {
        return Err(RankingError::DimensionMismatch {
            expected: m * m,
            actual: fisher_out.len(),
        });
    }
    validate_comparisons(m, comparisons)?;
    fisher_out.fill(0.0);
    for &c in comparisons {
        let p = worths[c.winner] / (worths[c.winner] + worths[c.loser]);
        let info = c.weight * p * (1.0 - p);
        fisher_out[c.winner * m + c.winner] += info;
        fisher_out[c.loser * m + c.loser] += info;
        fisher_out[c.winner * m + c.loser] -= info;
        fisher_out[c.loser * m + c.winner] -= info;
    }
    Ok(())
}

/// Fits Bradley-Terry worths via Zermelo/Hunter MM iteration over `OwnedByteArena`.
///
/// Reference: Hunter (2004), DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Guaranteed monotone log-likelihood ascent with zero heap allocations per iteration.
///
/// # Domain of Validity
/// Requires $m \ge 2$, non-empty valid comparisons, and arena sized by [`super::plackett_luce_workspace_bytes`].
#[verified_engine::verified]
pub fn fit_bradley_terry_mm_into(
    num_competitors: usize,
    comparisons: &[PairwiseComparison],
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
    validate_comparisons(num_competitors, comparisons)?;

    let mut cursor = arena.cursor();
    let wins = cursor.alloc_slice::<f64>(num_competitors)?;
    let denoms = cursor.alloc_slice::<f64>(num_competitors)?;
    for &c in comparisons {
        wins[c.winner] += c.weight;
    }
    worths_out.fill(1.0);

    let mut iterations = 0usize;
    let mut max_delta = f64::INFINITY;
    let mut converged = false;
    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        denoms.fill(0.0);
        for &c in comparisons {
            let term = c.weight / (worths_out[c.winner] + worths_out[c.loser]);
            denoms[c.winner] += term;
            denoms[c.loser] += term;
        }
        let mut sum_w = 0.0_f64;
        for i in 0..num_competitors {
            let next = (wins[i] + config.ridge) / (denoms[i] + config.ridge).max(1e-15);
            denoms[i] = next;
            sum_w += next;
        }
        let scale = (num_competitors as f64) / sum_w.max(1e-15);
        max_delta = 0.0;
        for i in 0..num_competitors {
            let val = denoms[i] * scale;
            max_delta = max_delta.max((val - worths_out[i]).abs());
            worths_out[i] = val;
        }
        if max_delta <= config.tolerance {
            converged = true;
            break;
        }
    }
    let log_likelihood = bradley_terry_log_likelihood(worths_out, comparisons)?;
    Ok(RankingFitReport {
        iterations,
        log_likelihood,
        max_delta,
        converged,
    })
}

/// Fits Bradley-Terry worths via ridge-damped Newton-Raphson over `OwnedByteArena`.
///
/// Reference: Hunter (2004), DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Solves $(I(\boldsymbol{\theta}) + \lambda I)\Delta\boldsymbol{\theta} = \nabla \ell$
/// via `engine_linalg::cholesky_factor` with zero heap allocations.
///
/// # Domain of Validity
/// Requires $m \ge 2$, non-empty valid comparisons, and arena sized by [`super::plackett_luce_workspace_bytes`].
#[verified_engine::verified]
pub fn fit_bradley_terry_newton_into(
    num_competitors: usize,
    comparisons: &[PairwiseComparison],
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
    validate_comparisons(num_competitors, comparisons)?;

    let m = num_competitors;
    let mut cursor = arena.cursor();
    let theta = cursor.alloc_slice::<f64>(m)?;
    let grad = cursor.alloc_slice::<f64>(m)?;
    let step = cursor.alloc_slice::<f64>(m)?;
    let fisher = cursor.alloc_slice::<f64>(m * m)?;
    let chol = cursor.alloc_slice::<f64>(m * m)?;
    worths_out.fill(1.0);

    let ridge = config.ridge.max(1e-8);
    let mut iterations = 0usize;
    let mut max_delta = f64::INFINITY;
    let mut converged = false;

    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        grad.fill(0.0);
        fisher.fill(0.0);
        for &c in comparisons {
            let p = worths_out[c.winner] / (worths_out[c.winner] + worths_out[c.loser]);
            grad[c.winner] += c.weight * (1.0 - p);
            grad[c.loser] -= c.weight * (1.0 - p);
            let info = c.weight * p * (1.0 - p);
            fisher[c.winner * m + c.winner] += info;
            fisher[c.loser * m + c.loser] += info;
            fisher[c.winner * m + c.loser] -= info;
            fisher[c.loser * m + c.winner] -= info;
        }
        for i in 0..m {
            grad[i] -= ridge * theta[i];
            fisher[math_scalars::flatten_2d_index(i, i, m)] += ridge;
        }
        cholesky_factor(fisher, chol, m)?;
        cholesky_solve_factored(chol, grad, step, m)?;
        let mean_step: f64 = step.iter().sum::<f64>() / (m as f64);
        max_delta = 0.0;
        for i in 0..m {
            let delta = (step[i] - mean_step).clamp(-2.0, 2.0);
            theta[i] = (theta[i] + delta).clamp(-20.0, 20.0);
            max_delta = max_delta.max(delta.abs());
            worths_out[i] = theta[i].exp();
        }
        if max_delta <= config.tolerance {
            converged = true;
            break;
        }
    }
    let sum: f64 = worths_out.iter().sum();
    let scale = (m as f64) / sum.max(1e-15);
    for w in worths_out.iter_mut() {
        *w *= scale;
    }
    let log_likelihood = bradley_terry_log_likelihood(worths_out, comparisons)?;
    Ok(RankingFitReport {
        iterations,
        log_likelihood,
        max_delta,
        converged,
    })
}
