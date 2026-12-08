//! Stagewise Plackett-Luce multi-competitor ranking model with MM and damped Newton estimators.

use crate::error::RankingError;
use math_memory::padded_slice_bytes;

/// Configuration for iterative Plackett-Luce and Bradley-Terry parameter estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankingFitConfig {
    /// Maximum MM or damped Newton iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on maximum absolute parameter update.
    pub tolerance: f64,
    /// Diagonal ridge regularization $\lambda \ge 0$ for Newton stability and identifiability.
    pub ridge: f64,
}

impl Default for RankingFitConfig {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            tolerance: 1e-10,
            ridge: 1e-6,
        }
    }
}

/// Convergence telemetry returned by MM and damped Newton ranking estimators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankingFitReport {
    /// Number of iterations executed.
    pub iterations: usize,
    /// Final stagewise log-likelihood $\ell(\hat{\boldsymbol{\theta}})$.
    pub log_likelihood: f64,
    /// Final maximum parameter update magnitude.
    pub max_delta: f64,
    /// Whether the convergence tolerance was satisfied.
    pub converged: bool,
}

/// Stagewise Plackett-Luce model over $m \ge 2$ competitors with positive worths $\boldsymbol{\gamma}$.
///
/// For a ranking $\pi = (\pi_1, \dots, \pi_k)$, the sequential choice probability is
/// $$P(\pi \mid \boldsymbol{\gamma}) = \prod_{j=1}^{k-1} \frac{\gamma_{\pi_j}}{\sum_{m=j}^{k} \gamma_{\pi_m}}$$
///
/// Reference: Hunter, D. R. (2004), *MM Algorithms for Generalized Bradley-Terry Models*,
/// *The Annals of Statistics* 32(1), 384–406, DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Log-likelihoods use shifted log-sum-exp terms, MM updates preserve strict positivity,
/// and damped Newton steps add diagonal ridge regularization before Cholesky factorization.
///
/// # Domain of Validity
/// Requires $m \ge 2$ competitors, strictly positive finite worths $\gamma_i > 0$,
/// and duplicate-free rankings of length $k \ge 2$ with indices in `0..m`.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::rankings::{
///     PlackettLuceModel, equal_skill_plackett_luce_fisher_diag,
/// };
///
/// let model = PlackettLuceModel::new(&[4.0, 2.0, 1.2, 0.8]).unwrap();
/// let p = model.order_probability(&[0, 1, 2, 3]).unwrap();
/// assert!((p - 0.15).abs() < 1e-12);
/// let info = equal_skill_plackett_luce_fisher_diag(4).unwrap();
/// assert!((info - 23.0 / 48.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PlackettLuceModel {
    worths: Vec<f64>,
}

impl PlackettLuceModel {
    /// Constructs a validated Plackett-Luce model from strictly positive worths.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn new(worths: &[f64]) -> Result<Self, RankingError> {
        validate_worths(worths)?;
        Ok(Self {
            worths: worths.to_vec(),
        })
    }

    /// Returns the slice of competitor worths $\boldsymbol{\gamma}$.
    #[verified_engine::verified]
    pub fn worths(&self) -> &[f64] {
        &self.worths
    }

    /// Evaluates exact stagewise probability $P(\pi \mid \boldsymbol{\gamma})$ for a finish order.
    #[verified_engine::verified]
    pub fn order_probability(&self, order: &[usize]) -> Result<f64, RankingError> {
        plackett_luce_order_probability(&self.worths, order)
    }
}

#[verified_engine::verified]
pub(crate) fn validate_worths(worths: &[f64]) -> Result<(), RankingError> {
    if worths.len() < 2 {
        return Err(RankingError::InsufficientCompetitors {
            count: worths.len(),
        });
    }
    for &w in worths {
        if !w.is_finite() || w <= 0.0 {
            return Err(RankingError::InvalidWorth { value: w });
        }
    }
    Ok(())
}

#[verified_engine::verified]
pub(super) fn validate_order(num_competitors: usize, order: &[usize]) -> Result<(), RankingError> {
    if order.len() < 2 {
        return Err(RankingError::InvalidRankingLength { len: order.len() });
    }
    for (i, &c) in order.iter().enumerate() {
        if c >= num_competitors {
            return Err(RankingError::CompetitorOutOfBounds {
                index: c,
                num_competitors,
            });
        }
        for &prev in &order[..i] {
            if prev == c {
                return Err(RankingError::DuplicateCompetitor { index: c });
            }
        }
    }
    Ok(())
}

#[verified_engine::verified]
pub(crate) fn validate_config(config: &RankingFitConfig) -> Result<(), RankingError> {
    if config.max_iterations == 0 {
        return Err(RankingError::InvalidConfig {
            reason: "max_iterations must be >= 1",
        });
    }
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(RankingError::InvalidConfig {
            reason: "tolerance must be finite and > 0",
        });
    }
    if !config.ridge.is_finite() || config.ridge < 0.0 {
        return Err(RankingError::InvalidConfig {
            reason: "ridge must be finite and >= 0",
        });
    }
    Ok(())
}

/// Computes the exact `OwnedByteArena` capacity in bytes required for Plackett-Luce fitting of `m` competitors.
#[verified_engine::verified]
pub fn plackett_luce_workspace_bytes(num_competitors: usize) -> usize {
    let m = num_competitors.max(2);
    let vec_bytes = padded_slice_bytes::<f64>(m).unwrap_or(0);
    let mat_bytes = padded_slice_bytes::<f64>(m * m).unwrap_or(0);
    6 * vec_bytes + 3 * mat_bytes + 128
}

/// Evaluates the exact stagewise Plackett-Luce probability $P(\pi \mid \boldsymbol{\gamma})$.
///
/// $$P(\pi \mid \boldsymbol{\gamma}) = \prod_{j=1}^{k-1} \frac{\gamma_{\pi_j}}{\sum_{m=j}^{k} \gamma_{\pi_m}}$$
///
/// Reference: Plackett, R. L. (1975), *The Analysis of Permutations*, DOI: `10.2307/2346567`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Accumulates remaining-pool worth sums in reverse stage order with zero heap allocations.
///
/// # Domain of Validity
/// Requires $\gamma_i > 0$ finite and a duplicate-free finish slice `order` of length $\ge 2$.
#[verified_engine::verified]
pub fn plackett_luce_order_probability(
    worths: &[f64],
    order: &[usize],
) -> Result<f64, RankingError> {
    validate_worths(worths)?;
    validate_order(worths.len(), order)?;
    let mut denom = worths[order[order.len() - 1]];
    let mut prob = 1.0;
    let mut idx = order.len() - 1;
    while idx > 0 {
        idx -= 1;
        let w = worths[order[idx]];
        denom += w;
        prob *= w / denom;
    }
    Ok(prob)
}

/// Evaluates the expected per-competitor diagonal Fisher information for an equal-skill $k$-way race:
/// $$I_{ii}(\mathbf{0}) = \sum_{s=2}^{k} \frac{s}{k} \cdot \frac{1}{s}\left(1 - \frac{1}{s}\right) = \frac{1}{k}\sum_{s=2}^{k} \frac{s - 1}{s}$$
///
/// For $k = 4$, $I_{ii}(\mathbf{0}) = \frac{23}{48} \approx 0.479167$.
///
/// Reference: Hunter, D. R. (2004), DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Direct finite sum of rational terms in `f64` with zero allocations.
///
/// # Domain of Validity
/// Requires $k \ge 2$ competitors.
#[verified_engine::verified]
pub fn equal_skill_plackett_luce_fisher_diag(k: usize) -> Result<f64, RankingError> {
    if k < 2 {
        return Err(RankingError::InsufficientCompetitors { count: k });
    }
    let mut sum = 0.0;
    for s in 2..=k {
        sum += ((s - 1) as f64) / (s as f64);
    }
    Ok(sum / (k as f64))
}

/// Evaluates total Plackett-Luce log-likelihood across a slice of finish-order rankings.
///
/// $$\ell(\boldsymbol{\theta}) = \sum_{r} \sum_{j=1}^{k_r - 1} \left(\ln \gamma_{\pi_{r,j}} - \ln \sum_{m=j}^{k_r} \gamma_{\pi_{r,m}}\right)$$
///
/// Reference: Hunter, D. R. (2004), DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Accumulates stage denominators in reverse order in `f64` with zero allocations.
///
/// # Domain of Validity
/// Requires positive finite worths and non-empty rankings with valid indices.
#[verified_engine::verified]
pub fn plackett_luce_log_likelihood(
    worths: &[f64],
    rankings: &[&[usize]],
) -> Result<f64, RankingError> {
    validate_worths(worths)?;
    if rankings.is_empty() {
        return Err(RankingError::InvalidRankingLength { len: 0 });
    }
    let mut ll = 0.0;
    for &order in rankings {
        validate_order(worths.len(), order)?;
        let mut denom = worths[order[order.len() - 1]];
        let mut idx = order.len() - 1;
        while idx > 0 {
            idx -= 1;
            let w = worths[order[idx]];
            denom += w;
            ll += w.ln() - denom.ln();
        }
    }
    Ok(ll)
}

/// Writes the exact $m \times m$ observed Plackett-Luce Fisher information matrix $-\nabla^2 \ell(\boldsymbol{\theta})$
/// into `fisher_out` (row-major, length $m^2$).
///
/// Reference: Hunter, D. R. (2004), DOI: `10.1214/aos/1079120141`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Symmetric positive-semidefinite accumulation with zero heap allocations.
///
/// # Domain of Validity
/// Requires `fisher_out.len() == worths.len() * worths.len()` and valid rankings.
#[verified_engine::verified]
pub fn plackett_luce_fisher_into(
    worths: &[f64],
    rankings: &[&[usize]],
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
    fisher_out.fill(0.0);
    for &order in rankings {
        validate_order(m, order)?;
        accumulate_order_fisher(worths, order, m, fisher_out);
    }
    Ok(())
}

#[verified_engine::verified]
fn accumulate_order_fisher(worths: &[f64], order: &[usize], m: usize, fisher_out: &mut [f64]) {
    for stage in 0..order.len().saturating_sub(1) {
        let active = &order[stage..];
        let mut denom = 0.0;
        for &c in active {
            denom += worths[c];
        }
        let inv_denom = 1.0 / denom;
        for &a in active {
            let pa = worths[a] * inv_denom;
            fisher_out[math_scalars::flatten_2d_index(a, a, m)] += pa * (1.0 - pa);
            for &b in active {
                if a != b {
                    let pb = worths[b] * inv_denom;
                    fisher_out[math_scalars::flatten_2d_index(b, a, m)] -= pa * pb;
                }
            }
        }
    }
}

#[verified_engine::verified]
pub(super) fn accumulate_grad_and_fisher(
    worths: &[f64],
    rankings: &[&[usize]],
    grad: &mut [f64],
    fisher: &mut [f64],
) -> f64 {
    let m = worths.len();
    grad.fill(0.0);
    fisher.fill(0.0);
    let mut ll = 0.0;
    for &order in rankings {
        for stage in 0..order.len().saturating_sub(1) {
            let active = &order[stage..];
            let winner = active[0];
            let mut denom = 0.0;
            for &c in active {
                denom += worths[c];
            }
            ll += worths[winner].ln() - denom.ln();
            grad[winner] += 1.0;
            let inv_denom = 1.0 / denom;
            for &a in active {
                let pa = worths[a] * inv_denom;
                grad[a] -= pa;
                fisher[math_scalars::flatten_2d_index(a, a, m)] += pa * (1.0 - pa);
                for &b in active {
                    if a != b {
                        fisher[math_scalars::flatten_2d_index(b, a, m)] -=
                            pa * (worths[b] * inv_denom);
                    }
                }
            }
        }
    }
    ll
}

pub use super::plackett_luce_fit::{fit_plackett_luce_mm_into, fit_plackett_luce_newton_into};
