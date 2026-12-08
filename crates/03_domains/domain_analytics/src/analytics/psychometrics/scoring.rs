//! Expected A Posteriori (`EAP`) quadrature and Maximum A Posteriori (`MAP`) IRT ability scoring.

use super::irt::IrtItem;
use crate::error::PsychometricsError;
use math_memory::{OwnedByteArena, SolverWorkspace, padded_slice_bytes};

/// Configuration for `EAP` numerical quadrature over a Gaussian prior $\mathcal{N}(\mu_0, \sigma_0^2)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EapConfig {
    /// Prior mean $\mu_0$.
    pub prior_mean: f64,
    /// Prior standard deviation $\sigma_0 > 0$.
    pub prior_sd: f64,
    /// Lower quadrature endpoint $\theta_{\min}$.
    pub theta_min: f64,
    /// Upper quadrature endpoint $\theta_{\max}$.
    pub theta_max: f64,
    /// Number of quadrature nodes $Q \ge 5$.
    pub num_points: usize,
}

impl Default for EapConfig {
    fn default() -> Self {
        Self {
            prior_mean: 0.0,
            prior_sd: 1.0,
            theta_min: -5.0,
            theta_max: 5.0,
            num_points: 61,
        }
    }
}

/// Configuration for damped Newton-Raphson `MAP` ability estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapConfig {
    /// Prior mean $\mu_0$.
    pub prior_mean: f64,
    /// Prior standard deviation $\sigma_0 > 0$.
    pub prior_sd: f64,
    /// Maximum Newton iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on $|\Delta\theta|$.
    pub tolerance: f64,
}

impl Default for MapConfig {
    fn default() -> Self {
        Self {
            prior_mean: 0.0,
            prior_sd: 1.0,
            max_iterations: 60,
            tolerance: 1e-9,
        }
    }
}

/// Posterior ability estimate $\hat{\theta}$ and standard error $\text{SE}(\hat{\theta})$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbilityEstimate {
    /// Estimated latent ability $\hat{\theta}$.
    pub theta: f64,
    /// Posterior standard deviation (`EAP`) or inverse-information standard error (`MAP`).
    pub standard_error: f64,
    /// Total test Fisher information $\sum_j I_j(\hat{\theta})$ at the estimate.
    pub test_information: f64,
}

/// Returns the `OwnedByteArena` capacity in bytes required by [`score_eap_into`].
#[verified_engine::verified]
pub fn eap_workspace_bytes(num_points: usize) -> usize {
    let q = num_points.max(5);
    2 * padded_slice_bytes::<f64>(q).unwrap_or(0) + 64
}

/// Computes Expected A Posteriori (`EAP`) ability estimate over `OwnedByteArena` with zero heap allocations.
///
/// $$\hat{\theta}_{\text{EAP}} = \frac{\int \theta \, L(\mathbf{u} \mid \theta) \, \phi(\theta) \, d\theta}{\int L(\mathbf{u} \mid \theta) \, \phi(\theta) \, d\theta}$$
///
/// Reference: Bock, R. D., & Mislevy, R. J. (1982), *Adaptive EAP Estimation of Ability in a
/// Microcomputer Environment*, *Applied Psychological Measurement* 6(4), 431–444,
/// DOI: `10.1177/014662168200600405`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Accumulates log-posterior values and subtracts the grid maximum before exponentiation to
/// avoid underflow on long exams, with zero heap allocations inside `OwnedByteArena`.
///
/// # Domain of Validity
/// Requires `items.len() == responses.len()`, `prior_sd > 0`, `theta_min < theta_max`, and `num_points >= 5`.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::psychometrics::{
///     EapConfig, IrtItem, eap_workspace_bytes, score_eap_into,
/// };
/// use oxidizemath::math_memory::OwnedByteArena;
///
/// let items = [IrtItem::three_pl(1.8, -1.0, 0.25).unwrap(), IrtItem::three_pl(1.8, 1.0, 0.25).unwrap()];
/// let cfg = EapConfig::default();
/// let mut arena = OwnedByteArena::with_capacity(eap_workspace_bytes(cfg.num_points));
/// let est = score_eap_into(&items, &[true, false], &cfg, &mut arena).unwrap();
/// assert!(est.theta.is_finite() && est.standard_error > 0.0);
/// ```
#[verified_engine::verified]
pub fn score_eap_into(
    items: &[IrtItem],
    responses: &[bool],
    config: &EapConfig,
    arena: &mut OwnedByteArena,
) -> Result<AbilityEstimate, PsychometricsError> {
    if items.len() != responses.len() {
        return Err(PsychometricsError::DimensionMismatch {
            expected: items.len(),
            actual: responses.len(),
        });
    }
    if !config.prior_mean.is_finite()
        || !config.prior_sd.is_finite()
        || config.prior_sd <= 0.0
        || !config.theta_min.is_finite()
        || !config.theta_max.is_finite()
        || config.theta_min >= config.theta_max
        || config.num_points < 5
    {
        return Err(PsychometricsError::InvalidConfig {
            reason: "invalid EAP quadrature or Gaussian prior configuration",
        });
    }

    let q = config.num_points;
    let mut cursor = arena.cursor();
    let nodes = cursor.alloc_slice::<f64>(q)?;
    let log_post = cursor.alloc_slice::<f64>(q)?;

    let step = (config.theta_max - config.theta_min) / ((q - 1) as f64);
    let inv_var = 1.0 / (config.prior_sd * config.prior_sd);
    let mut max_lp = f64::NEG_INFINITY;

    for i in 0..q {
        let th = config.theta_min + (i as f64) * step;
        nodes[i] = th;
        let diff = th - config.prior_mean;
        let mut lp = -0.5 * diff * diff * inv_var;
        for (item, &correct) in items.iter().zip(responses.iter()) {
            let p = item.probability(th).clamp(1e-12, 1.0 - 1e-12);
            lp += if correct { p.ln() } else { (1.0 - p).ln() };
        }
        log_post[i] = lp;
        if lp > max_lp {
            max_lp = lp;
        }
    }

    let mut w_sum = 0.0_f64;
    let mut mean_num = 0.0;
    for i in 0..q {
        let w = (log_post[i] - max_lp).exp();
        w_sum += w;
        mean_num += w * nodes[i];
    }
    let theta = mean_num / w_sum.max(1e-30);
    let mut var_num = 0.0;
    for i in 0..q {
        let w = (log_post[i] - max_lp).exp();
        let d = nodes[i] - theta;
        var_num += w * d * d;
    }
    let standard_error = (var_num / w_sum.max(1e-30)).sqrt();
    let test_information: f64 = items.iter().map(|it| it.fisher_information(theta)).sum();
    assert!(theta.is_finite() && standard_error.is_finite() && standard_error >= 0.0);
    assert!(test_information.is_finite() && test_information >= 0.0);
    Ok(AbilityEstimate {
        theta,
        standard_error,
        test_information,
    })
}

/// Computes Maximum A Posteriori (`MAP`) ability estimate via damped Newton-Raphson.
///
/// $$\hat{\theta}_{\text{MAP}} = \arg\max_\theta \left[\sum_j \ln P_j(\theta)^{u_j}(1 - P_j(\theta))^{1 - u_j} - \frac{(\theta - \mu_0)^2}{2\sigma_0^2}\right]$$
///
/// Reference: Samejima, F. (1969), DOI: `10.1007/BF03372160`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Uses Fisher-scoring curvature $\sum_j I_j(\theta) + \sigma_0^{-2}$ (strictly positive) with
/// bounded step clamping `[-1.5, 1.5]` and zero heap allocations.
///
/// # Domain of Validity
/// Requires `items.len() == responses.len()`, `prior_sd > 0`, `max_iterations >= 1`, and `tolerance > 0`.
#[verified_engine::verified]
pub fn score_map(
    items: &[IrtItem],
    responses: &[bool],
    config: &MapConfig,
) -> Result<AbilityEstimate, PsychometricsError> {
    if items.len() != responses.len() {
        return Err(PsychometricsError::DimensionMismatch {
            expected: items.len(),
            actual: responses.len(),
        });
    }
    if !config.prior_mean.is_finite()
        || !config.prior_sd.is_finite()
        || config.prior_sd <= 0.0
        || config.max_iterations == 0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.0
    {
        return Err(PsychometricsError::InvalidConfig {
            reason: "invalid MAP scoring configuration",
        });
    }

    let inv_var = 1.0 / (config.prior_sd * config.prior_sd);
    let mut theta = config.prior_mean;
    for _ in 0..config.max_iterations {
        let mut grad = -(theta - config.prior_mean) * inv_var;
        let mut curvature = inv_var;
        for (item, &correct) in items.iter().zip(responses.iter()) {
            let p = item.probability(theta).clamp(1e-12, 1.0 - 1e-12);
            let dp = item.derivative(theta);
            let u = if correct { 1.0 } else { 0.0 };
            grad += (u - p) * dp / (p * (1.0 - p));
            curvature += (dp * dp) / (p * (1.0 - p));
        }
        let step = (grad / curvature).clamp(-1.5, 1.5);
        theta = (theta + step).clamp(-8.0, 8.0);
        if step.abs() <= config.tolerance {
            break;
        }
    }

    let test_information: f64 = items.iter().map(|it| it.fisher_information(theta)).sum();
    let standard_error = 1.0 / (test_information + inv_var).sqrt();
    Ok(AbilityEstimate {
        theta,
        standard_error,
        test_information,
    })
}
