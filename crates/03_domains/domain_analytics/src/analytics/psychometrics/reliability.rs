//! Classical and factor-analytic test reliability: Cronbach's $\alpha$ and McDonald's $\omega$.

use crate::error::PsychometricsError;

/// Computes Cronbach's $\alpha$ internal consistency reliability from a row-major examinee-by-item matrix.
///
/// $$\alpha = \frac{k}{k - 1}\left(1 - \frac{\sum_{j=1}^k s_j^2}{s_{\text{total}}^2}\right)$$
///
/// Reference: Cronbach, L. J. (1951), *Coefficient Alpha and the Internal Structure of Tests*,
/// *Psychometrika* 16(3), 297–334, DOI: `10.1007/BF02310555`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Uses two-pass sample variance accumulation with zero heap allocations.
///
/// # Domain of Validity
/// Requires $n \ge 2$ examinees, $k \ge 2$ items, `scores.len() == n * k`, finite entries,
/// and strictly positive total-score variance.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::psychometrics::cronbach_alpha;
///
/// // 4 examinees x 3 items
/// let scores = [
///     1.0, 1.0, 1.0,
///     2.0, 2.0, 2.0,
///     3.0, 3.0, 3.0,
///     4.0, 4.0, 4.0,
/// ];
/// let alpha = cronbach_alpha(&scores, 4, 3).unwrap();
/// assert!((alpha - 1.0).abs() < 1e-12);
/// ```
#[verified_engine::verified]
pub fn cronbach_alpha(
    scores: &[f64],
    num_examinees: usize,
    num_items: usize,
) -> Result<f64, PsychometricsError> {
    if num_examinees < 2 || num_items < 2 {
        return Err(PsychometricsError::InsufficientData {
            reason: "Cronbach's alpha requires at least 2 examinees and 2 items",
        });
    }
    if scores.len() != num_examinees * num_items {
        return Err(PsychometricsError::DimensionMismatch {
            expected: num_examinees * num_items,
            actual: scores.len(),
        });
    }
    for &v in scores {
        if !v.is_finite() {
            return Err(PsychometricsError::InvalidItemParameter {
                name: "score",
                value: v,
            });
        }
    }

    let n = num_examinees as f64;
    let denom = (num_examinees - 1) as f64;
    let mut sum_item_vars = 0.0;
    for j in 0..num_items {
        let mut mean = 0.0;
        for i in 0..num_examinees {
            mean += scores[math_scalars::flatten_2d_index(j, i, num_items)];
        }
        mean /= n;
        let mut ss = 0.0;
        for i in 0..num_examinees {
            let d = scores[math_scalars::flatten_2d_index(j, i, num_items)] - mean;
            ss += d * d;
        }
        sum_item_vars += ss / denom;
    }

    let mut total_mean = 0.0;
    for i in 0..num_examinees {
        let row = &scores[i * num_items..(i + 1) * num_items];
        total_mean += row.iter().sum::<f64>();
    }
    total_mean /= n;
    let mut total_ss = 0.0;
    for i in 0..num_examinees {
        let row_sum: f64 = scores[i * num_items..(i + 1) * num_items].iter().sum();
        let d = row_sum - total_mean;
        total_ss += d * d;
    }
    let total_var = total_ss / denom;
    if total_var <= 1e-15 {
        return Err(PsychometricsError::InsufficientData {
            reason: "total score variance must be strictly positive",
        });
    }
    let k = num_items as f64;
    Ok((k / (k - 1.0)) * (1.0 - sum_item_vars / total_var))
}

/// Computes McDonald's $\omega_{\text{total}}$ composite reliability from unidimensional factor
/// loadings $\boldsymbol{\lambda}$ and unique error variances $\boldsymbol{\psi}$.
///
/// $$\omega = \frac{\left(\sum_{j=1}^k \lambda_j\right)^2}{\left(\sum_{j=1}^k \lambda_j\right)^2 + \sum_{j=1}^k \psi_j}$$
///
/// Reference: McDonald, R. P. (1999), *Test Theory: A Unified Treatment*,
/// DOI: `10.4324/9781410601087`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Direct ratio of non-negative finite sums with zero heap allocations.
///
/// # Domain of Validity
/// Requires matching non-empty slices, finite loadings, non-negative error variances $\psi_j \ge 0$,
/// and positive total variance denominator.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::psychometrics::mcdonald_omega;
///
/// let omega = mcdonald_omega(&[0.8, 0.75, 0.85, 0.7], &[0.36, 0.4375, 0.2775, 0.51]).unwrap();
/// assert!(omega > 0.85 && omega < 1.0);
/// ```
#[verified_engine::verified]
pub fn mcdonald_omega(
    loadings: &[f64],
    error_variances: &[f64],
) -> Result<f64, PsychometricsError> {
    if loadings.is_empty() {
        return Err(PsychometricsError::InsufficientData {
            reason: "McDonald's omega requires at least 1 item",
        });
    }
    if loadings.len() != error_variances.len() {
        return Err(PsychometricsError::DimensionMismatch {
            expected: loadings.len(),
            actual: error_variances.len(),
        });
    }
    let mut sum_lambda = 0.0;
    let mut sum_psi = 0.0;
    for (&l, &psi) in loadings.iter().zip(error_variances.iter()) {
        if !l.is_finite() {
            return Err(PsychometricsError::InvalidItemParameter {
                name: "loading",
                value: l,
            });
        }
        if !psi.is_finite() || psi < 0.0 {
            return Err(PsychometricsError::InvalidItemParameter {
                name: "error_variance",
                value: psi,
            });
        }
        sum_lambda += l;
        sum_psi += psi;
    }
    let true_var = sum_lambda * sum_lambda;
    let denom = true_var + sum_psi;
    if denom <= 1e-15 {
        return Err(PsychometricsError::InsufficientData {
            reason: "composite variance denominator must be strictly positive",
        });
    }
    Ok(true_var / denom)
}
