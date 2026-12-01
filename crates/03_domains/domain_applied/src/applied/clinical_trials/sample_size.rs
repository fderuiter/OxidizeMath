use super::types::ClinicalTrialError;
use statrs::distribution::{ContinuousCDF, Normal};

#[verified_engine::verified]
fn checked_per_group_sample_size(n: f64) -> Result<usize, ClinicalTrialError> {
    const MAX_PER_GROUP: usize = usize::MAX / 2;
    if !n.is_finite() || n < 0.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Calculated sample size must be finite and non-negative".to_string(),
        ));
    }
    let ceiled = n.ceil();
    // On 64-bit targets `(usize::MAX / 2) as f64` rounds upward to 2^63; follow the float
    // upper-bound guard with `checked_mul(2)` on `usize` to reject 2^63 as well.
    if !ceiled.is_finite() || ceiled > (MAX_PER_GROUP as f64) {
        return Err(ClinicalTrialError::InvalidData(
            "Calculated sample size exceeds maximum representable two-arm trial size".to_string(),
        ));
    }
    let usize_n = ceiled as usize;
    if usize_n.checked_mul(2).is_none() {
        return Err(ClinicalTrialError::InvalidData(
            "Calculated sample size exceeds maximum representable two-arm trial size".to_string(),
        ));
    }
    debug_assert!(usize_n <= MAX_PER_GROUP);
    Ok(usize_n)
}

/// Calculates the required sample size per group for a two-sample t-test (comparing means).
/// Based on the formula: n = 2 * sigma^2 * (Z_{1-alpha/2} + Z_{power})^2 / delta^2
///
/// # Arguments
/// * `alpha` - Type I error rate (e.g., 0.05).
/// * `power` - Statistical power (1 - beta) (e.g., 0.80 or 0.90).
/// * `delta` - The minimum difference the researchers hope to see (Effect Size).
/// * `sigma` - Standard deviation in the population.
///
/// Returns the number of patients required *per group*.
#[verified_engine::verified]
pub fn calculate_sample_size_means(
    alpha: f64,
    power: f64,
    delta: f64,
    sigma: f64,
) -> Result<usize, ClinicalTrialError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Alpha must be between 0 and 1".to_string(),
        ));
    }
    if !power.is_finite() || power <= 0.0 || power >= 1.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Power must be between 0 and 1".to_string(),
        ));
    }
    if !delta.is_finite() || delta <= 0.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Effect size (delta) must be positive and finite".to_string(),
        ));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Standard deviation (sigma) must be positive and finite".to_string(),
        ));
    }

    let normal =
        Normal::new(0.0, 1.0).map_err(|e| ClinicalTrialError::StatisticalError(e.to_string()))?;

    // Z value for alpha (two-tailed)
    let z_alpha = normal.inverse_cdf(1.0 - alpha / 2.0);

    // Z value for beta (one-tailed for power)
    // Power = 1 - beta. We need Z_{1-beta} which is inverse_cdf(power)
    let z_beta = normal.inverse_cdf(power);

    let z_term = (z_alpha + z_beta).powi(2);
    let numerator = 2.0 * sigma.powi(2) * z_term;
    let denominator = delta.powi(2);
    let n = if numerator.is_finite() && denominator.is_finite() && denominator > 0.0 {
        numerator / denominator
    } else {
        2.0 * (sigma / delta).powi(2) * z_term
    };

    checked_per_group_sample_size(n)
}

/// Calculates the required sample size per group for comparing two proportions (Chi-square/Z-test).
/// Based on the formula: n = (p1(1-p1) + p2(1-p2)) * (Z_{1-alpha/2} + Z_{power})^2 / (p1 - p2)^2
///
/// # Arguments
/// * `alpha` - Type I error rate.
/// * `power` - Statistical power.
/// * `p1` - Expected proportion in group 1 (e.g., control).
/// * `p2` - Expected proportion in group 2 (e.g., treatment).
#[verified_engine::verified]
pub fn calculate_sample_size_proportions(
    alpha: f64,
    power: f64,
    p1: f64,
    p2: f64,
) -> Result<usize, ClinicalTrialError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Alpha must be between 0 and 1".to_string(),
        ));
    }
    if !power.is_finite() || power <= 0.0 || power >= 1.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Power must be between 0 and 1".to_string(),
        ));
    }
    if !p1.is_finite()
        || !p2.is_finite()
        || !(0.0..=1.0).contains(&p1)
        || !(0.0..=1.0).contains(&p2)
    {
        return Err(ClinicalTrialError::InvalidData(
            "Proportions must be between 0 and 1".to_string(),
        ));
    }
    if (p1 - p2).abs() < math_commons::registry::TOLERANCE_STANDARD {
        return Err(ClinicalTrialError::InvalidData(
            "Proportions cannot be equal".to_string(),
        ));
    }

    let normal =
        Normal::new(0.0, 1.0).map_err(|e| ClinicalTrialError::StatisticalError(e.to_string()))?;

    let z_alpha = normal.inverse_cdf(1.0 - alpha / 2.0);
    let z_beta = normal.inverse_cdf(power);

    let variance_term = p1 * (1.0 - p1) + p2 * (1.0 - p2);
    let z_term = (z_alpha + z_beta).powi(2);
    let effect_sq = (p1 - p2).powi(2);

    let n = (variance_term * z_term) / effect_sq;
    checked_per_group_sample_size(n)
}

/// Calculates the achieved two-sided statistical power for a two-sample t-test (comparing means)
/// at a given per-group sample size `n_per_group`.
#[verified_engine::verified]
pub fn calculate_power_means(
    alpha: f64,
    n_per_group: usize,
    delta: f64,
    sigma: f64,
) -> Result<f64, ClinicalTrialError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Alpha must be between 0 and 1".to_string(),
        ));
    }
    if n_per_group == 0 {
        return Err(ClinicalTrialError::InvalidData(
            "Sample size per group must be positive".to_string(),
        ));
    }
    if !delta.is_finite() || delta == 0.0 || !sigma.is_finite() || sigma <= 0.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Effect size must be non-zero finite and sigma must be positive finite".to_string(),
        ));
    }
    let normal =
        Normal::new(0.0, 1.0).map_err(|e| ClinicalTrialError::StatisticalError(e.to_string()))?;
    let z_alpha = normal.inverse_cdf(1.0 - alpha / 2.0);
    let noncentrality = delta.abs() * (n_per_group as f64 / (2.0 * sigma * sigma)).sqrt();
    let power = normal.cdf(noncentrality - z_alpha) + normal.cdf(-noncentrality - z_alpha);
    Ok(power.clamp(0.0, 1.0))
}

/// Calculates the achieved two-sided statistical power for comparing two proportions
/// at a given per-group sample size `n_per_group`.
#[verified_engine::verified]
pub fn calculate_power_proportions(
    alpha: f64,
    n_per_group: usize,
    p1: f64,
    p2: f64,
) -> Result<f64, ClinicalTrialError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Alpha must be between 0 and 1".to_string(),
        ));
    }
    if n_per_group == 0 {
        return Err(ClinicalTrialError::InvalidData(
            "Sample size per group must be positive".to_string(),
        ));
    }
    if !p1.is_finite()
        || !p2.is_finite()
        || !(0.0..=1.0).contains(&p1)
        || !(0.0..=1.0).contains(&p2)
    {
        return Err(ClinicalTrialError::InvalidData(
            "Proportions must be between 0 and 1".to_string(),
        ));
    }
    let variance_term = p1 * (1.0 - p1) + p2 * (1.0 - p2);
    if (p1 - p2).abs() < math_commons::registry::TOLERANCE_STANDARD || variance_term <= 0.0 {
        return Err(ClinicalTrialError::InvalidData(
            "Proportions must differ and have positive variance".to_string(),
        ));
    }
    let normal =
        Normal::new(0.0, 1.0).map_err(|e| ClinicalTrialError::StatisticalError(e.to_string()))?;
    let z_alpha = normal.inverse_cdf(1.0 - alpha / 2.0);
    let noncentrality = (p1 - p2).abs() * ((n_per_group as f64) / variance_term).sqrt();
    let power = normal.cdf(noncentrality - z_alpha) + normal.cdf(-noncentrality - z_alpha);
    Ok(power.clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::checked_per_group_sample_size;

    #[test]
    fn test_checked_per_group_sample_size_exact_usize_half_max_boundaries() {
        assert!(checked_per_group_sample_size(f64::NAN).is_err());
        assert!(checked_per_group_sample_size(f64::INFINITY).is_err());
        assert!(checked_per_group_sample_size(f64::NEG_INFINITY).is_err());
        assert!(checked_per_group_sample_size(-0.1).is_err());

        let half_max_f64 = (usize::MAX / 2) as f64;
        #[cfg(target_pointer_width = "64")]
        {
            // On 64-bit, `(usize::MAX / 2) as f64` rounds upward to 2^63, which must be rejected.
            assert!(checked_per_group_sample_size(half_max_f64).is_err());
            let prev = f64::from_bits(half_max_f64.to_bits() - 1);
            let ok_n = checked_per_group_sample_size(prev).unwrap();
            assert!(ok_n.checked_mul(2).is_some());
        }
        #[cfg(target_pointer_width = "32")]
        {
            // On 32-bit (`wasm32`), `(usize::MAX / 2) as f64` is exact (2^31 - 1).
            let ok_n = checked_per_group_sample_size(half_max_f64).unwrap();
            assert_eq!(ok_n, usize::MAX / 2);
            assert!(ok_n.checked_mul(2).is_some());
            assert!(checked_per_group_sample_size(half_max_f64 + 1.0).is_err());
        }
    }
}
