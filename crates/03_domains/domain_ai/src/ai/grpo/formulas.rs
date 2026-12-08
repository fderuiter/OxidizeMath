use crate::error::AIError;
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;

const EPSILON_NORM: f64 = 1e-8;
const LOG_RATIO_CLAMP: f64 = 50.0;

// Re-export moved functions to maintain backward compatibility
pub use super::metrics::pairwise_distance_bleu;
pub use super::rewards::{binary_reward, composite_reward, repetition_penalty, uncertainty_reward};

/// Computes sample mean and sample standard deviation (with Bessel's correction $N - 1$)
/// directly over a borrowed slice without heap allocations.
///
/// Returns `(0.0, 0.0)` for an empty slice and `(rewards[0], 0.0)` for a single-element slice.
#[inline]
fn compute_slice_mean_and_std_dev(rewards: &[f64]) -> (f64, f64) {
    let n = rewards.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let sum: f64 = rewards.iter().sum();
    let mean = sum / (n as f64);
    if n == 1 {
        return (mean, 0.0);
    }
    let var = rewards
        .iter()
        .map(|&r| {
            let diff = r - mean;
            diff * diff
        })
        .sum::<f64>()
        / ((n - 1) as f64);
    let std_dev = var.max(0.0).sqrt();
    (mean, std_dev)
}

/// Calculates the response-level advantage using z-score normalization.
///
/// # Arguments
///
/// * `rewards` - A slice of scalar rewards for a group of responses.
/// * `reward_i` - The specific reward for which to calculate the advantage.
///
/// # Returns
///
/// The response-level advantage for `reward_i`.
#[verified_engine::verified]
pub fn response_level_advantage(rewards: &[f64], reward_i: f64) -> f64 {
    if rewards.is_empty() {
        return 0.0;
    }
    let (mean, std_dev) = compute_slice_mean_and_std_dev(rewards);
    (reward_i - mean) / (std_dev + EPSILON_NORM)
}

/// Normalizes a full group of rewards in one pass into a pre-allocated output slice without heap allocations.
///
/// This evaluates sample mean and standard deviation once for all responses in $O(G)$ time.
///
/// # Arguments
///
/// * `rewards` - A slice of scalar rewards for a group of responses.
/// * `out` - A mutable destination slice to receive the computed advantages.
#[verified_engine::verified]
pub fn normalize_group_advantages(rewards: &[f64], out: &mut [f64]) {
    if rewards.is_empty() {
        for a in out.iter_mut() {
            *a = 0.0;
        }
        return;
    }
    let (mean, std_dev) = compute_slice_mean_and_std_dev(rewards);
    let denom = std_dev + EPSILON_NORM;
    let n = rewards.len().min(out.len());
    for (r, a) in rewards[..n].iter().zip(out[..n].iter_mut()) {
        *a = (*r - mean) / denom;
    }
    for a in out[n..].iter_mut() {
        *a = 0.0;
    }
}

/// Normalizes a full group of rewards in one pass, returning a vector of advantages.
///
/// This evaluates sample mean and standard deviation once for all responses in $O(G)$ time.
///
/// # Arguments
///
/// * `rewards` - A slice of scalar rewards for a group of responses.
///
/// # Returns
///
/// A `Vec<f64>` containing response-level advantages for the group.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn batch_response_level_advantages(rewards: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rewards.len()];
    normalize_group_advantages(rewards, &mut out);
    out
}

/// Convenience alias for [`batch_response_level_advantages`].
///
/// # Arguments
///
/// * `rewards` - A slice of scalar rewards for a group of responses.
///
/// # Returns
///
/// A `Vec<f64>` containing response-level advantages for the group.
#[verified_engine::verified]
pub fn batch_group_advantages(rewards: &[f64]) -> Vec<f64> {
    batch_response_level_advantages(rewards)
}

/// Unbiased, non-negative KL divergence estimator from DeepSeekMath (Shao et al., 2024, Eq. 4):
///
/// $$D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1 = e^{\Delta} - \Delta - 1 \ge 0, \quad \Delta = \log \pi_{\text{ref}} - \log \pi_\theta$$
#[must_use]
#[verified_engine::verified]
pub fn unbiased_kl_divergence(log_pi_theta: f64, log_pi_ref: f64) -> f64 {
    if !log_pi_theta.is_finite() || !log_pi_ref.is_finite() {
        return 0.0;
    }
    let delta = (log_pi_ref - log_pi_theta).clamp(-LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);
    (delta.exp_m1() - delta).max(0.0)
}

/// Fallible log-space clipped surrogate objective for GRPO (Shao et al., 2024).
///
/// Computes policy ratios directly in log space as $r_i = \exp(\log \pi_\theta(o_i) - \log \pi_{\theta_{\text{old}}}(o_i))$
/// to prevent probability underflow, rejects empty or mismatched slices, and adds the mean
/// unbiased KL penalty $\beta \cdot \frac{1}{G}\sum_i D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$
/// when `log_pi_refs` is supplied (or `beta * fallback_kl` otherwise).
#[verified_engine::verified]
pub fn try_clipped_surrogate_objective_log_probs(
    log_pi_thetas: &[f64],
    log_pi_theta_olds: &[f64],
    advantages: &[f64],
    epsilon: f64,
    beta: f64,
    log_pi_refs: Option<&[f64]>,
    fallback_kl: f64,
) -> Result<f64, AIError> {
    let n = log_pi_thetas.len();
    if n == 0 {
        return Err(AIError::NumericalInvalid(
            "GRPO surrogate objective requires at least one trajectory",
        ));
    }
    if log_pi_theta_olds.len() != n {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(n),
            actual: Dimension(log_pi_theta_olds.len()),
        }
        .into());
    }
    if advantages.len() != n {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(n),
            actual: Dimension(advantages.len()),
        }
        .into());
    }
    if let Some(refs) = log_pi_refs
        && refs.len() != n
    {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(n),
            actual: Dimension(refs.len()),
        }
        .into());
    }
    if !(epsilon.is_finite() && epsilon >= 0.0 && beta.is_finite() && beta >= 0.0) {
        return Err(AIError::NumericalInvalid(
            "GRPO epsilon and beta must be finite and non-negative",
        ));
    }
    let mut sum = 0.0;
    for ((&lp_new, &lp_old), &adv) in log_pi_thetas
        .iter()
        .zip(log_pi_theta_olds.iter())
        .zip(advantages.iter())
    {
        if !lp_new.is_finite() || !lp_old.is_finite() || !adv.is_finite() {
            return Err(AIError::NumericalInvalid(
                "GRPO log-probabilities and advantages must be finite",
            ));
        }
        let r_t = (lp_new - lp_old)
            .clamp(-LOG_RATIO_CLAMP, LOG_RATIO_CLAMP)
            .exp();
        let clipped = r_t.clamp(1.0 - epsilon, 1.0 + epsilon);
        sum += (r_t * adv).min(clipped * adv);
    }
    let kl = if let Some(refs) = log_pi_refs {
        let mut kl_sum = 0.0;
        for (&lp_new, &lp_ref) in log_pi_thetas.iter().zip(refs.iter()) {
            if !lp_ref.is_finite() {
                return Err(AIError::NumericalInvalid(
                    "GRPO reference log-probabilities must be finite",
                ));
            }
            kl_sum += unbiased_kl_divergence(lp_new, lp_ref);
        }
        kl_sum / (n as f64)
    } else if fallback_kl.is_finite() {
        fallback_kl
    } else {
        return Err(AIError::NumericalInvalid("GRPO KL term must be finite"));
    };
    Ok(-(sum / (n as f64)) + beta * kl)
}

/// Fallible probability-space clipped surrogate objective that validates slice lengths and
/// computes policy ratios in log space to avoid ratio underflow.
#[verified_engine::verified]
pub fn try_clipped_surrogate_objective(
    pi_thetas: &[f64],
    pi_theta_olds: &[f64],
    advantages: &[f64],
    epsilon: f64,
    beta: f64,
    kl_divergence: f64,
) -> Result<f64, AIError> {
    let n = pi_thetas.len();
    if n == 0 {
        return Err(AIError::NumericalInvalid(
            "GRPO surrogate objective requires at least one trajectory",
        ));
    }
    if pi_theta_olds.len() != n {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(n),
            actual: Dimension(pi_theta_olds.len()),
        }
        .into());
    }
    if advantages.len() != n {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(n),
            actual: Dimension(advantages.len()),
        }
        .into());
    }
    if !(epsilon.is_finite() && epsilon >= 0.0 && beta.is_finite() && kl_divergence.is_finite()) {
        return Err(AIError::NumericalInvalid(
            "GRPO surrogate parameters must be finite",
        ));
    }
    let mut sum = 0.0;
    for ((&p_new, &p_old), &adv) in pi_thetas
        .iter()
        .zip(pi_theta_olds.iter())
        .zip(advantages.iter())
    {
        if !p_new.is_finite()
            || p_new < 0.0
            || !p_old.is_finite()
            || p_old <= 0.0
            || !adv.is_finite()
        {
            return Err(AIError::NumericalInvalid(
                "GRPO probabilities must be finite with pi_theta_old > 0",
            ));
        }
        let r_t = if p_new == 0.0 {
            0.0
        } else {
            (p_new.ln() - p_old.ln())
                .clamp(-LOG_RATIO_CLAMP, LOG_RATIO_CLAMP)
                .exp()
        };
        let clipped = r_t.clamp(1.0 - epsilon, 1.0 + epsilon);
        sum += (r_t * adv).min(clipped * adv);
    }
    Ok(-(sum / (n as f64)) + beta * kl_divergence)
}

/// The clipped surrogate objective for the policy update in GRPO.
///
/// Prefer [`try_clipped_surrogate_objective_log_probs`] for log-space trajectories and explicit
/// validation. Returns `0.0` instead of `NaN` when slices are empty or mismatched.
#[verified_engine::verified]
pub fn clipped_surrogate_objective(
    pi_thetas: &[f64],
    pi_theta_olds: &[f64],
    advantages: &[f64],
    epsilon: f64,
    beta: f64,
    kl_divergence: f64,
) -> f64 {
    try_clipped_surrogate_objective(
        pi_thetas,
        pi_theta_olds,
        advantages,
        epsilon,
        beta,
        kl_divergence,
    )
    .unwrap_or(0.0)
}

/// The Solver's empirical accuracy for a question x.
///
/// # Arguments
///
/// * `responses` - A slice of response strings.
/// * `pseudo_label` - The label considered correct (the consensus).
///
/// # Returns
///
/// The proportion of responses that match the pseudo-label.
#[verified_engine::verified]
pub fn solver_empirical_accuracy(responses: &[String], pseudo_label: &str) -> f64 {
    let m = responses.len() as f64;
    if m == 0.0 {
        return 0.0;
    }
    let correct_count = responses.iter().filter(|&y| y == pseudo_label).count() as f64;
    correct_count / m
}

/// Lower bound on the KL divergence.
///
/// # Arguments
///
/// * `p` - The probability.
/// * `beta` - A scaling parameter.
///
/// # Returns
///
/// The lower bound on the KL divergence.
#[verified_engine::verified]
pub fn kl_divergence_lower_bound(p: f64, beta: f64) -> f64 {
    if beta == 0.0 {
        return f64::INFINITY;
    }
    p * (1.0 - p) / (2.0 * beta.powi(2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    #[verified_engine::verified]
    fn test_log_space_surrogate_and_unbiased_kl_properties() {
        // Unbiased KL is 0 when policies match and strictly positive otherwise.
        assert_relative_eq!(unbiased_kl_divergence(-500.0, -500.0), 0.0, epsilon = 1e-12);
        let kl_pos = unbiased_kl_divergence(-500.0, -499.5);
        let kl_neg = unbiased_kl_divergence(-499.5, -500.0);
        assert!(kl_pos > 0.0 && kl_pos.is_finite());
        assert!(kl_neg > 0.0 && kl_neg.is_finite());

        // Deep log-probabilities (-1000.0) would underflow to 0.0/0.0 = NaN in linear probability space,
        // but stay exact and finite in log space.
        let lp_new = [-1000.0, -1000.5];
        let lp_old = [-1000.2, -1000.5];
        let lp_ref = [-1000.1, -1000.4];
        let adv = [1.0, -1.0];
        let obj = try_clipped_surrogate_objective_log_probs(
            &lp_new,
            &lp_old,
            &adv,
            0.2,
            0.04,
            Some(&lp_ref),
            0.0,
        )
        .expect("log-space surrogate must succeed");
        assert!(obj.is_finite());

        // Mismatched or empty slices are rejected.
        assert!(
            try_clipped_surrogate_objective_log_probs(&[], &[], &[], 0.2, 0.04, None, 0.0).is_err()
        );
        assert!(
            try_clipped_surrogate_objective_log_probs(
                &lp_new,
                &[-1000.0],
                &adv,
                0.2,
                0.04,
                None,
                0.0
            )
            .is_err()
        );
        assert!(
            try_clipped_surrogate_objective(&[0.5, 0.5], &[0.5], &adv, 0.2, 0.04, 0.0).is_err()
        );
    }
}
