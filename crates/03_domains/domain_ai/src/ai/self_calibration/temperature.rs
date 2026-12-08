// [cite:self_calibration_paper]
use super::types::Response;
use crate::error::AIError;

pub use pure_math::pure_math::statistics::calibration::TemperatureScaler;

/// Fits a supervised post-hoc [`TemperatureScaler`] minimizing held-out binary `log_loss`.
///
/// Unlike [`map_entropy_to_temperature`]—which computes a label-free self-consistency heuristic
/// from clustered response strings—this function requires ground-truth binary `outcomes`.
#[verified_engine::verified]
pub fn fit_binary_temperature_scaling(
    logits: &[f64],
    outcomes: &[bool],
) -> Result<TemperatureScaler, AIError> {
    Ok(TemperatureScaler::fit_binary(logits, outcomes)?)
}

/// Fits a supervised post-hoc [`TemperatureScaler`] minimizing held-out multiclass `log_loss`
/// over row-major `logits_flat` (`targets.len() * num_classes`).
#[verified_engine::verified]
pub fn fit_multiclass_temperature_scaling(
    logits_flat: &[f64],
    num_classes: usize,
    targets: &[usize],
) -> Result<TemperatureScaler, AIError> {
    Ok(TemperatureScaler::fit_multiclass(
        logits_flat,
        num_classes,
        targets,
    )?)
}

/// Calculates the probability-weighted Shannon entropy of the unique answer distribution
/// with zero heap allocations:
/// $$H = -\sum_{a \in \mathcal{A}} p_a \ln p_a, \qquad p_a = \frac{\sum_{y: A(y)=a} P(y)}{\sum_{y} P(y)}$$
#[verified_engine::verified]
pub fn calculate_answer_entropy(responses: &[Response]) -> f64 {
    if responses.is_empty() {
        return 0.0;
    }
    let mut total_prob = 0.0_f64;
    for r in responses {
        if !r.probability.is_finite() || r.probability < 0.0 {
            return 0.0;
        }
        total_prob += r.probability;
    }
    if !total_prob.is_finite() || total_prob <= 0.0 {
        return 0.0;
    }
    let inv_total = 1.0 / total_prob;
    let mut entropy = 0.0_f64;
    for (i, resp) in responses.iter().enumerate() {
        if responses[..i].iter().any(|prev| prev.answer == resp.answer) {
            continue;
        }
        let mut cluster_prob = 0.0_f64;
        for other in &responses[i..] {
            if other.answer == resp.answer {
                cluster_prob += other.probability;
            }
        }
        let p_a = cluster_prob * inv_total;
        if p_a > 0.0 {
            entropy -= p_a * p_a.ln();
        }
    }
    entropy.max(0.0)
}

/// Maps entropy to a temperature value.
///
/// # Arguments
///
/// * `entropy` - The entropy value.
///
/// # Returns
///
/// The temperature value.
#[verified_engine::verified]
pub fn map_entropy_to_temperature(entropy: f64) -> f64 {
    1.0 + 0.5 * entropy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::self_calibration::types::Response;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    #[verified_engine::verified]
    fn test_calculate_answer_entropy_probability_weighted_and_zero_alloc() {
        let mut responses = vec![
            Response {
                text: "A".to_string(),
                probability: 0.7,
                answer: "A".to_string(),
            },
            Response {
                text: "A".to_string(),
                probability: 0.1,
                answer: "A".to_string(),
            },
            Response {
                text: "B".to_string(),
                probability: 0.1,
                answer: "B".to_string(),
            },
            Response {
                text: "C".to_string(),
                probability: 0.1,
                answer: "C".to_string(),
            },
        ];
        let expected = -(0.8_f64 * 0.8_f64.ln() + 2.0 * 0.1_f64 * 0.1_f64.ln());
        let _guard = crate::VERIFIED_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (entropy, metrics) =
            VerifiedEngine::run_verified(|| calculate_answer_entropy(&responses));
        assert_eq!(metrics.heap_allocations, 0);
        assert!((entropy - expected).abs() < 1e-12);

        // Appending zero-probability responses must leave entropy unchanged.
        responses.push(Response {
            text: "D".to_string(),
            probability: 0.0,
            answer: "D".to_string(),
        });
        let (entropy_with_zero, metrics2) =
            VerifiedEngine::run_verified(|| calculate_answer_entropy(&responses));
        assert_eq!(metrics2.heap_allocations, 0);
        assert!((entropy_with_zero - entropy).abs() < 1e-12);
    }
}
