use super::scoring::{SelfCalibrationWorkspace, calculate_soft_self_consistency_scores_into};
use super::temperature::{calculate_answer_entropy, map_entropy_to_temperature};
use super::types::Response;
use crate::error::AIError;
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;

const SIMPLEX_SUM_TOLERANCE: f64 = 1e-6;

/// Computes the Equation (4) temperature-scaled target distribution
/// $P(y_i) = \frac{\exp((S(y_i) - \max S) / \tau)}{\sum_j \exp((S(y_j) - \max S) / \tau)}$
/// into `ws.target_dist()[..responses.len()]` with zero heap allocations.
///
/// # Errors
/// Returns [`AIError`] when `ws.capacity() < responses.len()` or temperature/exponentials are invalid.
#[verified_engine::verified]
pub fn calculate_target_distribution_into(
    responses: &[Response],
    ws: &mut SelfCalibrationWorkspace,
) -> Result<usize, AIError> {
    let n = responses.len();
    if n > ws.capacity() {
        return Err(AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(ws.capacity()),
            actual: Dimension(n),
        }));
    }
    let entropy = calculate_answer_entropy(responses);
    let temperature = map_entropy_to_temperature(entropy);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(AIError::NumericalInvalid(
            "KL divergence temperature must be finite and positive",
        ));
    }
    let (scores_buf, target_buf) = ws.split_buffers_mut();
    let scores = &mut scores_buf[..n];
    let target = &mut target_buf[..n];
    calculate_soft_self_consistency_scores_into(responses, scores)?;
    if n == 0 {
        return Ok(0);
    }
    let mut max_score = f64::NEG_INFINITY;
    let mut max_idx = 0usize;
    for (i, &score) in scores.iter().enumerate() {
        if score > max_score {
            max_score = score;
            max_idx = i;
        }
    }
    if temperature < math_commons::registry::TOLERANCE_STANDARD {
        target.fill(0.0);
        target[max_idx] = 1.0;
        return Ok(n);
    }
    let inv_temp = 1.0 / temperature;
    let mut sum_exps = 0.0_f64;
    for (dst, &s) in target.iter_mut().zip(scores.iter()) {
        let e = ((s - max_score) * inv_temp).exp();
        *dst = e;
        sum_exps += e;
    }
    if !sum_exps.is_finite() || sum_exps <= 0.0 {
        return Err(AIError::NumericalInvalid(
            "KL divergence response probabilities must have positive sum",
        ));
    }
    let inv_sum = 1.0 / sum_exps;
    for dst in target.iter_mut() {
        *dst *= inv_sum;
    }
    Ok(n)
}

fn validate_kl_inputs(responses: &[Response], predicted_dist: &[f64]) -> Result<(), AIError> {
    if responses.len() != predicted_dist.len() {
        return Err(AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(predicted_dist.len()),
            actual: Dimension(responses.len()),
        }));
    }
    if responses.is_empty() {
        return Err(AIError::NumericalInvalid(
            "KL divergence requires non-empty distributions",
        ));
    }
    let mut response_mass = 0.0_f64;
    for r in responses {
        if !r.probability.is_finite() || r.probability < 0.0 {
            return Err(AIError::NumericalInvalid(
                "KL divergence inputs must be finite and non-negative",
            ));
        }
        response_mass += r.probability;
    }
    if !response_mass.is_finite() || response_mass <= 0.0 {
        return Err(AIError::NumericalInvalid(
            "KL divergence response probabilities must have positive sum",
        ));
    }

    let mut sum_q = 0.0_f64;
    for &q in predicted_dist {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(AIError::NumericalInvalid(
                "KL divergence inputs must be finite and non-negative",
            ));
        }
        sum_q += q;
    }
    if !sum_q.is_finite() || (sum_q - 1.0).abs() > SIMPLEX_SUM_TOLERANCE {
        return Err(AIError::NumericalInvalid(
            "KL divergence predicted distribution must sum to 1.0",
        ));
    }
    Ok(())
}

/// Calculates the KL divergence loss $D_{\mathrm{KL}}(Q \parallel P) = \sum_i Q_i \ln(Q_i / P_i)$
/// against the Equation (4) raw-score softmax target $P$ using `ws` with zero heap allocations.
///
/// # Errors
/// Returns [`AIError`] on dimension mismatch, invalid probability distributions, or insufficient `ws.capacity()`.
#[verified_engine::verified]
pub fn calculate_kl_divergence_loss_into(
    responses: &[Response],
    predicted_dist: &[f64],
    ws: &mut SelfCalibrationWorkspace,
) -> Result<f64, AIError> {
    validate_kl_inputs(responses, predicted_dist)?;
    let n = calculate_target_distribution_into(responses, ws)?;
    let target_dist = &ws.target_dist()[..n];
    let mut kl_divergence = 0.0_f64;
    for (&q, &p) in predicted_dist.iter().zip(target_dist.iter()) {
        if q > 0.0 {
            let p_safe = p.max(f64::MIN_POSITIVE);
            kl_divergence += q * (q / p_safe).ln();
        }
    }
    Ok(kl_divergence.max(0.0))
}

/// Calculates the KL divergence loss $D_{\mathrm{KL}}(Q \parallel P) = \sum_i Q_i \ln(Q_i / P_i)$
/// between the predicted simplex distribution $Q$ and the Equation (4) self-consistency target $P$.
pub fn calculate_kl_divergence_loss(
    responses: &[Response],
    predicted_dist: &[f64],
) -> Result<f64, AIError> {
    let mut ws = SelfCalibrationWorkspace::new(responses.len().max(1));
    calculate_kl_divergence_loss_into(responses, predicted_dist, &mut ws)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::self_calibration::types::Response;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    #[verified_engine::verified]
    fn test_kl_divergence_calculation_matches_equation_4_and_zero_alloc() -> Result<(), AIError> {
        let responses = vec![
            Response {
                text: "A".to_string(),
                probability: 0.85,
                answer: "A".to_string(),
            },
            Response {
                text: "B".to_string(),
                probability: 0.15,
                answer: "B".to_string(),
            },
        ];
        // S = [0.85, 0.15], H = -(0.85 ln 0.85 + 0.15 ln 0.15), tau = 1 + 0.5 H
        let h = -(0.85_f64 * 0.85_f64.ln() + 0.15_f64 * 0.15_f64.ln());
        let tau = 1.0 + 0.5 * h;
        let e0 = 1.0_f64;
        let e1 = ((0.15_f64 - 0.85_f64) / tau).exp();
        let p0 = e0 / (e0 + e1);
        let p1 = e1 / (e0 + e1);
        let predicted_dist_q = [0.65_f64, 0.35_f64];
        let expected_kl = predicted_dist_q[0] * (predicted_dist_q[0] / p0).ln()
            + predicted_dist_q[1] * (predicted_dist_q[1] / p1).ln();

        let loss = calculate_kl_divergence_loss(&responses, &predicted_dist_q)?;
        assert!((loss - expected_kl).abs() < 1e-12);

        let mut ws = SelfCalibrationWorkspace::new(4);
        let _guard = crate::VERIFIED_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (ws_loss, metrics) = VerifiedEngine::run_verified(|| {
            calculate_kl_divergence_loss_into(&responses, &predicted_dist_q, &mut ws)
        });
        assert_eq!(metrics.heap_allocations, 0);
        assert!((ws_loss? - expected_kl).abs() < 1e-12);
        Ok(())
    }

    #[test]
    #[verified_engine::verified]
    fn test_kl_divergence_rejects_invalid_simplex_and_preserves_raw_score_softmax() {
        let valid_responses = vec![
            Response {
                text: "correct".to_string(),
                probability: 0.9,
                answer: "42".to_string(),
            },
            Response {
                text: "zero-prob".to_string(),
                probability: 0.0,
                answer: "wrong".to_string(),
            },
        ];

        // With H = 0 -> tau = 1.0 and S = [1.0, 0.0], Equation (4) gives P = [1/(1+e^-1), e^-1/(1+e^-1)].
        let mut ws = SelfCalibrationWorkspace::new(2);
        let n =
            calculate_target_distribution_into(&valid_responses, &mut ws).expect("valid target");
        let target = &ws.target_dist()[..n];
        let expected_p1 = (-1.0_f64).exp() / (1.0 + (-1.0_f64).exp());
        assert!((target[1] - expected_p1).abs() < 1e-12);
        assert!((target[0] + target[1] - 1.0).abs() < 1e-12);
        assert!(target[0] > target[1]);

        // [0.0, 0.0] and [NaN, NaN] must return Err on both predicted_dist and responses.
        assert!(calculate_kl_divergence_loss(&valid_responses, &[0.0, 0.0]).is_err());
        assert!(calculate_kl_divergence_loss(&valid_responses, &[f64::NAN, f64::NAN]).is_err());
        assert!(calculate_kl_divergence_loss(&valid_responses, &[0.7, 0.7]).is_err());
        assert!(calculate_kl_divergence_loss(&[], &[]).is_err());

        let zero_responses = vec![
            Response {
                text: "a".to_string(),
                probability: 0.0,
                answer: "a".to_string(),
            },
            Response {
                text: "b".to_string(),
                probability: 0.0,
                answer: "b".to_string(),
            },
        ];
        assert!(calculate_kl_divergence_loss(&zero_responses, &[0.5, 0.5]).is_err());

        let nan_responses = vec![
            Response {
                text: "a".to_string(),
                probability: f64::NAN,
                answer: "a".to_string(),
            },
            Response {
                text: "b".to_string(),
                probability: f64::NAN,
                answer: "b".to_string(),
            },
        ];
        assert!(calculate_kl_divergence_loss(&nan_responses, &[0.5, 0.5]).is_err());
    }
}
