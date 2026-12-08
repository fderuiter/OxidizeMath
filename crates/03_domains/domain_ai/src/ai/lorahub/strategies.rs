use super::types::LoraStateDict;
use crate::error::LoraError;

/// Strategy for combining multiple LoRA state dictionaries.
pub trait CombinationStrategy {
    /// Combines `modules` using scalar `weights` into a single merged [`LoraStateDict`].
    #[verified_engine::verified]
    fn combine(
        &self,
        modules: &[LoraStateDict],
        weights: &[f64],
    ) -> Result<LoraStateDict, LoraError>;
}

/// Strategy for calculating the objective score.
pub trait ObjectiveStrategy {
    /// Evaluates the regularized scalar objective from `weights` and task `mock_loss`.
    #[verified_engine::verified]
    fn evaluate(&self, weights: &[f64], mock_loss: f64) -> f64;
}

/// The standard linear combination strategy.
pub struct LinearCombinationStrategy;

impl CombinationStrategy for LinearCombinationStrategy {
    #[verified_engine::verified]
    fn combine(
        &self,
        modules: &[LoraStateDict],
        weights: &[f64],
    ) -> Result<LoraStateDict, LoraError> {
        if modules.is_empty() {
            return Err(LoraError::EmptyEnsemble);
        }
        if weights.is_empty() {
            return Err(LoraError::EmptyWeights);
        }
        if modules.len() != weights.len() {
            return Err(LoraError::WeightModuleMismatch);
        }

        let first_lora = &modules[0];
        // Initialize with the first weighted LoRA
        let mut final_state_dict: LoraStateDict = first_lora
            .iter()
            .map(|(key, tensor)| (key.clone(), tensor * weights[0]))
            .collect();

        // Accumulate the rest
        let expected_keys = final_state_dict.iter().count();
        for (i, lora_state_dict) in modules.iter().enumerate().skip(1) {
            if lora_state_dict.iter().count() != expected_keys {
                return Err(LoraError::KeyMismatch);
            }
            for (key, final_tensor) in &mut final_state_dict {
                if let Some(tensor) = lora_state_dict.get(key) {
                    if final_tensor.shape() != tensor.shape() {
                        return Err(LoraError::TensorShapeMismatch);
                    }
                    // Optimized in-place addition to avoid allocating intermediate matrix
                    let weight = weights[i];
                    let final_slice = final_tensor.as_mut_slice();
                    let other_slice = tensor.as_slice();
                    for (f, t) in final_slice.iter_mut().zip(other_slice.iter()) {
                        *f += *t * weight;
                    }
                } else {
                    return Err(LoraError::KeyMismatch);
                }
            }
        }

        Ok(final_state_dict)
    }
}

/// L1 Regularization strategy.
pub struct L1RegularizationStrategy {
    /// Mean-$L_1$ penalty coefficient $\alpha \ge 0$ applied to adapter weights.
    pub alpha: f64,
}

impl L1RegularizationStrategy {
    /// Creates a new $L_1$-regularized objective strategy with penalty coefficient `alpha`.
    #[verified_engine::verified]
    pub fn new(alpha: f64) -> Self {
        Self { alpha }
    }
}

impl ObjectiveStrategy for L1RegularizationStrategy {
    #[verified_engine::verified]
    fn evaluate(&self, weights: &[f64], mock_loss: f64) -> f64 {
        if weights.is_empty() {
            return mock_loss;
        }
        let sum_abs = weights.iter().map(|w| w.abs()).sum::<f64>();
        let reg_term = self.alpha * sum_abs / (weights.len() as f64);
        mock_loss + reg_term
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_linalg::nalgebra::DMatrix;

    #[test]
    #[verified_engine::verified]
    fn test_linear_combination_rejects_extra_keys_in_subsequent_modules() {
        let mut m0 = LoraStateDict::new();
        m0.insert("q_proj".to_string(), DMatrix::from_element(2, 2, 1.0));

        let mut m1 = LoraStateDict::new();
        m1.insert("q_proj".to_string(), DMatrix::from_element(2, 2, 2.0));
        m1.insert("k_proj".to_string(), DMatrix::from_element(2, 2, 3.0));

        let err = LinearCombinationStrategy
            .combine(&[m0, m1], &[0.5, 0.5])
            .expect_err("extra key in modules[1] must return KeyMismatch");
        assert_eq!(err, LoraError::KeyMismatch);
    }
}
