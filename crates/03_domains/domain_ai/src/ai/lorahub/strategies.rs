use super::types::LoraStateDict;
use crate::error::LoraError;
use engine_linalg::DenseMatrix as DMatrix;

/// Element tile size (4,096 `f64` = 32 KiB) chosen so the active output tile
/// remains resident in L1 data cache while accumulating across all LoRA modules.
pub(super) const LORA_COMBINE_TILE_LEN: usize = 4_096;

#[verified_engine::verified]
fn collect_layer_slices<'a>(
    modules: &'a [LoraStateDict],
    key: &str,
    expected_shape: (usize, usize),
    first_slice: &'a [f64],
    slices: &mut Vec<&'a [f64]>,
) -> Result<(), LoraError> {
    slices.clear();
    slices.push(first_slice);
    for module in modules.iter().skip(1) {
        let Some(tensor) = module.get(key) else {
            return Err(LoraError::KeyMismatch);
        };
        if tensor.shape() != expected_shape {
            return Err(LoraError::TensorShapeMismatch);
        }
        slices.push(tensor.as_slice());
    }
    Ok(())
}

/// Accumulates weighted flat tensor slices into `out` in L1-sized tiles,
/// preserving exact left-to-right IEEE-754 summation order across modules.
#[verified_engine::verified]
pub(super) fn combine_weighted_slices_tiled(slices: &[&[f64]], weights: &[f64], out: &mut [f64]) {
    if out.is_empty() || slices.is_empty() {
        return;
    }
    debug_assert_eq!(slices.len(), weights.len());
    debug_assert!(slices.iter().all(|slice| slice.len() == out.len()));

    let first_slice = slices[0];
    let first_weight = weights[0];
    let total_len = out.len();
    let mut tile_start = 0usize;

    while tile_start < total_len {
        let tile_end = (tile_start + LORA_COMBINE_TILE_LEN).min(total_len);
        let out_tile = &mut out[tile_start..tile_end];

        for (dst, &src) in out_tile.iter_mut().zip(&first_slice[tile_start..tile_end]) {
            *dst = src * first_weight;
        }
        for (&slice, &weight) in slices.iter().skip(1).zip(weights.iter().skip(1)) {
            for (dst, &src) in out_tile.iter_mut().zip(&slice[tile_start..tile_end]) {
                *dst += src * weight;
            }
        }
        tile_start = tile_end;
    }
}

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
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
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
        let expected_keys = first_lora.len();
        for lora_state_dict in modules.iter().skip(1) {
            if lora_state_dict.len() != expected_keys {
                return Err(LoraError::KeyMismatch);
            }
        }

        let mut final_state_dict = LoraStateDict::with_capacity(expected_keys);
        let mut layer_slices: Vec<&[f64]> = Vec::with_capacity(modules.len());

        for (key, first_tensor) in first_lora {
            let expected_shape = first_tensor.shape();
            collect_layer_slices(
                modules,
                key,
                expected_shape,
                first_tensor.as_slice(),
                &mut layer_slices,
            )?;
            let mut combined = DMatrix::zeros(expected_shape.0, expected_shape.1);
            combine_weighted_slices_tiled(&layer_slices, weights, combined.as_mut_slice());
            final_state_dict.insert(key.clone(), combined);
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
    use engine_linalg::DenseMatrix as DMatrix;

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

    #[test]
    fn test_linear_combination_multi_tile_matches_ieee754_order() {
        let rows = 97;
        let cols = 97; // 9,409 elements: 2 full 4,096-element tiles + 1,217-element tail
        let n_elems = rows * cols;
        let weights = [0.35, -0.7, 0.15, 1.2];
        let mut modules = Vec::with_capacity(weights.len());
        for m in 0..weights.len() {
            let mut dict = LoraStateDict::new();
            let data: Vec<f64> = (0..n_elems)
                .map(|idx| ((idx * 7 + m * 13) % 29) as f64 * 0.125 - 1.5)
                .collect();
            dict.insert(
                "attn.weight".to_string(),
                DMatrix::from_row_slice(rows, cols, &data),
            );
            modules.push(dict);
        }

        let combined = LinearCombinationStrategy
            .combine(&modules, &weights)
            .expect("multi-tile combination must succeed");
        let actual = combined.get("attn.weight").expect("key present").as_slice();
        assert_eq!(actual.len(), n_elems);

        for (idx, &actual_val) in actual.iter().enumerate() {
            let mut expected = modules[0].get("attn.weight").unwrap().as_slice()[idx] * weights[0];
            for (m, &w) in modules.iter().zip(weights.iter()).skip(1) {
                expected += m.get("attn.weight").unwrap().as_slice()[idx] * w;
            }
            assert_eq!(actual_val.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn test_linear_combination_single_module_empty_dict_and_zero_sized() {
        let mut single = LoraStateDict::new();
        single.insert(
            "w".to_string(),
            DMatrix::from_row_slice(2, 2, &[1.0, -2.0, 3.5, 4.0]),
        );
        let out = LinearCombinationStrategy
            .combine(&[single], &[2.5])
            .expect("single module combine");
        assert_eq!(out.get("w").unwrap().as_slice(), &[2.5, -5.0, 8.75, 10.0]);

        let empty_out = LinearCombinationStrategy
            .combine(&[LoraStateDict::new(), LoraStateDict::new()], &[0.4, 0.6])
            .expect("empty state dicts combine");
        assert_eq!(empty_out.len(), 0);

        let mut z0 = LoraStateDict::new();
        z0.insert("empty_rows".to_string(), DMatrix::zeros(0, 5));
        z0.insert("empty_cols".to_string(), DMatrix::zeros(3, 0));
        let mut z1 = LoraStateDict::new();
        z1.insert("empty_rows".to_string(), DMatrix::zeros(0, 5));
        z1.insert("empty_cols".to_string(), DMatrix::zeros(3, 0));
        let z_out = LinearCombinationStrategy
            .combine(&[z0, z1], &[0.5, 0.5])
            .expect("zero-sized matrices combine");
        assert_eq!(z_out.get("empty_rows").unwrap().shape(), (0, 5));
        assert_eq!(z_out.get("empty_cols").unwrap().shape(), (3, 0));
    }

    #[test]
    fn test_linear_combination_error_precedence_missing_key_and_shape_mismatch() {
        assert_eq!(
            LinearCombinationStrategy.combine(&[], &[]).unwrap_err(),
            LoraError::EmptyEnsemble
        );
        assert_eq!(
            LinearCombinationStrategy
                .combine(&[LoraStateDict::new()], &[])
                .unwrap_err(),
            LoraError::EmptyWeights
        );
        assert_eq!(
            LinearCombinationStrategy
                .combine(&[LoraStateDict::new()], &[0.5, 0.5])
                .unwrap_err(),
            LoraError::WeightModuleMismatch
        );

        let mut m0 = LoraStateDict::new();
        m0.insert("q_proj".to_string(), DMatrix::from_element(2, 2, 1.0));
        let mut m1_missing = LoraStateDict::new();
        m1_missing.insert("v_proj".to_string(), DMatrix::from_element(2, 2, 1.0));
        assert_eq!(
            LinearCombinationStrategy
                .combine(&[m0.clone(), m1_missing], &[0.5, 0.5])
                .unwrap_err(),
            LoraError::KeyMismatch
        );

        let mut m1_shape = LoraStateDict::new();
        m1_shape.insert("q_proj".to_string(), DMatrix::from_element(2, 3, 1.0));
        assert_eq!(
            LinearCombinationStrategy
                .combine(&[m0, m1_shape], &[0.5, 0.5])
                .unwrap_err(),
            LoraError::TensorShapeMismatch
        );
    }

    #[test]
    fn test_linear_combination_preserves_zero_and_non_finite_ieee754_propagation() {
        let mut m0 = LoraStateDict::new();
        m0.insert("w".to_string(), DMatrix::from_row_slice(1, 2, &[1.0, 2.0]));
        let mut m1 = LoraStateDict::new();
        m1.insert(
            "w".to_string(),
            DMatrix::from_row_slice(1, 2, &[f64::INFINITY, f64::NAN]),
        );

        let out = LinearCombinationStrategy
            .combine(&[m0, m1], &[1.0, 0.0])
            .expect("0.0 weight must still multiply non-finite entries");
        let slice = out.get("w").unwrap().as_slice();
        assert!(slice[0].is_nan(), "0.0 * Inf must propagate NaN");
        assert!(slice[1].is_nan(), "0.0 * NaN must propagate NaN");
    }
}
