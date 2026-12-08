// [cite:cera_framework]
//! Core CERA climate-emulation framework integrating the autoencoder and downstream predictor.
//!
//! **Maturity Tier:** `[EXP] Experimental` — exploratory research prototype; fluid API evolution
//! permitted prior to deterministic `theory_verification!` and zero-allocation qualification.

use crate::climate::autoencoder::{Autoencoder, AutoencoderModel};
use crate::climate::predictor::{Predictor, PredictorModel};
pub use crate::climate::workspace::CeraWorkspace;
use crate::error::ClimateError;
use engine_linalg::nalgebra::{DMatrix, Dyn, Matrix, Storage};
// Re-export CeraConfig for backward compatibility (or convenience)
pub use crate::climate::config::CeraConfig;
use verified_engine::Theory;

#[verified_engine::verified]
pub(crate) fn validate_cera_config(config: &CeraConfig) -> Result<usize, ClimateError> {
    if config.aligned_channels > config.latent_channels {
        return Err(ClimateError::ChannelAlignmentExceeded {
            aligned_channels: config.aligned_channels,
            latent_channels: config.latent_channels,
        });
    }
    if config.aligned_channels == 0 {
        return Err(ClimateError::ZeroAlignedChannels);
    }
    if config.num_levels == 0 {
        return Err(ClimateError::ZeroLevels);
    }
    if config.in_channels == 0 || config.output_size == 0 {
        return Err(ClimateError::ChannelMismatch {
            context: "CeraConfig requires positive in_channels and output_size.",
            expected: 1,
            actual: 0,
        });
    }
    let _ = config.batch_size.checked_mul(config.num_levels).ok_or(
        ClimateError::DimensionOverflow {
            context: "CeraConfig batch_size * num_levels",
        },
    )?;
    config
        .num_levels
        .checked_mul(config.aligned_channels)
        .ok_or(ClimateError::DimensionOverflow {
            context: "CeraConfig num_levels * aligned_channels",
        })
}

/// Climate-Emulation and Response Architecture (`Experimental` prototype tier) minimizing
/// $\mathcal{L} = \mathcal{L}_{\mathrm{rec}} + \lambda_{\mathrm{pred}}\mathcal{L}_{\mathrm{pred}} + \lambda_{\mathrm{emd}} W_1(P_s, P_t)$.
///
/// Reference: Rasp, Pritchard, & Gentine (2018), DOI: 10.1073/pnas.1810286115;
/// [domain_climate specification](../../../../../docs/math_specs/domain_climate.md).
///
/// # Stability
/// 1D Wasserstein ($W_1$) alignment has bounded subgradients $|\partial W_1 / \partial z_i| \le 1 / B$
/// across finite batch activations when $\eta > 0$ and $\lambda_{\mathrm{pred}}, \lambda_{\mathrm{emd}} \ge 0$.
///
/// # Domain of Validity
/// Requires `aligned_channels <= latent_channels`, `in_channels > 0`, `num_levels > 0`, `output_size > 0`,
/// and finite `f32` vertical atmospheric profiles.
#[derive(Theory)]
#[theory(
    description = "CERA is a Climate-Emulation and Response Architecture that combines autoencoders with a predictive downstream model to map local atmospheric states to global cloud properties under varying climate forcing.",
    citation = "Climate-Emulation and Response Architecture (CERA) paper",
    maturity = "Experimental"
)]
pub struct Cera<A: AutoencoderModel, P: PredictorModel> {
    /// The autoencoder component.
    pub autoencoder: A,
    /// The predictor component.
    pub predictor: P,
    /// The model configuration.
    pub config: CeraConfig,
}

impl Cera<Autoencoder, Predictor> {
    /// Creates a new CERA model with the given configuration.
    ///
    /// # Arguments
    ///
    /// * `config` - The configuration struct.
    ///
    /// # Returns
    ///
    /// A result containing the new `Cera` instance or a [`ClimateError`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use domain_climate::__doctest_facade as math_explorer;
    /// use math_explorer::climate::cera::Cera;
    /// use math_explorer::climate::config::CeraConfig;
    /// use math_explorer::nalgebra::DMatrix;
    ///
    /// let valid = CeraConfig {
    ///     learning_rate: 0.001,
    ///     lambda_pred: 0.1,
    ///     lambda_emd: 0.05,
    ///     epochs: 1,
    ///     batch_size: 2,
    ///     in_channels: 2,
    ///     latent_channels: 3,
    ///     aligned_channels: 2,
    ///     num_levels: 4,
    ///     output_size: 3,
    /// };
    /// let model = Cera::new(valid.clone()).unwrap();
    /// let batch = DMatrix::from_element(8, 2, 0.2_f32);
    /// let pred = model.predict(&batch);
    /// assert_eq!(pred.shape(), (2, 3));
    ///
    /// // Invariant: aligned_channels cannot exceed latent_channels
    /// let mut invalid = valid;
    /// invalid.aligned_channels = 5;
    /// assert!(Cera::new(invalid).is_err());
    /// ```
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(config: CeraConfig) -> Result<Self, ClimateError> {
        let predictor_input_size = validate_cera_config(&config)?;
        let autoencoder = Autoencoder::new(config.in_channels, config.latent_channels);
        let predictor = Predictor::new(predictor_input_size, config.output_size);
        Ok(Self {
            autoencoder,
            predictor,
            config,
        })
    }

    /// Zero-allocation CERA prediction writing `(batch_size, output_size)` into `output` using `ws`.
    #[verified_engine::verified]
    pub fn predict_into<S: Storage<f32, Dyn, Dyn>>(
        &self,
        inputs: &Matrix<f32, Dyn, Dyn, S>,
        ws: &mut CeraWorkspace,
        output: &mut DMatrix<f32>,
    ) -> Result<(), ClimateError> {
        let num_levels = self.config.num_levels;
        if num_levels == 0 {
            return Err(ClimateError::ZeroLevels);
        }
        let batch_size = ws.predictor_input.nrows();
        let expected_rows =
            batch_size
                .checked_mul(num_levels)
                .ok_or(ClimateError::DimensionOverflow {
                    context: "Cera::predict_into batch_size * num_levels",
                })?;
        if inputs.shape() != (expected_rows, self.config.in_channels) {
            return Err(ClimateError::ShapeMismatch {
                context: "Cera::predict_into input shape mismatch.",
                expected: (expected_rows, self.config.in_channels),
                actual: inputs.shape(),
            });
        }
        self.autoencoder
            .encode_into(inputs, &mut ws.autoencoder, &mut ws.latent)?;
        self.try_reshape_for_predictor_into(&ws.latent, batch_size, &mut ws.predictor_input)?;
        self.predictor
            .forward_into(&ws.predictor_input, &mut ws.predictor, output)
    }
}

impl<P: PredictorModel> Cera<Autoencoder, P> {
    /// Creates a new CERA model with a custom predictor.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new_with_predictor(config: CeraConfig, predictor: P) -> Result<Self, ClimateError> {
        let _ = validate_cera_config(&config)?;
        let autoencoder = Autoencoder::new(config.in_channels, config.latent_channels);
        Ok(Self {
            autoencoder,
            predictor,
            config,
        })
    }
}

impl<A: AutoencoderModel, P: PredictorModel> Cera<A, P> {
    /// Creates a new CERA model with injected dependencies.
    #[verified_engine::verified]
    pub fn new_with_models(
        config: CeraConfig,
        autoencoder: A,
        predictor: P,
    ) -> Result<Self, ClimateError> {
        let _ = validate_cera_config(&config)?;
        Ok(Self {
            autoencoder,
            predictor,
            config,
        })
    }

    /// Zero-allocation reshape of aligned latent columns `(batch_size * num_levels, >= aligned_channels)`
    /// into `(batch_size, num_levels * aligned_channels)` inside `output`.
    #[verified_engine::verified]
    pub fn try_reshape_for_predictor_into<S: Storage<f32, Dyn, Dyn>>(
        &self,
        latent_matrix: &Matrix<f32, Dyn, Dyn, S>,
        batch_size: usize,
        output: &mut DMatrix<f32>,
    ) -> Result<(), ClimateError> {
        let num_levels = self.config.num_levels;
        let aligned_channels = self.config.aligned_channels;
        if num_levels == 0 {
            return Err(ClimateError::ZeroLevels);
        }
        if aligned_channels == 0 {
            return Err(ClimateError::ZeroAlignedChannels);
        }
        let required_rows =
            batch_size
                .checked_mul(num_levels)
                .ok_or(ClimateError::DimensionOverflow {
                    context: "reshape_for_predictor batch_size * num_levels",
                })?;
        let pred_cols =
            num_levels
                .checked_mul(aligned_channels)
                .ok_or(ClimateError::DimensionOverflow {
                    context: "reshape_for_predictor num_levels * aligned_channels",
                })?;
        let _ =
            required_rows
                .checked_mul(aligned_channels)
                .ok_or(ClimateError::DimensionOverflow {
                    context: "reshape_for_predictor total element count",
                })?;
        if latent_matrix.nrows() < required_rows || latent_matrix.ncols() < aligned_channels {
            return Err(ClimateError::ShapeMismatch {
                context: "Latent matrix dimensions too small for reshape_for_predictor.",
                expected: (required_rows, aligned_channels),
                actual: latent_matrix.shape(),
            });
        }
        if output.shape() != (batch_size, pred_cols) {
            return Err(ClimateError::ShapeMismatch {
                context: "Output matrix shape mismatch in try_reshape_for_predictor_into.",
                expected: (batch_size, pred_cols),
                actual: output.shape(),
            });
        }
        for i in 0..batch_size {
            let start_row = i * num_levels;
            for lvl in 0..num_levels {
                let col_base = lvl * aligned_channels;
                for ch in 0..aligned_channels {
                    output[(i, col_base + ch)] = latent_matrix[(start_row + lvl, ch)];
                }
            }
        }
        Ok(())
    }

    /// Fallibly reshapes `latent_matrix` into `(batch_size, num_levels * aligned_channels)`.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn try_reshape_for_predictor<S: Storage<f32, Dyn, Dyn>>(
        &self,
        latent_matrix: &Matrix<f32, Dyn, Dyn, S>,
        batch_size: usize,
    ) -> Result<DMatrix<f32>, ClimateError> {
        let pred_cols = self
            .config
            .num_levels
            .checked_mul(self.config.aligned_channels)
            .ok_or(ClimateError::DimensionOverflow {
                context: "reshape_for_predictor num_levels * aligned_channels",
            })?;
        let required_rows = batch_size.checked_mul(self.config.num_levels).ok_or(
            ClimateError::DimensionOverflow {
                context: "reshape_for_predictor batch_size * num_levels",
            },
        )?;
        if latent_matrix.nrows() < required_rows
            || latent_matrix.ncols() < self.config.aligned_channels
        {
            return Err(ClimateError::ShapeMismatch {
                context: "Latent matrix dimensions too small for reshape_for_predictor.",
                expected: (required_rows, self.config.aligned_channels),
                actual: latent_matrix.shape(),
            });
        }
        let _ = batch_size
            .checked_mul(pred_cols)
            .ok_or(ClimateError::DimensionOverflow {
                context: "reshape_for_predictor total element count",
            })?;
        let mut out = DMatrix::zeros(batch_size, pred_cols);
        self.try_reshape_for_predictor_into(latent_matrix, batch_size, &mut out)?;
        Ok(out)
    }

    /// Reshapes a batch of latent vectors for the predictor without panicking on short rows or overflow.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn reshape_for_predictor<S: Storage<f32, Dyn, Dyn>>(
        &self,
        latent_matrix: &Matrix<f32, Dyn, Dyn, S>,
        batch_size: usize,
    ) -> DMatrix<f32> {
        if let Ok(out) = self.try_reshape_for_predictor(latent_matrix, batch_size) {
            return out;
        }
        let Some(pred_cols) = self
            .config
            .num_levels
            .checked_mul(self.config.aligned_channels)
        else {
            return DMatrix::zeros(0, 0);
        };
        if self.config.num_levels == 0 || latent_matrix.ncols() < self.config.aligned_channels {
            return DMatrix::zeros(0, pred_cols);
        }
        let avail_batches = (latent_matrix.nrows() / self.config.num_levels).min(batch_size);
        self.try_reshape_for_predictor(latent_matrix, avail_batches)
            .unwrap_or_else(|_| DMatrix::zeros(0, 0))
    }

    /// Fallibly makes a prediction using the CERA model with strict shape validation.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn try_predict<S: Storage<f32, Dyn, Dyn>>(
        &self,
        inputs: &Matrix<f32, Dyn, Dyn, S>,
    ) -> Result<DMatrix<f32>, ClimateError> {
        let num_levels = self.config.num_levels;
        if num_levels == 0 {
            return Err(ClimateError::ZeroLevels);
        }
        if inputs.ncols() != self.config.in_channels || !inputs.nrows().is_multiple_of(num_levels) {
            return Err(ClimateError::ShapeMismatch {
                context: "Cera::try_predict input rows must be a multiple of num_levels and match in_channels.",
                expected: (num_levels, self.config.in_channels),
                actual: inputs.shape(),
            });
        }
        let batch_size = inputs.nrows() / num_levels;
        let latent = self.autoencoder.encode(inputs);
        let predictor_input = self.try_reshape_for_predictor(&latent, batch_size)?;
        Ok(self.predictor.forward(&predictor_input))
    }

    /// Makes a prediction using the trained CERA model.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn predict<S: Storage<f32, Dyn, Dyn>>(
        &self,
        inputs: &Matrix<f32, Dyn, Dyn, S>,
    ) -> DMatrix<f32> {
        let num_levels = self.config.num_levels;
        if num_levels == 0 || inputs.nrows() < num_levels {
            return DMatrix::zeros(0, self.config.output_size);
        }
        let batch_size = inputs.nrows() / num_levels;
        let Some(used_rows) = batch_size.checked_mul(num_levels) else {
            return DMatrix::zeros(0, self.config.output_size);
        };
        let trimmed = inputs.rows(0, used_rows);
        let latent = self.autoencoder.encode(&trimmed);
        let predictor_input = self.reshape_for_predictor(&latent, batch_size);
        if predictor_input.nrows() == 0 {
            return DMatrix::zeros(0, self.config.output_size);
        }
        self.predictor.forward(&predictor_input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::climate::training::CeraTrainer;
    use engine_linalg::nalgebra::DMatrix; // Import Trainer
    use rand::Rng;

    // Helper constant for tests
    const TEST_NUM_LEVELS: usize = 30;
    const TEST_IN_CHANNELS: usize = 2;
    const TEST_OUTPUT_SIZE: usize = 148;

    #[verified_engine::verified]
    fn generate_data(n_samples: usize, offset: f32) -> (DMatrix<f32>, DMatrix<f32>) {
        let inputs = DMatrix::from_fn(n_samples * TEST_NUM_LEVELS, TEST_IN_CHANNELS, |_, _| {
            oxidize_core::rng::OxidizeRng::default().r#gen::<f32>() + offset
        });
        let targets = DMatrix::from_fn(n_samples, TEST_OUTPUT_SIZE, |_, _| {
            oxidize_core::rng::OxidizeRng::default().r#gen()
        });
        (inputs, targets)
    }

    #[test]
    #[verified_engine::verified]
    fn test_cera_training_and_prediction() {
        let config = CeraConfig {
            learning_rate: 0.001,
            lambda_pred: 0.1,
            lambda_emd: 0.01,
            epochs: 2, // Keep it short for testing
            batch_size: 4,
            in_channels: TEST_IN_CHANNELS,
            latent_channels: 3,
            aligned_channels: 2,
            num_levels: TEST_NUM_LEVELS,
            output_size: TEST_OUTPUT_SIZE,
        };

        let mut cera = Cera::new(config).expect("Failed to create CERA model");

        let n_samples = 16;
        let (control_inputs, control_targets) = generate_data(n_samples, 0.0);
        let (warm_inputs, _) = generate_data(n_samples, 1.0); // Warm climate has a different distribution

        // Use Trainer
        let mut trainer = CeraTrainer::new(&mut cera);
        trainer.train(&control_inputs, &control_targets, &warm_inputs);

        let (test_inputs, _) = generate_data(4, 0.5);
        let prediction = cera.predict(&test_inputs);

        assert_eq!(prediction.nrows(), 4);
        assert_eq!(prediction.ncols(), TEST_OUTPUT_SIZE);
    }

    #[test]
    #[verified_engine::verified]
    fn test_cera_invalid_config() {
        let config = CeraConfig {
            learning_rate: 0.001,
            lambda_pred: 0.1,
            lambda_emd: 0.01,
            epochs: 1,
            batch_size: 1,
            in_channels: 2,
            latent_channels: 3,
            aligned_channels: 4, // Invalid: > latent_channels
            num_levels: 30,
            output_size: 10,
        };
        assert!(Cera::new(config).is_err());
    }

    #[test]
    #[verified_engine::verified]
    fn test_cera_with_custom_models() {
        let config = CeraConfig {
            learning_rate: 0.001,
            lambda_pred: 0.1,
            lambda_emd: 0.01,
            epochs: 1,
            batch_size: 4,
            in_channels: 2,
            latent_channels: 3,
            aligned_channels: 2,
            num_levels: 30,
            output_size: 148,
        };

        // Create custom components (using default factory for simplicity, but could be manual)
        let encoder_layers = [
            crate::climate::autoencoder::ConvLayer::new(config.in_channels, 32),
            crate::climate::autoencoder::ConvLayer::new(32, 32),
            crate::climate::autoencoder::ConvLayer::new(32, config.latent_channels),
        ];
        let encoder = crate::climate::autoencoder::Encoder::new_from_layers(encoder_layers);
        let decoder =
            crate::climate::autoencoder::Decoder::new(config.latent_channels, config.in_channels);
        let autoencoder =
            crate::climate::autoencoder::Autoencoder::new_from_components(encoder, decoder);

        let predictor_input_size = config.num_levels * config.aligned_channels;
        let predictor = Predictor::new(predictor_input_size, config.output_size);

        // Here we use generic inference
        let cera = Cera::new_with_models(config, autoencoder, predictor);
        assert!(cera.is_ok());
    }
}
