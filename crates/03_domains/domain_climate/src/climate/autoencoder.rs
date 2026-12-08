//! This module defines the autoencoder architecture for the CERA framework.
use rand::Rng;

use crate::climate::tensor_ops::conv1d;
pub use crate::climate::workspace::{
    AutoencoderBackwardWorkspace, AutoencoderWorkspace, ConvBackwardWorkspace, DecoderWorkspace,
    EncoderWorkspace,
};
use engine_linalg::nalgebra::{DMatrix, DVector, Dyn, Matrix, Storage};
use pure_math::pure_math::analysis::optimization::{ModelOptimizer as Optimizer, ParamType};

#[path = "autoencoder_tape.rs"]
mod autoencoder_tape;
pub use autoencoder_tape::{AutoencoderTapeHandles, record_autoencoder_on_tape};

/// Autoencoder interface mapping vertical column states $x$ to latent codes $z = E_\phi(x)$ and reconstructions $\hat{x} = D_\theta(z)$.
///
/// Reference: Rasp, Pritchard, & Gentine (2018), DOI: 10.1073/pnas.1810286115;
/// [domain_climate specification](../../../../../docs/math_specs/domain_climate.md).
///
/// # Stability
/// He-initialized 1D convolutions and leaky-ReLU activations avoid dead-neuron saturation and variance collapse during reconstruction training.
///
/// # Domain of Validity
/// Finite `f32` atmospheric profile matrices compatible with the configured channel and vertical-level dimensions.
pub trait AutoencoderModel {
    /// Encodes the input data into a latent representation.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn encode<S: Storage<f32, Dyn, Dyn>>(&self, input: &Matrix<f32, Dyn, Dyn, S>) -> DMatrix<f32>;

    /// Performs a forward pass through the autoencoder.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn forward<S: Storage<f32, Dyn, Dyn>>(
        &self,
        input: &Matrix<f32, Dyn, Dyn, S>,
    ) -> (DMatrix<f32>, DMatrix<f32>);
}

/// A simple leaky ReLU activation function.
///
/// # Arguments
///
/// * `x` - The matrix to apply the activation to (in-place).
/// * `alpha` - The negative slope coefficient.
#[verified_engine::verified]
pub fn leaky_relu(x: &mut DMatrix<f32>, alpha: f32) {
    x.iter_mut().for_each(|val| {
        if *val < 0.0 {
            *val *= alpha;
        }
    });
}

/// A single layer for the Encoder or Decoder, consisting of a convolution and activation.
pub struct ConvLayer {
    /// The convolution kernel matrix.
    pub kernel: DMatrix<f32>,
    /// The bias vector.
    pub bias: DVector<f32>,
}

impl ConvLayer {
    /// Creates a new convolutional layer with random initialization.
    ///
    /// # Arguments
    ///
    /// * `in_channels` - Number of input channels.
    /// * `out_channels` - Number of output channels.
    ///
    /// # Returns
    ///
    /// A new `ConvLayer`.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(in_channels: usize, out_channels: usize) -> Self {
        Self::new_on_stream(in_channels, out_channels, 0)
    }

    /// Creates a new convolutional layer initialized on ChaCha8 `stream` with He et al. (2015) leaky-ReLU scaling.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new_on_stream(in_channels: usize, out_channels: usize, stream: u64) -> Self {
        let mut rng = oxidize_core::rng::OxidizeRng::default().with_stream(stream);
        Self::new_with_rng(in_channels, out_channels, &mut rng)
    }

    /// Creates a new convolutional layer with He et al. (2015) leaky-ReLU ($\alpha = 0.01$) scaling using `rng`.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new_with_rng<R: Rng + ?Sized>(
        in_channels: usize,
        out_channels: usize,
        rng: &mut R,
    ) -> Self {
        let fan_in = in_channels.max(1) as f32;
        let alpha = 0.01_f32;
        let limit = (6.0 / ((1.0 + alpha * alpha) * fan_in)).sqrt();
        let kernel = DMatrix::from_fn(out_channels, in_channels, |_, _| {
            (rng.r#gen::<f32>() * 2.0 - 1.0) * limit
        });
        let bias = DVector::from_fn(out_channels, |_, _| {
            (rng.r#gen::<f32>() * 2.0 - 1.0) * 0.01 * limit
        });
        Self { kernel, bias }
    }

    /// Performs an analytical backward pass and parameter update for the convolutional layer.
    ///
    /// Computes weight and bias gradients from layer inputs and output gradients,
    /// verifies that gradients are finite, updates weights and bias using the provided optimizer,
    /// and returns the gradient with respect to the layer inputs.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn backward_update<O: Optimizer<f32>>(
        &mut self,
        input: &DMatrix<f32>,
        loss_grad: &DMatrix<f32>,
        optimizer: &mut O,
        layer_idx: usize,
    ) -> Result<DMatrix<f32>, pure_math::pure_math::analysis::optimization::OptimizationError> {
        let n_samples = input.nrows();
        if n_samples == 0 || loss_grad.nrows() == 0 {
            return Ok(DMatrix::zeros(0, self.kernel.ncols()));
        }

        // Input gradient using kernel before parameter update: dX = dZ * W
        let grad_input = loss_grad * &self.kernel;

        // Weight gradient: dW = (1 / N) * dZ^T * X
        let grad_w = (loss_grad.transpose() * input) / (n_samples as f32);

        // Bias gradient: dB = (1 / N) * sum(dZ rows)
        let mut grad_b = DVector::zeros(self.bias.len());
        for row in loss_grad.row_iter() {
            grad_b += row.transpose();
        }
        grad_b /= n_samples as f32;

        if grad_w.iter().all(|v| v.is_finite()) && grad_b.iter().all(|v| v.is_finite()) {
            optimizer.update_slice(
                (layer_idx, ParamType::Weight),
                self.kernel.shape(),
                self.kernel.as_mut_slice(),
                grad_w.as_slice(),
            )?;
            optimizer.update_slice(
                (layer_idx, ParamType::Bias),
                (self.bias.len(), 1),
                self.bias.as_mut_slice(),
                grad_b.as_slice(),
            )?;
        }

        Ok(grad_input)
    }
}

/// The encoder component of the autoencoder.
pub struct Encoder {
    /// The stack of convolutional layers.
    pub layers: [ConvLayer; 3],
}

impl Encoder {
    /// Creates a new encoder with architecture: Input (`in_channels`) -> 64 -> 64 -> Latent (`latent_channels`).
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(in_channels: usize, latent_channels: usize) -> Self {
        let base_rng = oxidize_core::rng::OxidizeRng::default();
        let mut rng0 = base_rng.split_stream(0);
        let mut rng1 = base_rng.split_stream(1);
        let mut rng2 = base_rng.split_stream(2);
        let layers = [
            ConvLayer::new_with_rng(in_channels, 64, &mut rng0),
            ConvLayer::new_with_rng(64, 64, &mut rng1),
            ConvLayer::new_with_rng(64, latent_channels, &mut rng2),
        ];
        Self::new_from_layers(layers)
    }

    /// Creates a new encoder with custom layers.
    #[verified_engine::verified]
    pub fn new_from_layers(layers: [ConvLayer; 3]) -> Self {
        Self { layers }
    }

    /// Encodes the input data into a latent representation.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn forward<S: Storage<f32, Dyn, Dyn>>(
        &self,
        input: &Matrix<f32, Dyn, Dyn, S>,
    ) -> DMatrix<f32> {
        let mut x = input.clone_owned();
        for (i, layer) in self.layers.iter().enumerate() {
            x = conv1d(&x, &layer.kernel, &layer.bias);
            // No activation on the final layer
            if i < self.layers.len() - 1 {
                leaky_relu(&mut x, 0.01);
            }
        }
        x
    }
}

/// The decoder component of the autoencoder.
pub struct Decoder {
    /// The stack of convolutional layers.
    pub layers: [ConvLayer; 3],
}

impl Decoder {
    /// Creates a new decoder with architecture: Latent (`latent_channels`) -> 64 -> 64 -> Output (`out_channels`).
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(latent_channels: usize, out_channels: usize) -> Self {
        let base_rng = oxidize_core::rng::OxidizeRng::default();
        let mut rng3 = base_rng.split_stream(3);
        let mut rng4 = base_rng.split_stream(4);
        let mut rng5 = base_rng.split_stream(5);
        let layers = [
            ConvLayer::new_with_rng(latent_channels, 64, &mut rng3),
            ConvLayer::new_with_rng(64, 64, &mut rng4),
            ConvLayer::new_with_rng(64, out_channels, &mut rng5),
        ];
        Self::new_from_layers(layers)
    }

    /// Creates a new decoder with custom layers.
    #[verified_engine::verified]
    pub fn new_from_layers(layers: [ConvLayer; 3]) -> Self {
        Self { layers }
    }

    /// Reconstructs the input data from the latent representation.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn forward<S: Storage<f32, Dyn, Dyn>>(
        &self,
        latent_representation: &Matrix<f32, Dyn, Dyn, S>,
    ) -> DMatrix<f32> {
        let mut x = latent_representation.clone_owned();
        for (i, layer) in self.layers.iter().enumerate() {
            x = conv1d(&x, &layer.kernel, &layer.bias);
            if i < self.layers.len() - 1 {
                leaky_relu(&mut x, 0.01);
            }
        }
        x
    }
}

/// The autoencoder model for the CERA framework.
pub struct Autoencoder {
    /// The encoder component.
    pub encoder: Encoder,
    /// The decoder component.
    pub decoder: Decoder,
}

impl Autoencoder {
    /// Creates a new autoencoder with 2 input channels and 3 latent channels.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(in_channels: usize, latent_channels: usize) -> Self {
        let encoder = Encoder::new(in_channels, latent_channels);
        let decoder = Decoder::new(latent_channels, in_channels);
        Self::new_from_components(encoder, decoder)
    }

    /// Creates a new autoencoder from existing encoder and decoder components.
    #[verified_engine::verified]
    pub fn new_from_components(encoder: Encoder, decoder: Decoder) -> Self {
        Self { encoder, decoder }
    }

    /// Performs a forward pass through the autoencoder.
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub fn forward<S: Storage<f32, Dyn, Dyn>>(
        &self,
        input: &Matrix<f32, Dyn, Dyn, S>,
    ) -> (DMatrix<f32>, DMatrix<f32>) {
        let latent = self.encoder.forward(input);
        let reconstruction = self.decoder.forward(&latent);
        (latent, reconstruction)
    }
}

impl AutoencoderModel for Autoencoder {
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn encode<S: Storage<f32, Dyn, Dyn>>(&self, input: &Matrix<f32, Dyn, Dyn, S>) -> DMatrix<f32> {
        self.encoder.forward(input)
    }

    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn forward<S: Storage<f32, Dyn, Dyn>>(
        &self,
        input: &Matrix<f32, Dyn, Dyn, S>,
    ) -> (DMatrix<f32>, DMatrix<f32>) {
        let latent = self.encoder.forward(input);
        let reconstruction = self.decoder.forward(&latent);
        (latent, reconstruction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_linalg::nalgebra::DMatrix;

    #[test]
    #[verified_engine::verified]
    fn test_autoencoder_forward_pass() {
        let in_channels = 2;
        let latent_channels = 3;
        let num_levels = 30;
        let batch_size = 4;
        let n_samples = num_levels * batch_size;

        let autoencoder = Autoencoder::new(in_channels, latent_channels);

        let input = DMatrix::from_fn(n_samples, in_channels, |_, _| {
            oxidize_core::rng::OxidizeRng::default().r#gen()
        });

        let (latent, reconstruction) = autoencoder.forward(&input);

        assert_eq!(latent.nrows(), n_samples);
        assert_eq!(latent.ncols(), latent_channels);
        assert_eq!(reconstruction.nrows(), n_samples);
        assert_eq!(reconstruction.ncols(), in_channels);
    }

    #[test]
    #[verified_engine::verified]
    fn test_leaky_relu() {
        let mut matrix = DMatrix::from_row_slice(2, 2, &[-1.0, 2.0, -3.0, 0.0]);
        leaky_relu(&mut matrix, 0.1);
        let expected = DMatrix::from_row_slice(2, 2, &[-0.1, 2.0, -0.3, 0.0]);
        assert!((matrix - expected).abs().max() < math_commons::registry::TOLERANCE_FAST_F32);
    }

    #[test]
    #[verified_engine::verified]
    fn test_autoencoder_backward_update() {
        use pure_math::pure_math::analysis::optimization::SGD;
        use pure_math::pure_math::analysis::optimization::Trainable;

        let in_channels = 2;
        let latent_channels = 3;
        let mut autoencoder = Autoencoder::new(in_channels, latent_channels);

        let initial_kernel_0 = autoencoder.encoder.layers[0].kernel.clone();
        let initial_bias_0 = autoencoder.encoder.layers[0].bias.clone();
        let initial_decoder_kernel_2 = autoencoder.decoder.layers[2].kernel.clone();

        let x = engine_linalg::DenseVector::from_vec(vec![1.0, -0.5]);
        let loss_grad = engine_linalg::DenseVector::from_vec(vec![0.1, -0.2]);
        let mut optimizer = SGD::new(0.01);

        let result = autoencoder.backward_update(&x, &loss_grad, &mut optimizer);
        assert!(result.is_ok());

        assert_ne!(autoencoder.encoder.layers[0].kernel, initial_kernel_0);
        assert_ne!(autoencoder.encoder.layers[0].bias, initial_bias_0);
        assert_ne!(
            autoencoder.decoder.layers[2].kernel,
            initial_decoder_kernel_2
        );
    }

    #[test]
    #[verified_engine::verified]
    fn test_conv_layer_shared_rng_produces_distinct_channels() {
        let layer = ConvLayer::new(2, 4);
        assert_ne!(layer.kernel.row(0), layer.kernel.row(1));
        assert_ne!(layer.kernel.row(1), layer.kernel.row(2));
        assert_ne!(layer.kernel[(0, 0)], layer.kernel[(0, 1)]);
        assert_ne!(layer.bias[0], layer.bias[1]);

        let autoencoder = Autoencoder::new(2, 3);
        assert_ne!(
            autoencoder.encoder.layers[1].kernel, autoencoder.decoder.layers[1].kernel,
            "Autoencoder::new(2, 3) 64x64 encoder and decoder layers must use distinct RNG streams"
        );
        let predictor = crate::climate::predictor::Predictor::new(16, 8);
        assert_ne!(predictor.layers[1].kernel, predictor.layers[2].kernel);
        assert_ne!(predictor.layers[2].kernel, predictor.layers[3].kernel);

        let autoencoder4 = Autoencoder::new(2, 4);
        let input = DMatrix::from_row_slice(2, 2, &[0.4, -0.2, 0.8, 0.1]);
        let (latent, recon) = autoencoder4.forward(&input);
        assert_ne!(latent.column(0), latent.column(1));
        assert_ne!(recon[(0, 0)], recon[(0, 1)]);
    }
}
