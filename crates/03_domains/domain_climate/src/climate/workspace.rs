//! Pre-allocated scratch workspaces for zero-allocation `domain_climate` inference and training.

use crate::climate::autoencoder::{Autoencoder, ConvLayer, Decoder, Encoder};
use crate::climate::cera::{Cera, validate_cera_config};
use crate::climate::loss::EmdWorkspace;
use crate::climate::predictor::Predictor;
use crate::error::ClimateError;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Pre-allocated gradient buffers for [`ConvLayer::backward_update_into`].
#[derive(Debug, Clone)]
pub struct ConvBackwardWorkspace {
    /// Weight gradient buffer with shape `(out_channels, in_channels)`.
    pub grad_w: DMatrix<f32>,
    /// Bias gradient buffer with length `out_channels`.
    pub grad_b: DVector<f32>,
}

impl ConvBackwardWorkspace {
    /// Allocates gradient scratch buffers matching `layer`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn for_layer(layer: &ConvLayer) -> Self {
        Self {
            grad_w: DMatrix::zeros(layer.kernel.nrows(), layer.kernel.ncols()),
            grad_b: DVector::zeros(layer.bias.len()),
        }
    }
}

/// Pre-allocated hidden activation buffers for [`Encoder::forward_into`].
#[derive(Debug, Clone)]
pub struct EncoderWorkspace {
    pub(crate) hidden0: DMatrix<f32>,
    pub(crate) hidden1: DMatrix<f32>,
}

impl EncoderWorkspace {
    /// Allocates hidden buffers for `encoder` over `n_rows` atmospheric profile rows.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn for_encoder(encoder: &Encoder, n_rows: usize) -> Self {
        Self {
            hidden0: DMatrix::zeros(n_rows, encoder.layers[0].kernel.nrows()),
            hidden1: DMatrix::zeros(n_rows, encoder.layers[1].kernel.nrows()),
        }
    }
}

/// Pre-allocated hidden activation buffers for [`Decoder::forward_into`].
#[derive(Debug, Clone)]
pub struct DecoderWorkspace {
    pub(crate) hidden0: DMatrix<f32>,
    pub(crate) hidden1: DMatrix<f32>,
}

impl DecoderWorkspace {
    /// Allocates hidden buffers for `decoder` over `n_rows` atmospheric profile rows.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn for_decoder(decoder: &Decoder, n_rows: usize) -> Self {
        Self {
            hidden0: DMatrix::zeros(n_rows, decoder.layers[0].kernel.nrows()),
            hidden1: DMatrix::zeros(n_rows, decoder.layers[1].kernel.nrows()),
        }
    }
}

/// Pre-allocated activation and Jacobian scratch buffers for [`Autoencoder::backward_update_with_workspace`].
#[derive(Debug, Clone)]
pub struct AutoencoderBackwardWorkspace {
    pub(crate) activations: [DVector<f32>; 7],
    pub(crate) zs: [DVector<f32>; 6],
    pub(crate) grad_z: [DVector<f32>; 6],
    pub(crate) grad_w: [DMatrix<f32>; 6],
}

impl AutoencoderBackwardWorkspace {
    /// Allocates 6-layer backpropagation scratch buffers matching `autoencoder`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn for_autoencoder(autoencoder: &Autoencoder) -> Self {
        let layers = [
            &autoencoder.encoder.layers[0],
            &autoencoder.encoder.layers[1],
            &autoencoder.encoder.layers[2],
            &autoencoder.decoder.layers[0],
            &autoencoder.decoder.layers[1],
            &autoencoder.decoder.layers[2],
        ];
        let activations = [
            DVector::zeros(layers[0].kernel.ncols()),
            DVector::zeros(layers[0].kernel.nrows()),
            DVector::zeros(layers[1].kernel.nrows()),
            DVector::zeros(layers[2].kernel.nrows()),
            DVector::zeros(layers[3].kernel.nrows()),
            DVector::zeros(layers[4].kernel.nrows()),
            DVector::zeros(layers[5].kernel.nrows()),
        ];
        let zs = core::array::from_fn(|i| DVector::zeros(layers[i].kernel.nrows()));
        let grad_z = core::array::from_fn(|i| DVector::zeros(layers[i].kernel.nrows()));
        let grad_w = core::array::from_fn(|i| {
            DMatrix::zeros(layers[i].kernel.nrows(), layers[i].kernel.ncols())
        });
        Self {
            activations,
            zs,
            grad_z,
            grad_w,
        }
    }
}

/// Combined forward and backward scratch workspace for [`Autoencoder`].
#[derive(Debug, Clone)]
pub struct AutoencoderWorkspace {
    /// Encoder forward hidden buffers.
    pub encoder: EncoderWorkspace,
    /// Decoder forward hidden buffers.
    pub decoder: DecoderWorkspace,
    /// 6-layer backward update buffers.
    pub backward: AutoencoderBackwardWorkspace,
}

impl AutoencoderWorkspace {
    /// Allocates forward (`n_rows`) and backward scratch buffers for `autoencoder`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(autoencoder: &Autoencoder, n_rows: usize) -> Self {
        Self {
            encoder: EncoderWorkspace::for_encoder(&autoencoder.encoder, n_rows),
            decoder: DecoderWorkspace::for_decoder(&autoencoder.decoder, n_rows),
            backward: AutoencoderBackwardWorkspace::for_autoencoder(autoencoder),
        }
    }
}

/// Combined forward and backward scratch workspace for [`Predictor`].
#[derive(Debug, Clone)]
pub struct PredictorWorkspace {
    pub(crate) hidden: [DMatrix<f32>; 4],
    pub(crate) activations: [DVector<f32>; 6],
    pub(crate) zs: [DVector<f32>; 5],
    pub(crate) grad_z: [DVector<f32>; 5],
    pub(crate) grad_w: [DMatrix<f32>; 5],
}

impl PredictorWorkspace {
    /// Allocates forward (`batch_size`) and backward scratch buffers for `predictor`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(predictor: &Predictor, batch_size: usize) -> Self {
        let hidden = core::array::from_fn(|i| {
            DMatrix::zeros(batch_size, predictor.layers[i].kernel.nrows())
        });
        let activations = [
            DVector::zeros(predictor.layers[0].kernel.ncols()),
            DVector::zeros(predictor.layers[0].kernel.nrows()),
            DVector::zeros(predictor.layers[1].kernel.nrows()),
            DVector::zeros(predictor.layers[2].kernel.nrows()),
            DVector::zeros(predictor.layers[3].kernel.nrows()),
            DVector::zeros(predictor.layers[4].kernel.nrows()),
        ];
        let zs = core::array::from_fn(|i| DVector::zeros(predictor.layers[i].kernel.nrows()));
        let grad_z = core::array::from_fn(|i| DVector::zeros(predictor.layers[i].kernel.nrows()));
        let grad_w = core::array::from_fn(|i| {
            DMatrix::zeros(
                predictor.layers[i].kernel.nrows(),
                predictor.layers[i].kernel.ncols(),
            )
        });
        Self {
            hidden,
            activations,
            zs,
            grad_z,
            grad_w,
        }
    }
}

/// Pre-allocated inference workspace for [`Cera::predict_into`].
#[derive(Debug, Clone)]
pub struct CeraWorkspace {
    /// Autoencoder scratch workspace.
    pub autoencoder: AutoencoderWorkspace,
    /// Predictor scratch workspace.
    pub predictor: PredictorWorkspace,
    /// Encoded latent matrix `(batch_size * num_levels, latent_channels)`.
    pub latent: DMatrix<f32>,
    /// Flattened aligned latent features `(batch_size, num_levels * aligned_channels)`.
    pub predictor_input: DMatrix<f32>,
}

impl CeraWorkspace {
    /// Fallibly allocates an inference workspace for `model` at `batch_size`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn try_for_model(
        model: &Cera<Autoencoder, Predictor>,
        batch_size: usize,
    ) -> Result<Self, ClimateError> {
        let pred_in_cols = validate_cera_config(&model.config)?;
        let n_rows = batch_size.checked_mul(model.config.num_levels).ok_or(
            ClimateError::DimensionOverflow {
                context: "CeraWorkspace batch_size * num_levels",
            },
        )?;
        Ok(Self {
            autoencoder: AutoencoderWorkspace::new(&model.autoencoder, n_rows),
            predictor: PredictorWorkspace::new(&model.predictor, batch_size),
            latent: DMatrix::zeros(n_rows, model.config.latent_channels),
            predictor_input: DMatrix::zeros(batch_size, pred_in_cols),
        })
    }
}

/// Pre-allocated training workspace for [`crate::climate::training::CeraTrainer`].
#[derive(Debug, Clone)]
pub struct CeraTrainerWorkspace {
    /// Inference and backpropagation workspace for the control branch and predictor.
    pub cera: CeraWorkspace,
    /// Control reconstruction buffer `(batch_rows, in_channels)`.
    pub control_recon: DMatrix<f32>,
    /// Warm-climate latent buffer `(batch_rows, latent_channels)`.
    pub warm_latent: DMatrix<f32>,
    /// Warm-climate reconstruction buffer `(batch_rows, in_channels)`.
    pub warm_recon: DMatrix<f32>,
    /// Predictor output buffer `(batch_size, output_size)`.
    pub prediction: DMatrix<f32>,
    /// Sorting scratch workspace for 1D Wasserstein alignment.
    pub emd: EmdWorkspace,
    /// Mean reconstruction input vector `(in_channels)`.
    pub ae_input: DVector<f32>,
    /// Analytical reconstruction MSE gradient vector `(in_channels)`.
    pub ae_loss_grad: DVector<f32>,
    /// Mean predictor input vector `(num_levels * aligned_channels)`.
    pub pred_input_vec: DVector<f32>,
    /// Analytical predictor MSE gradient vector `(output_size)`.
    pub pred_loss_grad: DVector<f32>,
    pub(crate) ctrl_batch: DMatrix<f32>,
    pub(crate) warm_batch: DMatrix<f32>,
    pub(crate) tgt_batch: DMatrix<f32>,
}

impl CeraTrainerWorkspace {
    /// Fallibly allocates a full zero-allocation training workspace for `model`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn try_for_model(model: &Cera<Autoencoder, Predictor>) -> Result<Self, ClimateError> {
        let cera = CeraWorkspace::try_for_model(model, model.config.batch_size)?;
        let n_rows = cera.latent.nrows();
        let pred_in_dim = cera.predictor_input.ncols();
        Ok(Self {
            cera,
            control_recon: DMatrix::zeros(n_rows, model.config.in_channels),
            warm_latent: DMatrix::zeros(n_rows, model.config.latent_channels),
            warm_recon: DMatrix::zeros(n_rows, model.config.in_channels),
            prediction: DMatrix::zeros(model.config.batch_size, model.config.output_size),
            emd: EmdWorkspace::new(n_rows),
            ae_input: DVector::zeros(model.config.in_channels),
            ae_loss_grad: DVector::zeros(model.config.in_channels),
            pred_input_vec: DVector::zeros(pred_in_dim),
            pred_loss_grad: DVector::zeros(model.config.output_size),
            ctrl_batch: DMatrix::zeros(n_rows, model.config.in_channels),
            warm_batch: DMatrix::zeros(n_rows, model.config.in_channels),
            tgt_batch: DMatrix::zeros(model.config.batch_size, model.config.output_size),
        })
    }
}
