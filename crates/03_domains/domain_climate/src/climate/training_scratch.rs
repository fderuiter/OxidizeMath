//! Zero-allocation `CeraTrainer` execution backed by [`CeraTrainerWorkspace`].

use crate::climate::autoencoder::Autoencoder;
use crate::climate::loss::{
    cera_loss, try_earth_movers_distance_cols_with_workspace, try_mse_loss,
};
use crate::climate::predictor::Predictor;
use crate::climate::training::{
    CeraTrainer, CeraTrainerWorkspace, clip_gradient_norm, compute_prediction_gradients_into,
    compute_reconstruction_gradients_into,
};
use crate::error::ClimateError;
use engine_linalg::DenseMatrix as DMatrix;
use pure_math::pure_math::analysis::optimization::ModelOptimizer as Optimizer;

impl<'a, O: Optimizer<f32>> CeraTrainer<'a, Autoencoder, Predictor, O> {
    #[verified_engine::verified]
    fn forward_and_loss_with_workspace(
        &self,
        control_input_batch: &DMatrix<f32>,
        control_target_batch: &DMatrix<f32>,
        warm_input_batch: &DMatrix<f32>,
        ws: &mut CeraTrainerWorkspace,
    ) -> Result<f32, ClimateError> {
        let cfg = &self.model.config;
        self.model.autoencoder.forward_into(
            control_input_batch,
            &mut ws.cera.autoencoder,
            &mut ws.cera.latent,
            &mut ws.control_recon,
        )?;
        self.model.autoencoder.forward_into(
            warm_input_batch,
            &mut ws.cera.autoencoder,
            &mut ws.warm_latent,
            &mut ws.warm_recon,
        )?;
        self.model.try_reshape_for_predictor_into(
            &ws.cera.latent,
            cfg.batch_size,
            &mut ws.cera.predictor_input,
        )?;
        self.model.predictor.forward_into(
            &ws.cera.predictor_input,
            &mut ws.cera.predictor,
            &mut ws.prediction,
        )?;

        let recon_loss = 0.5
            * (try_mse_loss(control_input_batch, &ws.control_recon)?
                + try_mse_loss(warm_input_batch, &ws.warm_recon)?);
        let pred_loss = try_mse_loss(control_target_batch, &ws.prediction)?;
        let emd_loss = try_earth_movers_distance_cols_with_workspace(
            &ws.cera.latent,
            &ws.warm_latent,
            cfg.aligned_channels,
            &mut ws.emd,
        )?;
        Ok(cera_loss(
            recon_loss,
            pred_loss,
            emd_loss,
            cfg.lambda_pred,
            cfg.lambda_emd,
        ))
    }

    #[verified_engine::verified]
    fn backward_with_workspace(
        &mut self,
        control_input_batch: &DMatrix<f32>,
        control_target_batch: &DMatrix<f32>,
        warm_input_batch: &DMatrix<f32>,
        ws: &mut CeraTrainerWorkspace,
    ) -> Result<(), ClimateError> {
        let cfg = &self.model.config;
        compute_reconstruction_gradients_into(
            control_input_batch,
            &ws.control_recon,
            warm_input_batch,
            &ws.warm_recon,
            cfg.in_channels,
            &mut ws.ae_input,
            &mut ws.ae_loss_grad,
        )?;
        compute_prediction_gradients_into(
            &ws.cera.predictor_input,
            &ws.prediction,
            control_target_batch,
            (ws.cera.predictor_input.ncols(), cfg.output_size),
            cfg.lambda_pred,
            &mut ws.pred_input_vec,
            &mut ws.pred_loss_grad,
        )?;
        clip_gradient_norm(&mut ws.ae_loss_grad, 1.0);
        clip_gradient_norm(&mut ws.pred_loss_grad, 1e-4);

        if ws.ae_input.iter().all(|v| v.is_finite())
            && ws.ae_loss_grad.iter().all(|v| v.is_finite())
        {
            self.model.autoencoder.backward_update_with_workspace(
                &ws.ae_input,
                &ws.ae_loss_grad,
                &mut self.optimizer,
                &mut ws.cera.autoencoder.backward,
            )?;
        }
        if ws.pred_input_vec.iter().all(|v| v.is_finite())
            && ws.pred_loss_grad.iter().all(|v| v.is_finite())
        {
            self.model.predictor.backward_update_with_workspace(
                &ws.pred_input_vec,
                &ws.pred_loss_grad,
                &mut self.optimizer,
                &mut ws.cera.predictor,
            )?;
        }
        Ok(())
    }

    /// Executes a single zero-allocation CERA forward, loss, and backpropagation step on a batch.
    #[verified_engine::verified]
    pub fn train_step_with_workspace(
        &mut self,
        control_input_batch: &DMatrix<f32>,
        control_target_batch: &DMatrix<f32>,
        warm_input_batch: &DMatrix<f32>,
        ws: &mut CeraTrainerWorkspace,
    ) -> Result<f32, ClimateError> {
        let loss = self.forward_and_loss_with_workspace(
            control_input_batch,
            control_target_batch,
            warm_input_batch,
            ws,
        )?;
        self.backward_with_workspace(
            control_input_batch,
            control_target_batch,
            warm_input_batch,
            ws,
        )?;
        Ok(loss)
    }

    /// Runs zero-allocation multi-epoch training using `ws`, writing average epoch losses into `epoch_losses_out`.
    #[verified_engine::verified]
    pub fn train_into(
        &mut self,
        control_inputs: &DMatrix<f32>,
        control_targets: &DMatrix<f32>,
        warm_inputs: &DMatrix<f32>,
        ws: &mut CeraTrainerWorkspace,
        epoch_losses_out: &mut [f32],
    ) -> Result<usize, ClimateError> {
        let batch_size = self.model.config.batch_size;
        let num_levels = self.model.config.num_levels;
        if control_inputs.nrows() == 0 || num_levels == 0 || batch_size == 0 {
            return Ok(0);
        }
        let input_rows =
            batch_size
                .checked_mul(num_levels)
                .ok_or(ClimateError::DimensionOverflow {
                    context: "train_into batch_size * num_levels",
                })?;
        let avail_rows = control_inputs.nrows().min(warm_inputs.nrows());
        let n_batches = (avail_rows / input_rows).min(control_targets.nrows() / batch_size);
        if n_batches == 0 {
            return Ok(0);
        }
        let epochs = self.model.config.epochs.min(epoch_losses_out.len());
        for slot in epoch_losses_out.iter_mut().take(epochs) {
            let mut total_loss = 0.0_f32;
            for i in 0..n_batches {
                let input_start = i * input_rows;
                let target_start = i * batch_size;
                let ctrl_cols = control_inputs.ncols();
                let warm_cols = warm_inputs.ncols();
                let tgt_cols = control_targets.ncols();
                let mut ctrl_batch = core::mem::take(&mut ws.ctrl_batch);
                let mut warm_batch = core::mem::take(&mut ws.warm_batch);
                let mut tgt_batch = core::mem::take(&mut ws.tgt_batch);
                if ctrl_batch.shape() != (input_rows, ctrl_cols)
                    || warm_batch.shape() != (input_rows, warm_cols)
                    || tgt_batch.shape() != (batch_size, tgt_cols)
                {
                    ws.ctrl_batch = ctrl_batch;
                    ws.warm_batch = warm_batch;
                    ws.tgt_batch = tgt_batch;
                    return Err(ClimateError::ShapeMismatch {
                        context: "CeraTrainerWorkspace batch buffer shape mismatch.",
                        expected: (input_rows, ctrl_cols),
                        actual: ws.ctrl_batch.shape(),
                    });
                }
                ctrl_batch.as_mut_slice().copy_from_slice(
                    &control_inputs.as_slice()
                        [input_start * ctrl_cols..(input_start + input_rows) * ctrl_cols],
                );
                warm_batch.as_mut_slice().copy_from_slice(
                    &warm_inputs.as_slice()
                        [input_start * warm_cols..(input_start + input_rows) * warm_cols],
                );
                tgt_batch.as_mut_slice().copy_from_slice(
                    &control_targets.as_slice()
                        [target_start * tgt_cols..(target_start + batch_size) * tgt_cols],
                );
                let step_res =
                    self.train_step_with_workspace(&ctrl_batch, &tgt_batch, &warm_batch, ws);
                ws.ctrl_batch = ctrl_batch;
                ws.warm_batch = warm_batch;
                ws.tgt_batch = tgt_batch;
                total_loss += step_res?;
            }
            *slot = total_loss / (n_batches as f32);
        }
        Ok(epochs)
    }
}

#[cfg(test)]
mod tests {
    use crate::VERIFIED_TEST_LOCK;
    use crate::climate::autoencoder::{
        Autoencoder, AutoencoderWorkspace, ConvBackwardWorkspace, ConvLayer,
    };
    use crate::climate::cera::{Cera, CeraConfig, CeraWorkspace};
    use crate::climate::loss::{
        EmdWorkspace, earth_movers_distance, try_earth_movers_distance_with_workspace,
    };
    use crate::climate::training::{CeraTrainer, CeraTrainerWorkspace};
    use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
    use pure_math::pure_math::analysis::optimization::{SGD, Trainable};
    use verified_engine::engine::VerifiedEngine;

    #[test]
    fn test_autoencoder_and_emd_workspaces_zero_heap_allocations() {
        let _guard = VERIFIED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut ae_ref = Autoencoder::new(2, 3);
        let mut ae_ws_model = Autoencoder::new(2, 3);
        let input = DMatrix::from_fn(8, 2, |r, c| ((r + c) as f32) * 0.125 - 0.3);
        let mut ws = AutoencoderWorkspace::new(&ae_ws_model, 8);
        let mut latent_out = DMatrix::zeros(8, 3);
        let mut recon_out = DMatrix::zeros(8, 2);
        let mut sgd_ref = SGD::new(0.01_f32);
        let mut sgd_ws = SGD::new(0.01_f32);
        let x_vec = DVector::from_vec(vec![0.4_f32, -0.2]);
        let grad_vec = DVector::from_vec(vec![0.05_f32, -0.1]);

        let (ref_lat, ref_rec) = ae_ref.forward(&input);
        let x_dense = engine_linalg::DenseVector::from_vec(x_vec.as_slice().to_vec());
        let grad_dense = engine_linalg::DenseVector::from_vec(grad_vec.as_slice().to_vec());
        ae_ref
            .backward_update(&x_dense, &grad_dense, &mut sgd_ref)
            .expect("ref backward");

        let mut emd_ws = EmdWorkspace::new(8);
        let warm_lat = DMatrix::from_fn(8, 3, |r, c| ((r * 2 + c) as f32) * 0.1);
        let ref_emd = earth_movers_distance(&ref_lat, &warm_lat);

        let (emd_val, metrics) = VerifiedEngine::run_verified(|| {
            ae_ws_model
                .forward_into(&input, &mut ws, &mut latent_out, &mut recon_out)
                .expect("forward_into");
            ae_ws_model
                .backward_update_with_workspace(&x_vec, &grad_vec, &mut sgd_ws, &mut ws.backward)
                .expect("backward_update_with_workspace");
            try_earth_movers_distance_with_workspace(&latent_out, &warm_lat, &mut emd_ws)
                .expect("emd_with_workspace")
        });

        assert_eq!(metrics.heap_allocations, 0);
        assert_eq!(metrics.allocated_bytes, 0);
        assert!(
            (&latent_out - &ref_lat)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max)
                < 1e-6
        );
        assert!(
            (&recon_out - &ref_rec)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max)
                < 1e-6
        );
        assert!((emd_val - ref_emd).abs() < 1e-6);
        assert!(
            (&ae_ws_model.encoder.layers[0].kernel - &ae_ref.encoder.layers[0].kernel)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max)
                < 1e-6
        );
    }

    fn build_cera_zero_alloc_fixture() -> (
        CeraConfig,
        DMatrix<f32>,
        DMatrix<f32>,
        DMatrix<f32>,
        DMatrix<f32>,
    ) {
        let cfg = CeraConfig {
            learning_rate: 0.01,
            lambda_pred: 0.2,
            lambda_emd: 0.1,
            epochs: 2,
            batch_size: 2,
            in_channels: 2,
            latent_channels: 3,
            aligned_channels: 2,
            num_levels: 4,
            output_size: 3,
        };
        let ctrl_in = DMatrix::from_fn(16, 2, |r, c| (r as f32) * 0.05 + (c as f32) * 0.1);
        let warm_in = DMatrix::from_fn(16, 2, |r, c| (r as f32) * 0.05 + 0.5 + (c as f32) * 0.1);
        let ctrl_tgt = DMatrix::from_fn(4, 3, |r, c| ((r + c) as f32) * 0.2);
        let ctrl_head = DMatrix::from_row_slice(
            8,
            ctrl_in.ncols(),
            &ctrl_in.as_slice()[..8 * ctrl_in.ncols()],
        );
        (cfg, ctrl_in, warm_in, ctrl_tgt, ctrl_head)
    }

    #[test]
    fn test_conv_backward_cera_predict_and_trainer_zero_heap_allocations() {
        let _guard = VERIFIED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (cfg, ctrl_in, warm_in, ctrl_tgt, ctrl_head) = build_cera_zero_alloc_fixture();
        let mut model_ref = Cera::new(cfg.clone()).expect("valid CERA");
        let mut model_ws = Cera::new(cfg).expect("valid CERA");

        let ref_losses = CeraTrainer::new(&mut model_ref).train(&ctrl_in, &ctrl_tgt, &warm_in);
        let ref_pred = model_ref.predict(&ctrl_head);

        let mut train_ws = CeraTrainerWorkspace::try_for_model(&model_ws).expect("trainer ws");
        let mut pred_ws = CeraWorkspace::try_for_model(&model_ws, 2).expect("pred ws");
        let mut pred_out = DMatrix::zeros(2, 3);
        let mut losses_out = [0.0_f32; 2];

        let mut conv = ConvLayer::new(2, 3);
        let mut conv_ws = ConvBackwardWorkspace::for_layer(&conv);
        let conv_in = DMatrix::from_element(4, 2, 0.25_f32);
        let conv_grad = DMatrix::from_element(4, 3, -0.1_f32);
        let mut grad_in_out = DMatrix::zeros(4, 2);
        let mut conv_sgd = SGD::new(0.01_f32);

        let (epochs_ran, metrics) = VerifiedEngine::run_verified(|| {
            conv.backward_update_into(
                &conv_in,
                &conv_grad,
                &mut conv_sgd,
                0,
                &mut conv_ws,
                &mut grad_in_out,
            )
            .expect("conv backward_into");
            let n = CeraTrainer::new(&mut model_ws)
                .train_into(
                    &ctrl_in,
                    &ctrl_tgt,
                    &warm_in,
                    &mut train_ws,
                    &mut losses_out,
                )
                .expect("train_into");
            model_ws
                .predict_into(&ctrl_head, &mut pred_ws, &mut pred_out)
                .expect("predict_into");
            n
        });

        assert_eq!(epochs_ran, 2);
        assert_eq!(metrics.heap_allocations, 0);
        assert_eq!(metrics.allocated_bytes, 0);
        assert!((losses_out[0] - ref_losses[0]).abs() < 1e-5);
        assert!((losses_out[1] - ref_losses[1]).abs() < 1e-5);
        assert!(
            (&pred_out - &ref_pred)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max)
                < 1e-5
        );
    }
}
