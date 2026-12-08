//! Zero-allocation forward and backward operations backed by `domain_climate` scratch workspaces.

use crate::climate::autoencoder::{Autoencoder, ConvLayer, Decoder, Encoder, leaky_relu};
use crate::climate::predictor::Predictor;
use crate::climate::tensor_ops::try_conv1d_into;
use crate::climate::workspace::{
    AutoencoderBackwardWorkspace, AutoencoderWorkspace, ConvBackwardWorkspace, DecoderWorkspace,
    EncoderWorkspace, PredictorWorkspace,
};
use crate::error::ClimateError;
use engine_linalg::nalgebra::{DMatrix, DVector, Dyn, Matrix, Storage};
use pure_math::pure_math::analysis::optimization::{ModelOptimizer as Optimizer, ParamType};

#[verified_engine::verified]
fn matvec_bias_into(
    kernel: &DMatrix<f32>,
    x: &DVector<f32>,
    bias: &DVector<f32>,
    out: &mut DVector<f32>,
) -> Result<(), ClimateError> {
    if x.len() != kernel.ncols() {
        return Err(ClimateError::ChannelMismatch {
            context: "Vector input length must match kernel input channels.",
            expected: kernel.ncols(),
            actual: x.len(),
        });
    }
    if bias.len() != kernel.nrows() || out.len() != kernel.nrows() {
        return Err(ClimateError::ChannelMismatch {
            context: "Vector output/bias length must match kernel output channels.",
            expected: kernel.nrows(),
            actual: out.len(),
        });
    }
    out.copy_from(bias);
    for c in 0..kernel.ncols() {
        let xc = x[c];
        for r in 0..kernel.nrows() {
            out[r] += kernel[(r, c)] * xc;
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn outer_product_into(
    d_z: &DVector<f32>,
    a_prev: &DVector<f32>,
    out: &mut DMatrix<f32>,
) -> Result<(), ClimateError> {
    let expected = (d_z.len(), a_prev.len());
    if out.shape() != expected {
        return Err(ClimateError::ShapeMismatch {
            context: "Outer-product gradient matrix shape mismatch.",
            expected,
            actual: out.shape(),
        });
    }
    for c in 0..a_prev.len() {
        let ac = a_prev[c];
        for r in 0..d_z.len() {
            out[(r, c)] = d_z[r] * ac;
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn matvec_tr_leaky_into(
    kernel: &DMatrix<f32>,
    d_z: &DVector<f32>,
    z_prev: Option<&DVector<f32>>,
    out: &mut DVector<f32>,
) -> Result<(), ClimateError> {
    if kernel.nrows() != d_z.len() || kernel.ncols() != out.len() {
        return Err(ClimateError::ChannelMismatch {
            context: "Transposed kernel dimensions must match upstream gradient length.",
            expected: kernel.nrows(),
            actual: d_z.len(),
        });
    }
    for c in 0..kernel.ncols() {
        let mut acc = 0.0_f32;
        for r in 0..kernel.nrows() {
            acc += kernel[(r, c)] * d_z[r];
        }
        if let Some(zp) = z_prev
            && zp[c] < 0.0
        {
            acc *= 0.01;
        }
        out[c] = acc;
    }
    Ok(())
}

impl ConvLayer {
    /// Zero-allocation analytical backward pass and parameter update writing `dX` into `grad_input_out`.
    #[verified_engine::verified]
    pub fn backward_update_into<O: Optimizer<f32>>(
        &mut self,
        input: &DMatrix<f32>,
        loss_grad: &DMatrix<f32>,
        optimizer: &mut O,
        layer_idx: usize,
        ws: &mut ConvBackwardWorkspace,
        grad_input_out: &mut DMatrix<f32>,
    ) -> Result<(), ClimateError> {
        let n_samples = input.nrows();
        let in_ch = self.kernel.ncols();
        let out_ch = self.kernel.nrows();
        if input.ncols() != in_ch || loss_grad.ncols() != out_ch || loss_grad.nrows() != n_samples {
            return Err(ClimateError::ShapeMismatch {
                context: "ConvLayer::backward_update_into input/loss_grad shape mismatch.",
                expected: (n_samples, out_ch),
                actual: loss_grad.shape(),
            });
        }
        if grad_input_out.shape() != (n_samples, in_ch) || ws.grad_w.shape() != (out_ch, in_ch) {
            return Err(ClimateError::ShapeMismatch {
                context: "ConvLayer::backward_update_into workspace shape mismatch.",
                expected: (n_samples, in_ch),
                actual: grad_input_out.shape(),
            });
        }
        if n_samples == 0 {
            return Ok(());
        }
        let inv_n = 1.0 / (n_samples as f32);
        for c in 0..in_ch {
            for r in 0..n_samples {
                let mut acc = 0.0_f32;
                for o in 0..out_ch {
                    acc += loss_grad[(r, o)] * self.kernel[(o, c)];
                }
                grad_input_out[(r, c)] = acc;
            }
            for o in 0..out_ch {
                let mut acc_w = 0.0_f32;
                for r in 0..n_samples {
                    acc_w += loss_grad[(r, o)] * input[(r, c)];
                }
                ws.grad_w[(o, c)] = acc_w * inv_n;
            }
        }
        for o in 0..out_ch {
            let mut acc_b = 0.0_f32;
            for r in 0..n_samples {
                acc_b += loss_grad[(r, o)];
            }
            ws.grad_b[o] = acc_b * inv_n;
        }
        if ws.grad_w.iter().all(|v| v.is_finite()) && ws.grad_b.iter().all(|v| v.is_finite()) {
            optimizer.update_slice(
                (layer_idx, ParamType::Weight),
                self.kernel.shape(),
                self.kernel.as_mut_slice(),
                ws.grad_w.as_slice(),
            )?;
            optimizer.update_slice(
                (layer_idx, ParamType::Bias),
                (self.bias.len(), 1),
                self.bias.as_mut_slice(),
                ws.grad_b.as_slice(),
            )?;
        }
        Ok(())
    }
}

impl Encoder {
    /// Zero-allocation forward pass writing latent codes into `output` using `ws`.
    #[verified_engine::verified]
    pub fn forward_into<S: Storage<f32, Dyn, Dyn>>(
        &self,
        input: &Matrix<f32, Dyn, Dyn, S>,
        ws: &mut EncoderWorkspace,
        output: &mut DMatrix<f32>,
    ) -> Result<(), ClimateError> {
        try_conv1d_into(
            input,
            &self.layers[0].kernel,
            &self.layers[0].bias,
            &mut ws.hidden0,
        )?;
        leaky_relu(&mut ws.hidden0, 0.01);
        try_conv1d_into(
            &ws.hidden0,
            &self.layers[1].kernel,
            &self.layers[1].bias,
            &mut ws.hidden1,
        )?;
        leaky_relu(&mut ws.hidden1, 0.01);
        try_conv1d_into(
            &ws.hidden1,
            &self.layers[2].kernel,
            &self.layers[2].bias,
            output,
        )
    }
}

impl Decoder {
    /// Zero-allocation forward pass writing reconstructed profiles into `output` using `ws`.
    #[verified_engine::verified]
    pub fn forward_into<S: Storage<f32, Dyn, Dyn>>(
        &self,
        latent: &Matrix<f32, Dyn, Dyn, S>,
        ws: &mut DecoderWorkspace,
        output: &mut DMatrix<f32>,
    ) -> Result<(), ClimateError> {
        try_conv1d_into(
            latent,
            &self.layers[0].kernel,
            &self.layers[0].bias,
            &mut ws.hidden0,
        )?;
        leaky_relu(&mut ws.hidden0, 0.01);
        try_conv1d_into(
            &ws.hidden0,
            &self.layers[1].kernel,
            &self.layers[1].bias,
            &mut ws.hidden1,
        )?;
        leaky_relu(&mut ws.hidden1, 0.01);
        try_conv1d_into(
            &ws.hidden1,
            &self.layers[2].kernel,
            &self.layers[2].bias,
            output,
        )
    }
}

impl Autoencoder {
    /// Zero-allocation encode pass writing latent features into `latent_out`.
    #[verified_engine::verified]
    pub fn encode_into<S: Storage<f32, Dyn, Dyn>>(
        &self,
        input: &Matrix<f32, Dyn, Dyn, S>,
        ws: &mut AutoencoderWorkspace,
        latent_out: &mut DMatrix<f32>,
    ) -> Result<(), ClimateError> {
        self.encoder
            .forward_into(input, &mut ws.encoder, latent_out)
    }

    /// Zero-allocation forward pass writing `(latent_out, recon_out)` using `ws`.
    #[verified_engine::verified]
    pub fn forward_into<S: Storage<f32, Dyn, Dyn>>(
        &self,
        input: &Matrix<f32, Dyn, Dyn, S>,
        ws: &mut AutoencoderWorkspace,
        latent_out: &mut DMatrix<f32>,
        recon_out: &mut DMatrix<f32>,
    ) -> Result<(), ClimateError> {
        self.encoder
            .forward_into(input, &mut ws.encoder, latent_out)?;
        self.decoder
            .forward_into(latent_out, &mut ws.decoder, recon_out)
    }

    /// Zero-allocation 6-layer analytical backpropagation step using `ws`.
    #[verified_engine::verified]
    pub fn backward_update_with_workspace(
        &mut self,
        x: &DVector<f32>,
        loss_grad: &DVector<f32>,
        optimizer: &mut dyn Optimizer<f32>,
        ws: &mut AutoencoderBackwardWorkspace,
    ) -> Result<(), ClimateError> {
        if x.len() != ws.activations[0].len() || loss_grad.len() != ws.grad_z[5].len() {
            return Err(ClimateError::ChannelMismatch {
                context: "Autoencoder::backward_update_with_workspace vector length mismatch.",
                expected: ws.activations[0].len(),
                actual: x.len(),
            });
        }
        ws.activations[0].copy_from(x);
        for i in 0..6 {
            let layer = if i < 3 {
                &self.encoder.layers[i]
            } else {
                &self.decoder.layers[i - 3]
            };
            let (prev_slice, next_slice) = ws.activations.split_at_mut(i + 1);
            matvec_bias_into(&layer.kernel, &prev_slice[i], &layer.bias, &mut ws.zs[i])?;
            next_slice[0].copy_from(&ws.zs[i]);
            if i != 2 && i != 5 {
                for v in next_slice[0].iter_mut() {
                    if *v < 0.0 {
                        *v *= 0.01;
                    }
                }
            }
        }
        ws.grad_z[5].copy_from(loss_grad);
        for i in (0..6).rev() {
            outer_product_into(&ws.grad_z[i], &ws.activations[i], &mut ws.grad_w[i])?;
            let layer = if i < 3 {
                &mut self.encoder.layers[i]
            } else {
                &mut self.decoder.layers[i - 3]
            };
            if i > 0 {
                let (head, tail) = ws.grad_z.split_at_mut(i);
                let z_prev = (i - 1 != 2).then_some(&ws.zs[i - 1]);
                matvec_tr_leaky_into(&layer.kernel, &tail[0], z_prev, &mut head[i - 1])?;
            }
            optimizer.update_slice(
                (i, ParamType::Weight),
                layer.kernel.shape(),
                layer.kernel.as_mut_slice(),
                ws.grad_w[i].as_slice(),
            )?;
            optimizer.update_slice(
                (i, ParamType::Bias),
                (layer.bias.len(), 1),
                layer.bias.as_mut_slice(),
                ws.grad_z[i].as_slice(),
            )?;
        }
        Ok(())
    }
}

impl Predictor {
    /// Zero-allocation forward pass writing predictions into `output` using `ws`.
    #[verified_engine::verified]
    pub fn forward_into<S: Storage<f32, Dyn, Dyn>>(
        &self,
        input: &Matrix<f32, Dyn, Dyn, S>,
        ws: &mut PredictorWorkspace,
        output: &mut DMatrix<f32>,
    ) -> Result<(), ClimateError> {
        try_conv1d_into(
            input,
            &self.layers[0].kernel,
            &self.layers[0].bias,
            &mut ws.hidden[0],
        )?;
        leaky_relu(&mut ws.hidden[0], 0.01);
        for i in 1..4 {
            let (prev_h, next_h) = ws.hidden.split_at_mut(i);
            try_conv1d_into(
                &prev_h[i - 1],
                &self.layers[i].kernel,
                &self.layers[i].bias,
                &mut next_h[0],
            )?;
            leaky_relu(&mut next_h[0], 0.01);
        }
        try_conv1d_into(
            &ws.hidden[3],
            &self.layers[4].kernel,
            &self.layers[4].bias,
            output,
        )
    }

    /// Zero-allocation 5-layer analytical backpropagation step using `ws`.
    #[verified_engine::verified]
    pub fn backward_update_with_workspace(
        &mut self,
        x: &DVector<f32>,
        loss_grad: &DVector<f32>,
        optimizer: &mut dyn Optimizer<f32>,
        ws: &mut PredictorWorkspace,
    ) -> Result<(), ClimateError> {
        if x.len() != ws.activations[0].len() || loss_grad.len() != ws.grad_z[4].len() {
            return Err(ClimateError::ChannelMismatch {
                context: "Predictor::backward_update_with_workspace vector length mismatch.",
                expected: ws.activations[0].len(),
                actual: x.len(),
            });
        }
        ws.activations[0].copy_from(x);
        for (i, layer) in self.layers.iter().enumerate() {
            let (prev_slice, next_slice) = ws.activations.split_at_mut(i + 1);
            matvec_bias_into(&layer.kernel, &prev_slice[i], &layer.bias, &mut ws.zs[i])?;
            next_slice[0].copy_from(&ws.zs[i]);
            if i < self.layers.len() - 1 {
                for v in next_slice[0].iter_mut() {
                    if *v < 0.0 {
                        *v *= 0.01;
                    }
                }
            }
        }
        ws.grad_z[4].copy_from(loss_grad);
        for i in (0..self.layers.len()).rev() {
            outer_product_into(&ws.grad_z[i], &ws.activations[i], &mut ws.grad_w[i])?;
            let layer = &mut self.layers[i];
            optimizer.update_slice(
                (i, ParamType::Weight),
                layer.kernel.shape(),
                layer.kernel.as_mut_slice(),
                ws.grad_w[i].as_slice(),
            )?;
            optimizer.update_slice(
                (i, ParamType::Bias),
                (layer.bias.len(), 1),
                layer.bias.as_mut_slice(),
                ws.grad_z[i].as_slice(),
            )?;
            if i > 0 {
                let (head, tail) = ws.grad_z.split_at_mut(i);
                matvec_tr_leaky_into(
                    &layer.kernel,
                    &tail[0],
                    Some(&ws.zs[i - 1]),
                    &mut head[i - 1],
                )?;
            }
        }
        Ok(())
    }
}
