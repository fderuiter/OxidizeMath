//! Zero-allocation [`ReverseTape`] gradient evaluation for the CERA [`Autoencoder`].

// [cite:engine_symbolic]

use super::{Autoencoder, AutoencoderModel};
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use engine_symbolic::{ReverseTape, SymbolicError, TapeCapacity, TapeSlice, tape_workspace_bytes};
use math_memory::{OwnedByteArena, SolverWorkspace};
use math_scalars::{ComplexField, RealField};
use pure_math::pure_math::analysis::optimization::{
    ModelOptimizer as Optimizer, OptimizationError, ParamType, Trainable,
};

/// Parameter `(weight, bias)` slice handles for the 6-layer CERA [`Autoencoder`] on [`ReverseTape`].
#[derive(Clone, Copy, Debug)]
pub struct AutoencoderTapeHandles {
    /// Per-layer `(kernel, bias)` slices (0..3 encoder, 3..6 decoder) in row-major layout.
    pub params: [(TapeSlice, TapeSlice); 6],
    /// Final linear reconstruction vector slice.
    pub output: TapeSlice,
}

/// Records the 6-layer CERA [`Autoencoder`] onto a `RealField`-generic [`ReverseTape`].
///
/// Layers `0, 1, 3, 4` apply `LeakyReLU(0.01)`, while layer `2` (latent code) and layer `5`
/// (reconstruction output) remain linear.
#[verified_engine::verified]
pub fn record_autoencoder_on_tape<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    layers: &[(&[T], &[T], usize, usize); 6],
    x: &[T],
) -> Result<AutoencoderTapeHandles, SymbolicError> {
    let alpha = <T as ComplexField>::from_f64(0.01);
    let mut cur = tape.push_inputs(x)?;
    let empty = TapeSlice { start: 0, len: 0 };
    let mut params = [(empty, empty); 6];
    for (i, &(w, b, rows, cols)) in layers.iter().enumerate() {
        let w_s = tape.push_inputs(w)?;
        let b_s = tape.push_inputs(b)?;
        params[i] = (w_s, b_s);
        let z_s = tape.linear_row_major(w_s, cur, Some(b_s), rows, cols)?;
        cur = if i != 2 && i != 5 {
            tape.leaky_relu_slice(z_s, alpha)?
        } else {
            z_s
        };
    }
    Ok(AutoencoderTapeHandles {
        params,
        output: cur,
    })
}

impl Autoencoder {
    /// Computes the [`TapeCapacity`] required to differentiate a single column sample through all 6 layers.
    #[must_use]
    #[verified_engine::verified]
    pub fn tape_capacity(&self) -> TapeCapacity {
        let in_dim = self.encoder.layers[0].kernel.ncols();
        let mut vars = in_dim + 16;
        for layer in self.encoder.layers.iter().chain(self.decoder.layers.iter()) {
            vars += layer.kernel.len() + layer.bias.len() + layer.kernel.nrows() * 2;
        }
        TapeCapacity::new(vars, 32)
    }

    /// Evaluates exact `f32` parameter gradients for all 6 layers inside `workspace` with zero heap allocations.
    #[verified_engine::verified]
    pub fn compute_tape_gradients_into<W: SolverWorkspace + ?Sized>(
        &self,
        x: &[f32],
        loss_grad: &[f32],
        workspace: &mut W,
        d_kernels: &mut [&mut [f32]; 6],
        d_biases: &mut [&mut [f32]; 6],
    ) -> Result<(), SymbolicError> {
        let mut tape = ReverseTape::<f32>::new(workspace, self.tape_capacity())?;
        let all_layers = [
            &self.encoder.layers[0],
            &self.encoder.layers[1],
            &self.encoder.layers[2],
            &self.decoder.layers[0],
            &self.decoder.layers[1],
            &self.decoder.layers[2],
        ];
        let specs: [(&[f32], &[f32], usize, usize); 6] = std::array::from_fn(|i| {
            (
                all_layers[i].kernel.as_slice(),
                all_layers[i].bias.as_slice(),
                all_layers[i].kernel.nrows(),
                all_layers[i].kernel.ncols(),
            )
        });
        let handles = record_autoencoder_on_tape(&mut tape, &specs, x)?;
        tape.backward_with_grad(handles.output, loss_grad)?;
        for i in 0..6 {
            d_kernels[i].copy_from_slice(tape.grad_slice(handles.params[i].0)?);
            d_biases[i].copy_from_slice(tape.grad_slice(handles.params[i].1)?);
        }
        Ok(())
    }
}

impl Trainable<f32> for Autoencoder {
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn forward(&self, x: &engine_linalg::DenseVector<f32>) -> engine_linalg::DenseVector<f32> {
        let x_mat = DMatrix::from_row_slice(1, x.len(), x.as_slice());
        let (_, recon) = AutoencoderModel::forward(self, &x_mat);
        engine_linalg::DenseVector::from_slice(recon.as_slice())
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn backward_update(
        &mut self,
        x: &engine_linalg::DenseVector<f32>,
        loss_grad: &engine_linalg::DenseVector<f32>,
        optimizer: &mut dyn Optimizer<f32>,
    ) -> Result<(), OptimizationError> {
        let cap = self.tape_capacity();
        let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f32>(cap))
            .map_err(|e| OptimizationError::InvalidInput {
                reason: e.to_string(),
            })?;
        let shapes: [(usize, usize); 6] = std::array::from_fn(|i| {
            let l = if i < 3 {
                &self.encoder.layers[i]
            } else {
                &self.decoder.layers[i - 3]
            };
            (l.kernel.nrows(), l.kernel.ncols())
        });
        let mut dw: [DMatrix<f32>; 6] =
            std::array::from_fn(|i| DMatrix::zeros(shapes[i].0, shapes[i].1));
        let mut db: [DVector<f32>; 6] = std::array::from_fn(|i| DVector::zeros(shapes[i].0));
        {
            let [w0, w1, w2, w3, w4, w5] = &mut dw;
            let [b0, b1, b2, b3, b4, b5] = &mut db;
            let mut dw_s = [
                w0.as_mut_slice(),
                w1.as_mut_slice(),
                w2.as_mut_slice(),
                w3.as_mut_slice(),
                w4.as_mut_slice(),
                w5.as_mut_slice(),
            ];
            let mut db_s = [
                b0.as_mut_slice(),
                b1.as_mut_slice(),
                b2.as_mut_slice(),
                b3.as_mut_slice(),
                b4.as_mut_slice(),
                b5.as_mut_slice(),
            ];
            self.compute_tape_gradients_into(
                x.as_slice(),
                loss_grad.as_slice(),
                &mut arena,
                &mut dw_s,
                &mut db_s,
            )
            .map_err(|_| OptimizationError::DimensionMismatch {
                expected: shapes[0].1,
                actual: x.len(),
            })?;
        }
        for i in (0..6).rev() {
            let layer = if i < 3 {
                &mut self.encoder.layers[i]
            } else {
                &mut self.decoder.layers[i - 3]
            };
            optimizer.update_slice(
                (i, ParamType::Weight),
                layer.kernel.shape(),
                layer.kernel.as_mut_slice(),
                dw[i].as_slice(),
            )?;
            optimizer.update_slice(
                (i, ParamType::Bias),
                (layer.bias.len(), 1),
                layer.bias.as_mut_slice(),
                db[i].as_slice(),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::climate::autoencoder::{ConvLayer, Decoder, Encoder};
    use verified_engine::engine::VerifiedEngine;

    fn eval_autoencoder_f64(
        x: &[f64],
        seed: &[f64],
        w_f64: &[Vec<f64>; 6],
        b_f64: &[Vec<f64>; 6],
        shapes: &[(usize, usize); 6],
        w0_override: &[f64],
    ) -> f64 {
        let mut cur = x.to_vec();
        for i in 0..6 {
            let w = if i == 0 { w0_override } else { &w_f64[i] };
            let (rows, cols) = shapes[i];
            let w_view = math_scalars::MatrixView::new(w, rows, cols);
            let mut next = b_f64[i].clone();
            for (c, &xc) in cur.iter().enumerate().take(cols) {
                for (r, nr) in next.iter_mut().enumerate().take(rows) {
                    *nr += w_view[math_scalars::RowCol::new(r, c)] * xc;
                }
            }
            if i != 2 && i != 5 {
                for v in &mut next {
                    if *v < 0.0 {
                        *v *= 0.01;
                    }
                }
            }
            cur = next;
        }
        cur[0] * seed[0] + cur[1] * seed[1]
    }

    fn sample_autoencoder() -> Autoencoder {
        let mut rng = oxidize_core::rng::OxidizeRng::default().with_stream(42);
        Autoencoder::new_from_components(
            Encoder {
                layers: [
                    ConvLayer::new_with_rng(2, 4, &mut rng),
                    ConvLayer::new_with_rng(4, 4, &mut rng),
                    ConvLayer::new_with_rng(4, 3, &mut rng),
                ],
            },
            Decoder {
                layers: [
                    ConvLayer::new_with_rng(3, 4, &mut rng),
                    ConvLayer::new_with_rng(4, 4, &mut rng),
                    ConvLayer::new_with_rng(4, 2, &mut rng),
                ],
            },
        )
    }

    #[test]
    fn autoencoder_reverse_tape_gradient_parity_and_zero_alloc() {
        let ae = sample_autoencoder();
        let refs = [
            &ae.encoder.layers[0],
            &ae.encoder.layers[1],
            &ae.encoder.layers[2],
            &ae.decoder.layers[0],
            &ae.decoder.layers[1],
            &ae.decoder.layers[2],
        ];
        let shapes: [(usize, usize); 6] =
            std::array::from_fn(|i| (refs[i].kernel.nrows(), refs[i].kernel.ncols()));
        let w_f64: [Vec<f64>; 6] =
            std::array::from_fn(|i| refs[i].kernel.iter().map(|&v| f64::from(v)).collect());
        let b_f64: [Vec<f64>; 6] =
            std::array::from_fn(|i| refs[i].bias.iter().map(|&v| f64::from(v)).collect());

        let (x, seed) = ([0.75_f64, -0.45], [0.3_f64, -0.6]);
        let cap = ae.tape_capacity();
        let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap))
            .expect("arena alloc");
        let mut grad_w0 = vec![0.0_f64; w_f64[0].len()];

        let _guard = crate::VERIFIED_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (_, metrics) = VerifiedEngine::run_verified(|| {
            let mut tape = ReverseTape::<f64>::new(&mut arena, cap).expect("tape");
            let specs: [(&[f64], &[f64], usize, usize); 6] = std::array::from_fn(|i| {
                (
                    w_f64[i].as_slice(),
                    b_f64[i].as_slice(),
                    shapes[i].0,
                    shapes[i].1,
                )
            });
            let handles = record_autoencoder_on_tape(&mut tape, &specs, &x).expect("forward");
            tape.backward_with_grad(handles.output, &seed)
                .expect("backward");
            grad_w0.copy_from_slice(tape.grad_slice(handles.params[0].0).expect("grad w0"));
        });
        assert_eq!(metrics.heap_allocations, 0);

        let eps = 1e-6_f64;
        for (idx, &ad) in grad_w0.iter().enumerate() {
            let (mut wp, mut wm) = (w_f64[0].clone(), w_f64[0].clone());
            wp[idx] += eps;
            wm[idx] -= eps;
            let lp = eval_autoencoder_f64(&x, &seed, &w_f64, &b_f64, &shapes, &wp);
            let lm = eval_autoencoder_f64(&x, &seed, &w_f64, &b_f64, &shapes, &wm);
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ad - fd).abs() / fd.abs().max(1e-12);
            assert!(rel < 1e-6, "autoencoder w0[{idx}] rel_err = {rel:e}");
        }
    }
}
