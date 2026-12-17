//! Zero-allocation [`ReverseTape`] gradient evaluation for the CERA [`Predictor`] MLP.

// [cite:engine_symbolic]

use super::{Predictor, PredictorModel};
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use engine_symbolic::{ReverseTape, SymbolicError, TapeCapacity, TapeSlice, tape_workspace_bytes};
use math_memory::{OwnedByteArena, SolverWorkspace};
use math_scalars::{ComplexField, RealField};
use pure_math::pure_math::analysis::optimization::{
    ModelOptimizer as Optimizer, OptimizationError, ParamType, Trainable,
};

/// Parameter `(weight, bias)` slice handles for the 5-layer CERA [`Predictor`] on [`ReverseTape`].
#[derive(Clone, Copy, Debug)]
pub struct PredictorTapeHandles {
    /// Per-layer `(kernel, bias)` slices in row-major layout.
    pub params: [(TapeSlice, TapeSlice); 5],
    /// Final linear output vector slice.
    pub output: TapeSlice,
}

/// Records the 5-layer Leaky-ReLU ($\alpha = 0.01$) [`Predictor`] onto a `RealField`-generic [`ReverseTape`].
#[verified_engine::verified]
pub fn record_predictor_on_tape<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    layers: &[(&[T], &[T], usize, usize); 5],
    x: &[T],
) -> Result<PredictorTapeHandles, SymbolicError> {
    let alpha = <T as ComplexField>::from_f64(0.01);
    let mut cur = tape.push_inputs(x)?;
    let empty = TapeSlice { start: 0, len: 0 };
    let mut params = [(empty, empty); 5];
    for (i, &(w, b, rows, cols)) in layers.iter().enumerate() {
        let w_s = tape.push_inputs(w)?;
        let b_s = tape.push_inputs(b)?;
        params[i] = (w_s, b_s);
        let z_s = tape.linear_row_major(w_s, cur, Some(b_s), rows, cols)?;
        cur = if i + 1 < layers.len() {
            tape.leaky_relu_slice(z_s, alpha)?
        } else {
            z_s
        };
    }
    Ok(PredictorTapeHandles {
        params,
        output: cur,
    })
}

impl Predictor {
    /// Computes the [`TapeCapacity`] needed to differentiate one sample through all 5 layers.
    #[must_use]
    #[verified_engine::verified]
    pub fn tape_capacity(&self) -> TapeCapacity {
        let in_dim = self.layers[0].kernel.ncols();
        let mut vars = in_dim + 16;
        for layer in &self.layers {
            vars += layer.kernel.len() + layer.bias.len() + layer.kernel.nrows() * 2;
        }
        TapeCapacity::new(vars, 32)
    }

    /// Evaluates exact `f32` parameter gradients for all 5 layers inside `workspace` with zero heap allocations.
    #[verified_engine::verified]
    pub fn compute_tape_gradients_into<W: SolverWorkspace + ?Sized>(
        &self,
        x: &[f32],
        loss_grad: &[f32],
        workspace: &mut W,
        d_kernels: &mut [&mut [f32]; 5],
        d_biases: &mut [&mut [f32]; 5],
    ) -> Result<(), SymbolicError> {
        let mut tape = ReverseTape::<f32>::new(workspace, self.tape_capacity())?;
        let specs = [
            (
                self.layers[0].kernel.as_slice(),
                self.layers[0].bias.as_slice(),
                self.layers[0].kernel.nrows(),
                self.layers[0].kernel.ncols(),
            ),
            (
                self.layers[1].kernel.as_slice(),
                self.layers[1].bias.as_slice(),
                self.layers[1].kernel.nrows(),
                self.layers[1].kernel.ncols(),
            ),
            (
                self.layers[2].kernel.as_slice(),
                self.layers[2].bias.as_slice(),
                self.layers[2].kernel.nrows(),
                self.layers[2].kernel.ncols(),
            ),
            (
                self.layers[3].kernel.as_slice(),
                self.layers[3].bias.as_slice(),
                self.layers[3].kernel.nrows(),
                self.layers[3].kernel.ncols(),
            ),
            (
                self.layers[4].kernel.as_slice(),
                self.layers[4].bias.as_slice(),
                self.layers[4].kernel.nrows(),
                self.layers[4].kernel.ncols(),
            ),
        ];
        let handles = record_predictor_on_tape(&mut tape, &specs, x)?;
        tape.backward_with_grad(handles.output, loss_grad)?;
        for i in 0..5 {
            d_kernels[i].copy_from_slice(tape.grad_slice(handles.params[i].0)?);
            d_biases[i].copy_from_slice(tape.grad_slice(handles.params[i].1)?);
        }
        Ok(())
    }
}

impl Trainable<f32> for Predictor {
    #[verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn forward(&self, x: &engine_linalg::DenseVector<f32>) -> engine_linalg::DenseVector<f32> {
        let x_mat = DMatrix::from_row_slice(1, x.len(), x.as_slice());
        let out = PredictorModel::forward(self, &x_mat);
        engine_linalg::DenseVector::from_slice(out.as_slice())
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
        let mut dw: [DMatrix<f32>; 5] = std::array::from_fn(|i| {
            DMatrix::zeros(self.layers[i].kernel.nrows(), self.layers[i].kernel.ncols())
        });
        let mut db: [DVector<f32>; 5] =
            std::array::from_fn(|i| DVector::zeros(self.layers[i].bias.len()));
        {
            let [w0, w1, w2, w3, w4] = &mut dw;
            let [b0, b1, b2, b3, b4] = &mut db;
            let mut dw_slices = [
                w0.as_mut_slice(),
                w1.as_mut_slice(),
                w2.as_mut_slice(),
                w3.as_mut_slice(),
                w4.as_mut_slice(),
            ];
            let mut db_slices = [
                b0.as_mut_slice(),
                b1.as_mut_slice(),
                b2.as_mut_slice(),
                b3.as_mut_slice(),
                b4.as_mut_slice(),
            ];
            self.compute_tape_gradients_into(
                x.as_slice(),
                loss_grad.as_slice(),
                &mut arena,
                &mut dw_slices,
                &mut db_slices,
            )
            .map_err(|_| OptimizationError::DimensionMismatch {
                expected: self.layers[0].kernel.ncols(),
                actual: x.len(),
            })?;
        }
        for i in (0..5).rev() {
            optimizer.update_slice(
                (i, ParamType::Weight),
                self.layers[i].kernel.shape(),
                self.layers[i].kernel.as_mut_slice(),
                dw[i].as_slice(),
            )?;
            optimizer.update_slice(
                (i, ParamType::Bias),
                (self.layers[i].bias.len(), 1),
                self.layers[i].bias.as_mut_slice(),
                db[i].as_slice(),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::climate::autoencoder::ConvLayer;
    use verified_engine::engine::VerifiedEngine;

    fn eval_predictor_f64(
        x: &[f64],
        seed: &[f64],
        w_f64: &[Vec<f64>; 5],
        b_f64: &[Vec<f64>; 5],
        shapes: &[(usize, usize); 5],
        w0_override: &[f64],
    ) -> f64 {
        let mut cur = x.to_vec();
        for i in 0..5 {
            let w = if i == 0 { w0_override } else { &w_f64[i] };
            let (rows, cols) = shapes[i];
            let w_view = math_scalars::MatrixView::new(w, rows, cols);
            let mut next = b_f64[i].clone();
            for (c, &xc) in cur.iter().enumerate().take(cols) {
                for (r, nr) in next.iter_mut().enumerate().take(rows) {
                    *nr += w_view[math_scalars::RowCol::new(r, c)] * xc;
                }
            }
            if i < 4 {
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

    fn sample_predictor() -> Predictor {
        let mut rng = oxidize_core::rng::OxidizeRng::default().with_stream(77);
        Predictor::new_from_layers([
            ConvLayer::new_with_rng(3, 4, &mut rng),
            ConvLayer::new_with_rng(4, 4, &mut rng),
            ConvLayer::new_with_rng(4, 4, &mut rng),
            ConvLayer::new_with_rng(4, 4, &mut rng),
            ConvLayer::new_with_rng(4, 2, &mut rng),
        ])
    }

    #[test]
    fn predictor_reverse_tape_gradient_parity_and_zero_alloc() {
        let predictor = sample_predictor();
        let shapes: [(usize, usize); 5] = std::array::from_fn(|i| {
            (
                predictor.layers[i].kernel.nrows(),
                predictor.layers[i].kernel.ncols(),
            )
        });
        let w_f64: [Vec<f64>; 5] = std::array::from_fn(|i| {
            predictor.layers[i]
                .kernel
                .iter()
                .map(|&v| f64::from(v))
                .collect()
        });
        let b_f64: [Vec<f64>; 5] = std::array::from_fn(|i| {
            predictor.layers[i]
                .bias
                .iter()
                .map(|&v| f64::from(v))
                .collect()
        });
        let (x, seed) = ([0.65_f64, -0.35, 0.8], [0.5_f64, -0.4]);
        let cap = predictor.tape_capacity();
        let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap))
            .expect("arena alloc");
        let mut grad_w0 = vec![0.0_f64; w_f64[0].len()];

        let _guard = crate::VERIFIED_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (_, metrics) = VerifiedEngine::run_verified(|| {
            let mut tape = ReverseTape::<f64>::new(&mut arena, cap).expect("tape");
            let specs: [(&[f64], &[f64], usize, usize); 5] = std::array::from_fn(|i| {
                (
                    w_f64[i].as_slice(),
                    b_f64[i].as_slice(),
                    shapes[i].0,
                    shapes[i].1,
                )
            });
            let handles = record_predictor_on_tape(&mut tape, &specs, &x).expect("forward");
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
            let lp = eval_predictor_f64(&x, &seed, &w_f64, &b_f64, &shapes, &wp);
            let lm = eval_predictor_f64(&x, &seed, &w_f64, &b_f64, &shapes, &wm);
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ad - fd).abs() / fd.abs().max(1e-12);
            assert!(rel < 1e-6, "predictor w0[{idx}] rel_err = {rel:e}");
        }
    }
}
