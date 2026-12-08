//! First-order stochastic and adaptive gradient optimizers ([`SGD`], [`Adam`], [`Optimizer`]).

use super::OptimizationError;
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector, RealField, Vec2 as Vector2};
use std::collections::HashMap;

#[path = "first_order_impls.rs"]
mod first_order_impls;
use first_order_impls::validate_positive_lr;

#[doc = include_str!("../../../../../../../docs/math_specs/snippets/opt_optimizer.md")]
pub trait Optimizer<T: RealField + Copy, Key = u64> {
    /// Computes `update_matrix` (update matrix).
    fn update_matrix(
        &mut self,
        key: Key,
        param: &mut DMatrix<T>,
        grad: &DMatrix<T>,
    ) -> Result<(), OptimizationError>;
    /// Computes `update_vector` (update vector).
    fn update_vector(
        &mut self,
        key: Key,
        param: &mut DVector<T>,
        grad: &DVector<T>,
    ) -> Result<(), OptimizationError>;
    /// Updates a flat parameter slice of `shape` in-place using `grad`.
    fn update_slice(
        &mut self,
        key: Key,
        shape: (usize, usize),
        param: &mut [T],
        grad: &[T],
    ) -> Result<(), OptimizationError> {
        let mut mat = DMatrix::from_row_slice(shape.0, shape.1, param);
        let grad_mat = DMatrix::from_row_slice(shape.0, shape.1, grad);
        self.update_matrix(key, &mut mat, &grad_mat)?;
        param.copy_from_slice(mat.as_slice());
        Ok(())
    }
}

#[doc = include_str!("../../../../../../../docs/math_specs/snippets/opt_sgd.md")]
pub struct SGD<T> {
    /// Value for `learning_rate` (learning rate).
    pub learning_rate: T,
}

impl<T: RealField + Copy> SGD<T> {
    /// Constructs a stochastic gradient descent optimizer with step size `learning_rate`.
    #[verified_engine::verified]
    pub fn new(learning_rate: T) -> Self {
        Self { learning_rate }
    }
}

/// Data structure `AdamState` representing AdamState state.
pub struct AdamState<T> {
    /// Value for `m` (m).
    pub m: DMatrix<T>,
    /// Value for `v` (v).
    pub v: DMatrix<T>,
    /// Value for `t` (t).
    pub t: i32,
}

/// Zero-allocation stack moment accumulators for 2D `Adam` parameter updates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamState2D<T> {
    /// First moment (exponentially decaying gradient mean).
    pub m: Vector2<T>,
    /// Second raw moment (exponentially decaying uncentered gradient variance).
    pub v: Vector2<T>,
    /// 1-indexed optimization step counter.
    pub t: i32,
}

impl<T: RealField + Copy> Default for AdamState2D<T> {
    #[verified_engine::verified]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: RealField + Copy> AdamState2D<T> {
    /// Creates a zeroed 2D Adam moment accumulator on the stack.
    #[verified_engine::verified]
    pub fn new() -> Self {
        Self {
            m: Vector2::zeros(),
            v: Vector2::zeros(),
            t: 0,
        }
    }
}

#[doc = include_str!("../../../../../../../docs/math_specs/snippets/opt_adam.md")]
pub struct Adam<T, Key>
where
    Key: Eq + std::hash::Hash,
{
    /// Value for `learning_rate` (learning rate).
    pub learning_rate: T,
    /// Value for `beta1` (beta1).
    pub beta1: T,
    /// Value for `beta2` (beta2).
    pub beta2: T,
    /// Value for `epsilon` (epsilon).
    pub epsilon: T,
    /// Value for `states` (states).
    pub states: HashMap<Key, AdamState<T>>,
}

impl<T: RealField + Copy, Key> Adam<T, Key>
where
    Key: Eq + std::hash::Hash + Clone,
{
    /// Constructs an `Adam` optimizer with default moments ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$).
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(lr: T) -> Result<Self, OptimizationError> {
        validate_positive_lr(lr)?;
        Ok(Self {
            learning_rate: lr,
            beta1: T::from_f64(0.9),
            beta2: T::from_f64(0.999),
            epsilon: T::from_f64(1e-8),
            states: HashMap::new(),
        })
    }

    /// Returns or initializes zeroed first/second moment accumulators for parameter `key`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn get_state(&mut self, key: Key, shape: (usize, usize)) -> &mut AdamState<T> {
        self.states.entry(key).or_insert_with(|| AdamState {
            m: DMatrix::zeros(shape.0, shape.1),
            v: DMatrix::zeros(shape.0, shape.1),
            t: 0,
        })
    }
}

/// Identifies the type of parameter being updated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParamType {
    /// Variant `Weight` (Weight).
    Weight,
    /// Variant `Bias` (Bias).
    Bias,
}

#[doc = include_str!("../../../../../../../docs/math_specs/snippets/opt_model_opt.md")]
pub trait ModelOptimizer<T: RealField + Copy>: Optimizer<T, (usize, ParamType)> {}

impl<T: RealField + Copy, O> ModelOptimizer<T> for O where O: Optimizer<T, (usize, ParamType)> {}

/// Defines a Trainable Model that can perform forward passes and handle backpropagation.
pub trait Trainable<T: math_scalars::RealField + Copy = f64> {
    /// Returns the expected input feature dimension when known statically or from layer weights.
    #[inline]
    fn input_dim(&self) -> Option<usize> {
        None
    }

    /// Performs a forward pass through the network and returns pre-softmax logits.
    #[verified_engine::verified]
    fn forward(&self, x: &math_scalars::DenseVector<T>) -> math_scalars::DenseVector<T>;

    /// Performs the backward pass and updates parameters via `optimizer`.
    #[verified_engine::verified]
    fn backward_update(
        &mut self,
        x: &math_scalars::DenseVector<T>,
        loss_grad: &math_scalars::DenseVector<T>,
        optimizer: &mut dyn ModelOptimizer<T>,
    ) -> Result<(), OptimizationError>;
}

// [cite:pure_math]
