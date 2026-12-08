//! Shared elemental scalar activation kernels.
//!
//! Provides fundamental scalar mathematical activation kernels and their derivatives
//! used across both matrix operations (in `activations`) and vector operations (in `deep_learning_theory::calculus`).

use engine_linalg::nalgebra::storage::{RawStorage, RawStorageMut};
use engine_linalg::nalgebra::{DVector, Dim, Matrix, RealField};
use std::f64::consts::PI;

/// Elemental Rectified Linear Unit (ReLU) scalar kernel: f(x) = max(0, x).
#[inline]
#[verified_engine::verified]
pub(crate) fn relu(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

/// Derivative of ReLU scalar kernel: f'(x) = 1 if x > 0, else 0.
#[inline]
#[verified_engine::verified]
pub(crate) fn relu_prime(x: f64) -> f64 {
    if x > 0.0 { 1.0 } else { 0.0 }
}

/// Numerically stable generic logistic sigmoid scalar kernel: $\sigma(x) = 1 / (1 + e^{-x})$.
#[inline]
#[verified_engine::verified]
pub(crate) fn sigmoid_scalar<T: RealField + Copy>(x: T) -> T {
    let zero = T::zero();
    let one = T::one();
    if x >= zero {
        one / (one + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (one + ex)
    }
}

/// Elemental Sigmoid scalar kernel: \sigma(x) = 1 / (1 + e^{-x}).
#[inline]
#[verified_engine::verified]
pub(crate) fn sigmoid(x: f64) -> f64 {
    sigmoid_scalar(x)
}

/// Derivative of Sigmoid scalar kernel: \sigma'(x) = \sigma(x) * (1 - \sigma(x)).
#[inline]
#[verified_engine::verified]
pub(crate) fn sigmoid_prime(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 - s)
}

/// Elemental Hyperbolic Tangent (Tanh) scalar kernel: tanh(x).
#[inline]
#[verified_engine::verified]
pub(crate) fn tanh(x: f64) -> f64 {
    x.tanh()
}

/// Derivative of Tanh scalar kernel: 1 - tanh^2(x).
#[inline]
#[verified_engine::verified]
pub(crate) fn tanh_prime(x: f64) -> f64 {
    let t = tanh(x);
    1.0 - t * t
}

/// Elemental GELU (Gaussian Error Linear Unit) scalar kernel approximation:
/// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
#[inline]
#[verified_engine::verified]
pub(crate) fn gelu(x: f64) -> f64 {
    let sqrt_2_over_pi = (2.0f64 / PI).sqrt();
    0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044715 * x.powi(3))).tanh())
}

/// Derivative of GELU scalar kernel approximation.
#[inline]
#[verified_engine::verified]
pub(crate) fn gelu_prime(x: f64) -> f64 {
    let sqrt_2_over_pi = (2.0f64 / PI).sqrt();
    let x_cube = x.powi(3);
    let inner = sqrt_2_over_pi * (x + 0.044715 * x_cube);
    let tanh_inner = inner.tanh();
    let sech_sq = 1.0 - tanh_inner * tanh_inner;

    let term1 = 0.5 * (1.0 + tanh_inner);
    let term2 = 0.5 * x * sech_sq * sqrt_2_over_pi * (1.0 + 3.0 * 0.044715 * x * x);

    term1 + term2
}

/// Computes numerically stable softmax from `src` into `dst` in place,
/// guarding `NaN` at any index, splitting uniform mass across `+Inf` logits,
/// and zeroing `dst` when all logits are `-Inf`.
#[inline]
#[verified_engine::verified]
pub(crate) fn softmax_into<T, R1, C1, S1, R2, C2, S2>(
    src: &Matrix<T, R1, C1, S1>,
    dst: &mut Matrix<T, R2, C2, S2>,
) where
    T: RealField + Copy,
    R1: Dim,
    C1: Dim,
    S1: RawStorage<T, R1, C1>,
    R2: Dim,
    C2: Dim,
    S2: RawStorageMut<T, R2, C2>,
{
    assert_eq!(
        src.len(),
        dst.len(),
        "softmax_into source and destination lengths must match"
    );
    if src.is_empty() {
        return;
    }

    let zero = T::zero();
    let mut pos_inf_count = 0usize;
    let mut max_finite: Option<T> = None;

    for &val in src.iter() {
        if val.partial_cmp(&val).is_none() {
            dst.fill(zero);
            return;
        }
        if val.is_finite() {
            max_finite = Some(match max_finite {
                Some(cur) if val <= cur => cur,
                _ => val,
            });
        } else if val > zero {
            pos_inf_count += 1;
        }
    }

    if pos_inf_count > 0 {
        let inv = T::from_usize(pos_inf_count)
            .map(|k| T::one() / k)
            .unwrap_or(zero);
        for (&val, out) in src.iter().zip(dst.iter_mut()) {
            *out = if !val.is_finite() && val > zero {
                inv
            } else {
                zero
            };
        }
        return;
    }

    let Some(max_val) = max_finite else {
        dst.fill(zero);
        return;
    };

    let mut sum_exps = zero;
    for (&val, out) in src.iter().zip(dst.iter_mut()) {
        let exp_val = if val.is_finite() {
            (val - max_val).exp()
        } else {
            zero
        };
        *out = exp_val;
        sum_exps += exp_val;
    }

    if sum_exps.is_finite() && sum_exps > zero {
        for out in dst.iter_mut() {
            *out /= sum_exps;
        }
    } else {
        dst.fill(zero);
    }
}

/// Computes numerically stable softmax from slice `src` into `dst` with zero allocations.
#[inline]
#[verified_engine::verified]
pub(crate) fn softmax_slice_into(src: &[f64], dst: &mut [f64]) {
    if src.len() != dst.len() || src.is_empty() {
        dst.fill(0.0);
        return;
    }
    let mut pos_inf_count = 0usize;
    let mut max_finite: Option<f64> = None;
    for &val in src {
        if val.is_nan() {
            dst.fill(0.0);
            return;
        }
        if val.is_finite() {
            max_finite = Some(max_finite.map_or(val, |cur| cur.max(val)));
        } else if val > 0.0 {
            pos_inf_count += 1;
        }
    }
    if pos_inf_count > 0 {
        let inv = 1.0 / (pos_inf_count as f64);
        for (&val, out) in src.iter().zip(dst.iter_mut()) {
            *out = if !val.is_finite() && val > 0.0 {
                inv
            } else {
                0.0
            };
        }
        return;
    }
    let Some(max_val) = max_finite else {
        dst.fill(0.0);
        return;
    };
    let mut sum_exps = 0.0;
    for (&val, out) in src.iter().zip(dst.iter_mut()) {
        let e = if val.is_finite() {
            (val - max_val).exp()
        } else {
            0.0
        };
        *out = e;
        sum_exps += e;
    }
    if sum_exps.is_finite() && sum_exps > 0.0 {
        let inv = 1.0 / sum_exps;
        for out in dst.iter_mut() {
            *out *= inv;
        }
    } else {
        dst.fill(0.0);
    }
}

/// Computes a guarded softmax probability vector with a single output allocation.
#[inline]
#[verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub(crate) fn softmax<T: RealField + Copy>(z: &DVector<T>) -> DVector<T> {
    let mut out = DVector::zeros(z.len());
    softmax_into(z, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    #[verified_engine::verified]
    fn test_relu_scalar_behavior() {
        assert_eq!(relu(-10.0), 0.0);
        assert_eq!(relu(-0.0), 0.0);
        assert_eq!(relu(0.0), 0.0);
        assert_eq!(relu(2.5), 2.5);
    }

    #[test]
    #[verified_engine::verified]
    fn test_relu_prime_scalar_behavior() {
        assert_eq!(relu_prime(-5.0), 0.0);
        assert_eq!(relu_prime(0.0), 0.0);
        assert_eq!(relu_prime(3.5), 1.0);
    }

    #[test]
    #[verified_engine::verified]
    fn test_sigmoid_scalar_behavior() {
        assert_relative_eq!(sigmoid(0.0), 0.5, epsilon = 1e-12);
        assert!(sigmoid(10.0) > 0.999);
        assert!(sigmoid(-10.0) < 0.001);
    }

    #[test]
    #[verified_engine::verified]
    fn test_tanh_scalar_behavior() {
        assert_relative_eq!(tanh(0.0), 0.0, epsilon = 1e-12);
        assert_relative_eq!(tanh_prime(0.0), 1.0, epsilon = 1e-12);
    }

    #[test]
    #[verified_engine::verified]
    fn test_gelu_scalar_behavior() {
        assert_relative_eq!(gelu(0.0), 0.0, epsilon = 1e-12);
        assert_relative_eq!(gelu_prime(0.0), 0.5, epsilon = 1e-12);
    }

    #[test]
    #[verified_engine::verified]
    fn test_softmax_kernel_guards_and_normalization() {
        let empty = DVector::<f64>::zeros(0);
        assert_eq!(softmax(&empty).len(), 0);

        let nan_vec = DVector::from_vec(vec![0.5, f64::NAN, -1.0]);
        assert_eq!(softmax(&nan_vec), DVector::zeros(3));

        let leading_nan = DVector::from_vec(vec![f64::NAN, 1.0, 2.0]);
        assert_eq!(softmax(&leading_nan), DVector::zeros(3));

        let single_pos_inf = DVector::from_vec(vec![f64::INFINITY, 1.0, -2.0]);
        let single_inf_probs = softmax(&single_pos_inf);
        assert_relative_eq!(single_inf_probs[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(single_inf_probs[1], 0.0, epsilon = 1e-12);
        assert_relative_eq!(single_inf_probs[2], 0.0, epsilon = 1e-12);

        let dual_pos_inf = DVector::from_vec(vec![f64::INFINITY, 3.0, f64::INFINITY]);
        let dual_inf_probs = softmax(&dual_pos_inf);
        assert_relative_eq!(dual_inf_probs[0], 0.5, epsilon = 1e-12);
        assert_relative_eq!(dual_inf_probs[1], 0.0, epsilon = 1e-12);
        assert_relative_eq!(dual_inf_probs[2], 0.5, epsilon = 1e-12);

        let neg_inf_vec = DVector::from_vec(vec![f64::NEG_INFINITY, f64::NEG_INFINITY]);
        assert_eq!(softmax(&neg_inf_vec), DVector::zeros(2));

        let uniform = DVector::from_vec(vec![3.0, 3.0, 3.0, 3.0]);
        let probs = softmax(&uniform);
        for &p in probs.iter() {
            assert_relative_eq!(p, 0.25, epsilon = math_commons::registry::TOLERANCE_FAST);
        }
    }
}
