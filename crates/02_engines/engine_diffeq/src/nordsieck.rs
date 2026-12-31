// [cite:engine_diffeq]
//! Internal Nordsieck history representation and predictor-corrector kernels shared by
//! [`crate::bdf::BdfStepper`] and [`crate::dae::DaeSolver`].

use crate::bdf::MAX_BDF_ORDER;
use math_scalars::RealField as Scalar;

/// Gear Nordsieck corrector multiplier vectors $l^{(k)}$ normalized to $l_0 = 1$.
/// Leading coefficient $\beta_k = 1 / l_1^{(k)}$.
pub(crate) const NORDSIECK_L: [[f64; 6]; 5] = [
    [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 1.5, 0.5, 0.0, 0.0, 0.0],
    [1.0, 11.0 / 6.0, 1.0, 1.0 / 6.0, 0.0, 0.0],
    [1.0, 25.0 / 12.0, 35.0 / 24.0, 5.0 / 12.0, 1.0 / 24.0, 0.0],
    [
        1.0,
        137.0 / 60.0,
        15.0 / 8.0,
        17.0 / 24.0,
        1.0 / 8.0,
        1.0 / 120.0,
    ],
];

/// Returns the BDF-$k$ leading coefficient $\beta_k = 1 / l_1^{(k)}$ for $1 \le k \le 5$.
#[inline]
pub(crate) fn bdf_beta<T: Scalar>(order: usize) -> T {
    let idx = order.clamp(1, MAX_BDF_ORDER) - 1;
    T::ONE / T::from_f64(NORDSIECK_L[idx][1])
}

/// Rescales Nordsieck history columns $1 \dots \text{order}$ by $(dt / dt_{\text{prev}})^j$.
#[verified_engine::verified]
pub(crate) fn nordsieck_rescale<T: Scalar>(history: &mut [T], d: usize, order: usize, ratio: T) {
    let mut scale = ratio;
    for j in 1..=order {
        let start = j * d;
        for v in &mut history[start..start + d] {
            *v *= scale;
        }
        scale *= ratio;
    }
}

/// Applies the upper-triangular Pascal matrix $P_k$ in place to predict $z_n^{(0)} = P_k z_{n-1}$.
#[verified_engine::verified]
pub(crate) fn nordsieck_predict<T: Scalar>(history: &mut [T], d: usize, order: usize) {
    for j in 0..order {
        for i in (j..order).rev() {
            let dst = i * d;
            let src = (i + 1) * d;
            for k in 0..d {
                history[dst + k] += history[src + k];
            }
        }
    }
}

/// Predicts `y_pred` and `z1_pred` from `history` and step ratio without mutating `history`.
#[verified_engine::verified]
pub(crate) fn nordsieck_predict_y_z1<T: Scalar>(
    history: &[T],
    d: usize,
    order: usize,
    ratio: T,
    y_pred: &mut [T],
    z1_pred: &mut [T],
) {
    y_pred.copy_from_slice(&history[..d]);
    z1_pred.fill(T::ZERO);
    let mut scale = ratio;
    for j in 1..=order {
        let start = j * d;
        let j_scalar = T::from_f64(j as f64);
        for k in 0..d {
            let scaled = history[start + k] * scale;
            y_pred[k] += scaled;
            z1_pred[k] += j_scalar * scaled;
        }
        scale *= ratio;
    }
}

/// Applies the Nordsieck corrector update $z_{n,j} = z_{n,j}^{(0)} + l_j^{(k)} e_n$.
#[verified_engine::verified]
pub(crate) fn nordsieck_correct<T: Scalar>(history: &mut [T], corr: &[T], d: usize, order: usize) {
    let coeffs = &NORDSIECK_L[order.clamp(1, MAX_BDF_ORDER) - 1];
    for (j, &lj_f64) in coeffs.iter().enumerate().take(order + 1) {
        let lj = T::from_f64(lj_f64);
        let start = j * d;
        for k in 0..d {
            history[start + k] += lj * corr[k];
        }
    }
}

/// Initializes the next Nordsieck column when ramping order from `order` to `order + 1`.
#[verified_engine::verified]
pub(crate) fn nordsieck_seed_next_order<T: Scalar>(
    history: &mut [T],
    corr: &[T],
    d: usize,
    order: usize,
) {
    let coeffs = &NORDSIECK_L[order.clamp(1, MAX_BDF_ORDER) - 1];
    let scale = T::from_f64(coeffs[order]) / T::from_f64((order + 1) as f64);
    let next_start = (order + 1) * d;
    for k in 0..d {
        history[next_start + k] = scale * corr[k];
    }
}

/// Commits a converged Nordsieck step into `history`, `y`, and solver metadata.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(crate) fn nordsieck_commit_step<T: Scalar>(
    initialized: &mut bool,
    order: &mut usize,
    max_order: usize,
    allow_order_increase: bool,
    last_dt: &mut T,
    d: usize,
    req: usize,
    dt: T,
    needs_rescale: bool,
    ratio: T,
    y_pred: &[T],
    z1_pred: &[T],
    y_curr: &[T],
    corr: &mut [T],
    history: &mut [T],
    y: &mut [T],
) {
    if !*initialized {
        history[..req].fill(T::ZERO);
        history[..d].copy_from_slice(y_pred);
        history[d..2 * d].copy_from_slice(z1_pred);
        *order = 1;
        *last_dt = dt;
        *initialized = true;
    } else {
        if needs_rescale {
            nordsieck_rescale(history, d, *order, ratio);
            *last_dt = dt;
        }
        nordsieck_predict(history, d, *order);
    }
    for i in 0..d {
        corr[i] = y_curr[i] - y_pred[i];
    }
    nordsieck_correct(history, corr, d, *order);
    if allow_order_increase && *order < max_order {
        nordsieck_seed_next_order(history, corr, d, *order);
        *order += 1;
    }
    y[..d].copy_from_slice(&history[..d]);
}

/// Computes the RMS scaled error norm of `corr` against `atol + rtol * |y|`.
#[verified_engine::verified]
pub(crate) fn scaled_rms_norm<T: Scalar>(y: &[T], corr: &[T], rtol: T, atol: T) -> T {
    let d = y.len();
    if d == 0 {
        return T::ZERO;
    }
    let mut sum_sq = T::ZERO;
    for i in 0..d {
        let sc = atol + rtol * y[i].abs();
        let ratio = corr[i] / sc;
        sum_sq += ratio * ratio;
    }
    (sum_sq / T::from_f64(d as f64)).sqrt()
}
