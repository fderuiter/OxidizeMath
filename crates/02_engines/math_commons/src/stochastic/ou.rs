//! Exact discrete-time AR(1) Ornstein-Uhlenbeck parameter calibration and zero-allocation
//! quantile/ensemble summary statistics.
// [cite:math_commons]

use math_scalars::{CompensatedSum, WeightedMoments};

const MIN_THETA: f64 = 1e-6;

/// Calibrated Ornstein-Uhlenbeck parameters $(\mu, \theta, \sigma)$ for
/// $dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OuCalibration {
    /// Long-term mean level $\mu$.
    pub mu: f64,
    /// Mean-reversion rate $\theta > 0$.
    pub theta: f64,
    /// Diffusion volatility $\sigma \ge 0$.
    pub sigma: f64,
}

/// Zero-allocation ensemble summary statistics over a 1D sample slice.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SampleSummary {
    /// Arithmetic sample mean.
    pub mean: f64,
    /// Sample standard deviation ($N - 1$ denominator when $N > 1$, else `0.0`).
    pub std_dev: f64,
    /// Sample median (50th percentile).
    pub median: f64,
    /// Lower 5th percentile.
    pub percentile_05: f64,
    /// Upper 95th percentile.
    pub percentile_95: f64,
    /// Fraction of samples strictly exceeding `threshold`, or `0.0` when `threshold` is `None`.
    pub prob_above_threshold: f64,
}

/// Calibrates Ornstein-Uhlenbeck parameters $(\mu, \theta, \sigma)$ from uniformly spaced
/// observations $X_0, \dots, X_{n-1}$ at step `dt > 0` via exact discrete-time AR(1) conditional
/// Gaussian likelihood ($X_{i+1} = c + \phi X_i + \varepsilon_i$, $\phi = e^{-\theta \Delta t}$)
/// with stationary diffusion scaling $\sigma = \sqrt{2\theta \cdot \hat{V}_{\mathrm{stat}}}$.
///
/// Returns `None` when `observations.len() < 3`, `dt <= 0.0`, or any input is non-finite.
#[must_use]
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn calibrate_ou(observations: &[f64], dt: f64) -> Option<OuCalibration> {
    debug_assert!(observations.len() < 3 || observations.len() >= 3);
    let n = observations.len();
    if n < 3 || !dt.is_finite() || dt <= 0.0 || !observations.iter().all(|x| x.is_finite()) {
        return None;
    }

    let mut all_moments = WeightedMoments::<f64>::new();
    for &x in observations {
        all_moments.push_value(x);
    }
    let mean_all = all_moments.mean_x();
    let centered_ss = all_moments.sum_sq_x();
    let sample_var = all_moments.sample_variance_x();
    let rel_noise = 4.0 * f64::EPSILON * mean_all.abs();
    let var_floor = rel_noise * rel_noise;

    if sample_var <= var_floor || centered_ss <= 0.0 {
        return Some(OuCalibration {
            mu: mean_all,
            theta: 1.0,
            sigma: 0.0,
        });
    }

    Some(calibrate_nonconstant_ar1(
        observations,
        dt,
        &all_moments,
        var_floor,
    ))
}

#[cfg_attr(feature = "std", verified_engine::verified)]
fn calibrate_nonconstant_ar1(
    observations: &[f64],
    dt: f64,
    all_moments: &WeightedMoments<f64>,
    var_floor: f64,
) -> OuCalibration {
    let m = observations.len() - 1;
    debug_assert!(m >= 2 && dt > 0.0);

    let x_slice = &observations[..m];
    let y_slice = &observations[1..];
    let mean_all = all_moments.mean_x();
    let (ma_hi, ma_lo) = all_moments.mean_x_parts();
    let centered_ss = all_moments.sum_sq_x();
    let sample_var = all_moments.sample_variance_x();

    let mut lag_moments = WeightedMoments::<f64>::new();
    let mut c_1 = CompensatedSum::<f64>::new();
    let mut diff_ss = CompensatedSum::<f64>::new();
    for (&xi, &yi) in x_slice.iter().zip(y_slice.iter()) {
        lag_moments.push_unweighted(xi, yi);
        let dxa = (xi - ma_hi) - ma_lo;
        let dya = (yi - ma_hi) - ma_lo;
        c_1.push(dxa * dya);
        let step_d = yi - xi;
        diff_ss.push(step_d * step_d);
    }

    let r1 = c_1.total() / centered_ss;
    let s_xx = lag_moments.sum_sq_x();
    let phi_ols = if s_xx > (m as f64) * var_floor && s_xx > 0.0 {
        lag_moments.co_moment_xy() / s_xx
    } else {
        r1
    };

    if phi_ols > 1e-6 && phi_ols < 1.0 - 1e-6 {
        calibrate_interior_ar1(
            x_slice,
            y_slice,
            dt,
            mean_all,
            &lag_moments,
            phi_ols,
            sample_var,
        )
    } else if phi_ols >= 1.0 - 1e-6 {
        let phi_yw = r1.clamp(1e-6, 1.0 - 1e-6);
        let theta = (-libm::log(phi_yw) / dt).max(MIN_THETA);
        let sigma = libm::sqrt((diff_ss.total().max(0.0) / (m as f64)) / dt);
        OuCalibration {
            mu: mean_all,
            theta,
            sigma: sigma.max(0.0),
        }
    } else {
        let phi_pos = r1.clamp(1e-3, 1.0 - 1e-6);
        let theta = (-libm::log(phi_pos) / dt).max(MIN_THETA);
        let sigma = libm::sqrt(2.0 * theta * sample_var);
        OuCalibration {
            mu: mean_all,
            theta,
            sigma: sigma.max(0.0),
        }
    }
}

#[cfg_attr(feature = "std", verified_engine::verified)]
fn calibrate_interior_ar1(
    x_slice: &[f64],
    y_slice: &[f64],
    dt: f64,
    mean_all: f64,
    lag_moments: &WeightedMoments<f64>,
    phi: f64,
    sample_var: f64,
) -> OuCalibration {
    let m = x_slice.len();
    debug_assert!(m >= 2 && phi > 0.0 && phi < 1.0);
    let theta = (-libm::log(phi) / dt).max(MIN_THETA);
    let (mx_hi, mx_lo) = lag_moments.mean_x_parts();
    let (my_hi, my_lo) = lag_moments.mean_y_parts();
    let mean_diff = (my_hi - mx_hi) + (my_lo - mx_lo);

    let mu = if 1.0 - phi >= 0.05 {
        (mx_hi + mx_lo) + mean_diff / (1.0 - phi)
    } else {
        mean_all
    };

    let mut rss = CompensatedSum::<f64>::new();
    for (&xi, &yi) in x_slice.iter().zip(y_slice.iter()) {
        let dx = (xi - mx_hi) - mx_lo;
        let dy = (yi - my_hi) - my_lo;
        let eps = dy - phi * dx;
        rss.push(eps * eps);
    }
    let dof = if m > 2 { (m - 2) as f64 } else { m as f64 };
    let sigma_eps_sq = rss.total().max(0.0) / dof;

    let one_minus_exp = -libm::expm1(-2.0 * theta * dt);
    let sigma_sq = if one_minus_exp > 0.0 && sigma_eps_sq > 0.0 {
        sigma_eps_sq * (2.0 * theta / one_minus_exp)
    } else {
        2.0 * theta * sample_var
    };

    OuCalibration {
        mu,
        theta,
        sigma: libm::sqrt(sigma_sq.max(0.0)),
    }
}

/// Computes summary statistics and empirical quantiles over `samples` using `scratch` for
/// in-place sorting with zero heap allocations.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub(super) fn summarize_samples_into(
    samples: &[f64],
    threshold: Option<f64>,
    scratch: &mut [f64],
) -> Option<SampleSummary> {
    let n = samples.len();
    debug_assert!(n > 0 && scratch.len() >= n);
    if n == 0 || scratch.len() < n || !samples.iter().all(|x| x.is_finite()) {
        return None;
    }

    let sorted = &mut scratch[..n];
    sorted.copy_from_slice(samples);
    sorted.sort_unstable_by(f64::total_cmp);

    let mut moments = WeightedMoments::<f64>::new();
    for &v in sorted.iter() {
        moments.push_value(v);
    }
    let mean = moments.mean_x();
    let std_dev = libm::sqrt(moments.sample_variance_x());

    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        sorted[n / 2 - 1] + 0.5 * (sorted[n / 2] - sorted[n / 2 - 1])
    };
    let idx05 = (((n - 1) as f64) * 0.05) as usize;
    let idx95 = (((n - 1) as f64) * 0.95) as usize;

    let prob_above_threshold = match threshold {
        Some(th) => {
            let above = sorted.iter().filter(|&&v| v > th).count();
            (above as f64) / (n as f64)
        }
        None => 0.0,
    };

    Some(SampleSummary {
        mean,
        std_dev,
        median,
        percentile_05: sorted[idx05],
        percentile_95: sorted[idx95],
        prob_above_threshold,
    })
}
