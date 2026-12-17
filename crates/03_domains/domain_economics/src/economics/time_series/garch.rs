//! Conditional volatility filters and Gaussian QML estimators for `ARCH(q)` and `GARCH(1, 1)`.
// [cite:economics]

use crate::error::TimeSeriesError;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Fitted `ARCH(q)` conditional volatility model $\sigma_t^2 = \omega + \sum_{i=1}^q \alpha_i \varepsilon_{t-i}^2$.
#[derive(Debug, Clone)]
pub struct ArchEstimate {
    /// Constant variance floor $\hat{\omega} > 0$.
    pub omega: f64,
    /// ARCH lag weights $\hat{\alpha}_1, \dots, \hat{\alpha}_q \ge 0$.
    pub alphas: Vec<f64>,
    /// Filtered conditional variances $\hat{\sigma}_t^2$.
    pub conditional_variances: Vec<f64>,
    /// Gaussian quasi-log-likelihood.
    pub log_likelihood: f64,
}

/// Fitted `GARCH(1, 1)` conditional volatility model
/// $\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$.
#[derive(Debug, Clone)]
pub struct Garch11Estimate {
    /// Constant variance term $\hat{\omega} > 0$.
    pub omega: f64,
    /// Shock impact parameter $\hat{\alpha} \ge 0$.
    pub alpha: f64,
    /// Persistence parameter $\hat{\beta} \ge 0$ ($\hat{\alpha} + \hat{\beta} < 1$).
    pub beta: f64,
    /// Unconditional variance $\hat{\omega} / (1 - \hat{\alpha} - \hat{\beta})$.
    pub unconditional_variance: f64,
    /// Filtered conditional variances $\hat{\sigma}_t^2$.
    pub conditional_variances: Vec<f64>,
    /// Gaussian quasi-log-likelihood.
    pub log_likelihood: f64,
}

/// Filters conditional variance sequence $\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$
/// initialized at sample variance.
pub fn filter_garch11_variance(
    returns: &[f64],
    omega: f64,
    alpha: f64,
    beta: f64,
) -> Result<Vec<f64>, TimeSeriesError> {
    if returns.is_empty() {
        return Err(TimeSeriesError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if !omega.is_finite()
        || !alpha.is_finite()
        || !beta.is_finite()
        || omega <= 0.0
        || alpha < 0.0
        || beta < 0.0
        || alpha + beta >= 1.0
    {
        return Err(TimeSeriesError::InvalidParameter {
            name: "garch11_params",
            value: alpha + beta,
        });
    }
    let n = returns.len();
    let sample_var = (returns.iter().map(|r| r * r).sum::<f64>() / (n as f64)).max(1e-12);
    let mut h = Vec::with_capacity(n);
    h.push(sample_var);
    for t in 1..n {
        let prev_e2 = returns[t - 1] * returns[t - 1];
        let ht = (omega + alpha * prev_e2 + beta * h[t - 1]).max(1e-12);
        h.push(ht);
    }
    Ok(h)
}

/// Evaluates Gaussian quasi-log-likelihood for `GARCH(1, 1)` on zero-mean returns.
pub fn garch11_log_likelihood(
    returns: &[f64],
    omega: f64,
    alpha: f64,
    beta: f64,
) -> Result<f64, TimeSeriesError> {
    let h = filter_garch11_variance(returns, omega, alpha, beta)?;
    let two_pi_ln = core::f64::consts::TAU.ln();
    let mut ll = 0.0_f64;
    for (&r, &ht) in returns.iter().zip(&h) {
        ll += -0.5 * (two_pi_ln + ht.ln() + (r * r) / ht);
    }
    Ok(ll)
}

fn filter_arch_variance(
    returns: &[f64],
    omega: f64,
    alphas: &[f64],
    sample_var: f64,
) -> (Vec<f64>, f64) {
    let n = returns.len();
    let q = alphas.len();
    let mut h = vec![sample_var; n];
    let two_pi_ln = core::f64::consts::TAU.ln();
    let mut ll = 0.0;
    for t in 0..n {
        if t >= q {
            let mut ht = omega;
            for (lag_idx, &a) in alphas.iter().enumerate() {
                let r_prev = returns[t - 1 - lag_idx];
                ht += a * r_prev * r_prev;
            }
            h[t] = ht.max(1e-12);
        }
        ll += -0.5 * (two_pi_ln + h[t].ln() + (returns[t] * returns[t]) / h[t]);
    }
    (h, ll)
}

/// Fits an `ARCH(q)` model on demeaned returns via constrained least squares on squared residuals
/// followed by conditional variance filtering.
pub fn fit_arch(returns: &[f64], q: usize) -> Result<ArchEstimate, TimeSeriesError> {
    let n = returns.len();
    if q == 0 {
        return Err(TimeSeriesError::InvalidParameter {
            name: "q",
            value: 0.0,
        });
    }
    if n <= q + 2 {
        return Err(TimeSeriesError::InsufficientObservations {
            required: q + 3,
            actual: n,
        });
    }
    let t_eff = n - q;
    let mut x = DMatrix::zeros(t_eff, q + 1);
    let mut y = DVector::zeros(t_eff);
    for row in 0..t_eff {
        let t = row + q;
        x[(row, 0)] = 1.0;
        for lag in 1..=q {
            x[(row, lag)] = returns[t - lag] * returns[t - lag];
        }
        y[row] = returns[t] * returns[t];
    }
    let sample_var = (returns.iter().map(|r| r * r).sum::<f64>() / (n as f64)).max(1e-12);
    let b = (&x.transpose() * &x)
        .try_inverse()
        .map(|inv| &inv * &x.tr_mul(&y))
        .unwrap_or_else(|| {
            let mut fallback = DVector::zeros(q + 1);
            fallback[0] = sample_var.max(1e-8);
            fallback
        });

    let mut alphas: Vec<f64> = (1..=q).map(|j| b[j].max(0.0)).collect();
    let sum_a: f64 = alphas.iter().sum();
    if sum_a >= 0.98 {
        let scale = 0.95 / sum_a;
        for a in &mut alphas {
            *a *= scale;
        }
    }
    let omega = b[0]
        .max(sample_var * (1.0 - alphas.iter().sum::<f64>()) * 0.1)
        .max(1e-10);
    let (h, ll) = filter_arch_variance(returns, omega, &alphas, sample_var);

    Ok(ArchEstimate {
        omega,
        alphas,
        conditional_variances: h,
        log_likelihood: ll,
    })
}

fn refine_garch11_coords(returns: &[f64], mut best: (f64, f64, f64, f64)) -> (f64, f64, f64, f64) {
    let mut step_ab = 0.02_f64;
    let mut step_w = best.0 * 0.25;
    for _ in 0..40 {
        let mut improved = false;
        for (dw, da, db) in [
            (step_w, 0.0, 0.0),
            (-step_w, 0.0, 0.0),
            (0.0, step_ab, 0.0),
            (0.0, -step_ab, 0.0),
            (0.0, 0.0, step_ab),
            (0.0, 0.0, -step_ab),
        ] {
            let (w, a, b) = (best.0 + dw, best.1 + da, best.2 + db);
            if w > 1e-12
                && a >= 0.0
                && b >= 0.0
                && a + b < 0.999
                && let Ok(ll) = garch11_log_likelihood(returns, w, a, b)
                && ll > best.3
            {
                best = (w, a, b, ll);
                improved = true;
            }
        }
        if !improved {
            step_ab *= 0.5;
            step_w *= 0.5;
            if step_ab < 1e-6 {
                break;
            }
        }
    }
    best
}

/// Estimates `GARCH(1, 1)` parameters $(\hat{\omega}, \hat{\alpha}, \hat{\beta})$ via
/// variance-targeting coarse grid search followed by coordinate-descent QML refinement.
pub fn fit_garch11(returns: &[f64]) -> Result<Garch11Estimate, TimeSeriesError> {
    let n = returns.len();
    if n < 10 {
        return Err(TimeSeriesError::InsufficientObservations {
            required: 10,
            actual: n,
        });
    }
    let sample_var = (returns.iter().map(|r| r * r).sum::<f64>() / (n as f64)).max(1e-12);
    let init_w = sample_var * (1.0 - 0.08 - 0.85);
    let init_ll = garch11_log_likelihood(returns, init_w, 0.08, 0.85)?;
    let mut best = (init_w, 0.08_f64, 0.85_f64, init_ll);

    for ai in 1..=9 {
        let a = (ai as f64) * 0.04;
        for bi in 1..=18 {
            let b = (bi as f64) * 0.05;
            if a + b >= 0.99 {
                continue;
            }
            let w = (sample_var * (1.0 - a - b)).max(1e-10);
            if let Ok(ll) = garch11_log_likelihood(returns, w, a, b)
                && ll > best.3
            {
                best = (w, a, b, ll);
            }
        }
    }
    let (best_w, best_a, best_b, best_ll) = refine_garch11_coords(returns, best);
    let conditional_variances = filter_garch11_variance(returns, best_w, best_a, best_b)?;
    let unconditional_variance = best_w / (1.0 - best_a - best_b);
    Ok(Garch11Estimate {
        omega: best_w,
        alpha: best_a,
        beta: best_b,
        unconditional_variance,
        conditional_variances,
        log_likelihood: best_ll,
    })
}
