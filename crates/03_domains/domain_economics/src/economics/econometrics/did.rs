//! Two-Way Fixed-Effects (`TWFE`) Difference-in-Differences (`DiD`) panel estimator.
// [cite:economics]

use super::ols::{CovarianceType, fit_ols, student_t_two_sided_p};
use crate::error::EconometricsError;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Result of Two-Way Fixed-Effects Difference-in-Differences (`DiD`) estimation.
#[derive(Debug, Clone)]
pub struct DidResult {
    /// Estimated average treatment effect on the treated $\hat{\tau}_{\mathrm{DiD}}$.
    pub treatment_effect: f64,
    /// Robust standard error of $\hat{\tau}_{\mathrm{DiD}}$.
    pub std_error: f64,
    /// $t$-statistic for $H_0: \tau = 0$.
    pub t_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// Estimated coefficients for optional time-varying controls.
    pub control_coefficients: DVector<f64>,
    /// Degrees of freedom after absorbing unit and time fixed effects.
    pub df_resid: usize,
}

fn double_demean_panel(vals: &[f64], n_units: usize, n_periods: usize) -> Vec<f64> {
    let n = n_units * n_periods;
    let mut unit_mean = vec![0.0_f64; n_units];
    let mut time_mean = vec![0.0_f64; n_periods];
    let mut grand = 0.0_f64;
    for (i, u_slot) in unit_mean.iter_mut().enumerate() {
        for (t, t_slot) in time_mean.iter_mut().enumerate() {
            let v = vals[engine_linalg::mat_idx(i, t, n_periods)];
            *u_slot += v;
            *t_slot += v;
            grand += v;
        }
    }
    for u in &mut unit_mean {
        *u /= n_periods as f64;
    }
    for tm in &mut time_mean {
        *tm /= n_units as f64;
    }
    grand /= n as f64;
    let mut out = vec![0.0_f64; n];
    for (i, &u_mean) in unit_mean.iter().enumerate() {
        for (t, &t_mean) in time_mean.iter().enumerate() {
            let idx = engine_linalg::mat_idx(i, t, n_periods);
            out[idx] = vals[idx] - u_mean - t_mean + grand;
        }
    }
    out
}

/// Estimates a balanced panel Two-Way Fixed-Effects (`TWFE`) Difference-in-Differences model:
/// $$y_{it} = \alpha_i + \gamma_t + \tau D_{it} + X_{it}'\beta + \varepsilon_{it}$$
/// via exact double-demeaning ($\tilde{z}_{it} = z_{it} - \bar{z}_{i\cdot} - \bar{z}_{\cdot t} + \bar{z}_{\cdot\cdot}$).
///
/// Inputs `y` and `treatment` are row-major flattened `(n_units * n_periods)` slices;
/// `controls` (optional) has `n_units * n_periods` rows and `p` columns.
pub fn fit_twfe_did(
    n_units: usize,
    n_periods: usize,
    y: &[f64],
    treatment: &[f64],
    controls: Option<&DMatrix<f64>>,
    cov_type: CovarianceType,
) -> Result<DidResult, EconometricsError> {
    let n = n_units * n_periods;
    if n_units < 2 || n_periods < 2 {
        return Err(EconometricsError::InsufficientObservations {
            required: 4,
            actual: n,
        });
    }
    if y.len() != n || treatment.len() != n {
        return Err(EconometricsError::DimensionMismatch {
            expected: n,
            actual: y.len().min(treatment.len()),
        });
    }
    let p_ctrl = controls.map_or(0, DMatrix::ncols);
    if let Some(c) = controls
        && c.nrows() != n
    {
        return Err(EconometricsError::DimensionMismatch {
            expected: n,
            actual: c.nrows(),
        });
    }

    let y_tilde = DVector::from_vec(double_demean_panel(y, n_units, n_periods));
    let k = 1 + p_ctrl;
    let x_tilde = build_demeaned_design(n_units, n_periods, treatment, controls, p_ctrl);

    let absorbed = n_units + n_periods - 1;
    let df_resid = n.saturating_sub(absorbed + k);
    if df_resid == 0 {
        return Err(EconometricsError::InsufficientObservations {
            required: absorbed + k + 1,
            actual: n,
        });
    }

    let ols = fit_ols(&x_tilde, &y_tilde, cov_type)?;
    let df_adj = ((n - k) as f64 / (df_resid as f64)).sqrt();
    let treatment_effect = ols.coefficients[0];
    let std_error = ols.std_errors[0] * df_adj;
    let t_stat = if std_error > 0.0 {
        treatment_effect / std_error
    } else {
        0.0
    };
    let p_value = student_t_two_sided_p(t_stat, df_resid as f64);
    let control_coefficients = ols.coefficients.rows(1, p_ctrl);

    Ok(DidResult {
        treatment_effect,
        std_error,
        t_stat,
        p_value,
        control_coefficients,
        df_resid,
    })
}

fn build_demeaned_design(
    n_units: usize,
    n_periods: usize,
    treatment: &[f64],
    controls: Option<&DMatrix<f64>>,
    p_ctrl: usize,
) -> DMatrix<f64> {
    let n = n_units * n_periods;
    let d_tilde = double_demean_panel(treatment, n_units, n_periods);
    let mut x_tilde = DMatrix::zeros(n, 1 + p_ctrl);
    for (idx, &val) in d_tilde.iter().enumerate() {
        x_tilde[(idx, 0)] = val;
    }
    if let Some(ctrl) = controls {
        for j in 0..p_ctrl {
            let col_vals: Vec<f64> = (0..n).map(|r| ctrl[(r, j)]).collect();
            let col_dm = double_demean_panel(&col_vals, n_units, n_periods);
            for (idx, &val) in col_dm.iter().enumerate() {
                x_tilde[(idx, 1 + j)] = val;
            }
        }
    }
    x_tilde
}
