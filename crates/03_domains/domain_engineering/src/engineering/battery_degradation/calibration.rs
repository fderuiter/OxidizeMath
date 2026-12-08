//! Stack-allocated Levenberg-Marquardt calibration for [`crate::engineering::battery_degradation::ElectrochemicalAgingModel`].
// [cite:battery_degradation]

use super::model::{ElectrochemicalAgingModel, MAX_EXPONENT_Z, MIN_EXPONENT_Z};
use super::types::{Cycles, DepthOfDischarge};
use engine_opt::error::FitError;
use engine_opt::fit::levenberg_marquardt_numeric;
use math_commons::series::PointSeries;

const Z_SPAN: f64 = MAX_EXPONENT_Z - MIN_EXPONENT_Z;
const MIN_ALPHA_CLAMP: f64 = 1.0;
const MAX_ALPHA_CLAMP: f64 = 1.0e9;

/// Result of calibrating an [`ElectrochemicalAgingModel`] to lab `(cycles, capacity)` measurements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibratedAgingFit {
    /// Calibrated aging model with updated prefactor $\alpha$ and stretched exponent $z$.
    pub model: ElectrochemicalAgingModel,
    /// Fitted effective cycle life $N_{70}$ at the calibration test conditions.
    pub fitted_n70_cycles: f64,
    /// Fitted stretched exponent $z \in [0.1, 2.0]$.
    pub fitted_exponent_z: f64,
    /// Root-mean-square state-of-health residual over finite `(cycles, capacity)` observations.
    pub rmse: f64,
    /// Coefficient of determination $R^2$ clamped to $(-\infty, 1.0]$.
    pub r_squared: f64,
    /// Count of finite `(cycles, capacity)` observations used in calibration.
    pub sample_count: usize,
}

#[inline]
fn decode_theta_bounded(params: &[f64], ln_n70_min: f64, ln_n70_max: f64) -> Option<(f64, f64)> {
    if params.len() < 2 || !params[0].is_finite() || !params[1].is_finite() {
        return None;
    }
    let ln_n70 = params[0].clamp(ln_n70_min, ln_n70_max);
    let logit_z = params[1].clamp(-20.0, 20.0);
    let n70_eff = ln_n70.exp();
    let z = MIN_EXPONENT_Z + Z_SPAN / (1.0 + (-logit_z).exp());
    Some((n70_eff, z))
}

#[inline]
fn eval_capacity_bounded(
    cycles: f64,
    params: &[f64],
    ln_n70_min: f64,
    ln_n70_max: f64,
) -> Option<f64> {
    if !cycles.is_finite() || cycles < 0.0 {
        return None;
    }
    let (n70_eff, z) = decode_theta_bounded(params, ln_n70_min, ln_n70_max)?;
    if cycles == 0.0 {
        return Some(1.0);
    }
    let loss = (0.3 * (cycles / n70_eff).powf(z)).clamp(0.0, 1.0);
    Some(1.0 - loss)
}

fn post_clamp_sse<P: PointSeries + ?Sized>(
    samples: &P,
    calibrated: &ElectrochemicalAgingModel,
    dod: DepthOfDischarge,
) -> Option<f64> {
    let mut sse = 0.0_f64;
    for idx in 0..samples.len() {
        let [x, y] = samples.point_at(idx);
        if x.is_finite() && y.is_finite() {
            let pred = calibrated.capacity(Cycles::new(x).ok()?, dod).as_f64();
            if !pred.is_finite() {
                return None;
            }
            let residual = y - pred;
            sse += residual * residual;
        }
    }
    sse.is_finite().then_some(sse)
}

fn validate_and_summarize_samples<P: PointSeries + ?Sized>(
    samples: &P,
) -> Result<(usize, f64, f64), FitError> {
    let mut valid_count = 0usize;
    let mut sum_y = 0.0_f64;
    let mut max_cycles = 0.0_f64;

    for idx in 0..samples.len() {
        let [x, y] = samples.point_at(idx);
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if x < 0.0 {
            return Err(FitError::InvalidDomain {
                reason: "cycle count in calibration series must be non-negative",
            });
        }
        if !(0.0..=1.2).contains(&y) {
            return Err(FitError::InvalidDomain {
                reason: "state-of-health capacity fraction must lie within [0.0, 1.2]",
            });
        }
        valid_count += 1;
        sum_y += y;
        max_cycles = max_cycles.max(x);
    }

    if valid_count < 3 {
        return Err(FitError::InsufficientPoints {
            required: 3,
            actual: valid_count,
        });
    }
    if max_cycles <= 0.0 {
        return Err(FitError::InvalidDomain {
            reason: "calibration series must include positive cycle counts",
        });
    }
    Ok((valid_count, sum_y / valid_count as f64, max_cycles))
}

fn total_sum_of_squares<P: PointSeries + ?Sized>(samples: &P, mean_y: f64) -> f64 {
    let mut tss = 0.0_f64;
    for idx in 0..samples.len() {
        let [x, y] = samples.point_at(idx);
        if x.is_finite() && y.is_finite() {
            let diff = y - mean_y;
            tss += diff * diff;
        }
    }
    tss
}

/// Fits $\alpha$ and stretched exponent $z$ of `base` to `(cycles, capacity)` observations at `dod`
/// on the stack via [`levenberg_marquardt_numeric`] with zero dynamic heap allocations.
#[verified_engine::verified]
pub fn calibrate_electrochemical_model<P: PointSeries + ?Sized>(
    base: &ElectrochemicalAgingModel,
    samples: &P,
    dod: DepthOfDischarge,
) -> Result<CalibratedAgingFit, FitError> {
    let raw_d = dod.as_f64();
    if !raw_d.is_finite() || raw_d <= 0.0 {
        return Err(FitError::InvalidDomain {
            reason: "depth of discharge must be strictly positive for cycle calibration",
        });
    }
    let (sample_count, mean_y, max_cycles) = validate_and_summarize_samples(samples)?;

    let stress = base.arrhenius_factor() * base.c_rate_stress_factor();
    let dod_factor = raw_d.powf(base.beta()).max(1.0e-12);
    let n70_min = (MIN_ALPHA_CLAMP * dod_factor / stress).max(1.0e-12);
    let n70_max = (MAX_ALPHA_CLAMP * dod_factor / stress).max(n70_min);
    let (ln_n70_min, ln_n70_max) = (n70_min.ln(), n70_max.ln());

    let seed_n70 = base.n70(dod).as_f64().clamp(max_cycles * 0.25, 1.0e7);
    let seed_ln_n70 = seed_n70.max(5.0).ln().clamp(ln_n70_min, ln_n70_max);
    let seed_z = base
        .exponent_z()
        .clamp(MIN_EXPONENT_Z + 0.02, MAX_EXPONENT_Z - 0.02);
    let seed_logit_z = ((seed_z - MIN_EXPONENT_Z) / (MAX_EXPONENT_Z - seed_z)).ln();
    let initial = [seed_ln_n70, seed_logit_z];

    let theta_full = levenberg_marquardt_numeric(samples, &initial, |x, params| {
        eval_capacity_bounded(x, params, ln_n70_min, ln_n70_max)
    })?;
    let theta_pair = [theta_full[0], theta_full[1]];
    let (fitted_n70, fitted_z) = decode_theta_bounded(&theta_pair, ln_n70_min, ln_n70_max).ok_or(
        FitError::InvalidDomain {
            reason: "non-finite calibrated battery aging parameters",
        },
    )?;

    let fitted_alpha = (fitted_n70 * stress) / dod_factor;
    let calibrated = base
        .with_dod_law(fitted_alpha, base.beta())
        .with_exponent_z(fitted_z);
    let sse = post_clamp_sse(samples, &calibrated, dod).ok_or(FitError::InvalidDomain {
        reason: "non-finite calibrated residual sum of squares",
    })?;
    let rmse = (sse / sample_count as f64).sqrt();
    let tss = total_sum_of_squares(samples, mean_y);
    let r_squared = if tss > 1.0e-18 {
        (1.0_f64 - sse / tss).min(1.0)
    } else if sse <= 1.0e-18 {
        1.0
    } else {
        0.0
    };

    Ok(CalibratedAgingFit {
        model: calibrated,
        fitted_n70_cycles: calibrated.n70(dod).as_f64(),
        fitted_exponent_z: calibrated.exponent_z(),
        rmse,
        r_squared,
        sample_count,
    })
}

impl ElectrochemicalAgingModel {
    /// Calibrates $\alpha$ and stretched exponent $z$ against lab `(cycles, capacity)` points at `dod`
    /// using stack-allocated Levenberg-Marquardt nonlinear least squares.
    #[verified_engine::verified]
    pub fn calibrate_from_cycles<P: PointSeries + ?Sized>(
        &self,
        samples: &P,
        dod: DepthOfDischarge,
    ) -> Result<CalibratedAgingFit, FitError> {
        calibrate_electrochemical_model(self, samples, dod)
    }
}
