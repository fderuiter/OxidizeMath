// [cite:actuarial_mathematics]
//! Generalized Pareto Distribution (`GPD`) Peaks-Over-Threshold (`POT`) `VaR`/`SCR` and `TVaR`/`PML`.

use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec;
use engine_prob::{ContinuousDistribution, Gpd, Quantile};
use libm::{log, pow};

/// Generalized Pareto Distribution (`GPD`) for threshold exceedances $Y = X - u \mid X > u$.
///
/// $$G_{\xi,\sigma}(y) = 1 - \left(1 + \frac{\xi y}{\sigma}\right)_+^{-1/\xi}$$
///
/// Reference: Pickands (1975), *Ann. Stat.* 3(1), DOI: `10.1214/aos/1176343003`;
/// Balkema & de Haan (1974), *Ann. Probab.* 2(5), DOI: `10.1214/aop/1176996548`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Transitions smoothly to the exponential limit $1 - \exp(-y/\sigma)$ for $|\xi| < 10^{-8}$.
///
/// # Domain of Validity
/// Requires finite $\sigma > 0$ and finite $\xi$; finite `TVaR` requires $\xi < 1$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpdDistribution {
    /// Scale parameter $\sigma > 0$.
    pub sigma: f64,
    /// Tail shape parameter $\xi$ ($\xi > 0$ heavy Pareto tail, $\xi = 0$ exponential).
    pub xi: f64,
}

impl GpdDistribution {
    /// Constructs a validated [`GpdDistribution`].
    #[verified_engine::verified]
    pub fn new(sigma: f64, xi: f64) -> Result<Self, ActuarialError> {
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "sigma",
                value: sigma,
            });
        }
        if !xi.is_finite() {
            return Err(ActuarialError::InvalidParameter {
                name: "xi",
                value: xi,
            });
        }
        Ok(Self { sigma, xi })
    }

    /// Evaluates the GPD cumulative distribution function $G_{\xi,\sigma}(y)$ for $y \ge 0$.
    #[verified_engine::verified]
    pub fn cdf(&self, y: f64) -> f64 {
        Gpd::new(self.sigma, self.xi)
            .map(|dist| dist.cdf(y))
            .unwrap_or(0.0)
    }

    /// Evaluates the unconditional high-quantile $\mathrm{VaR}_p$ given threshold $u$ and
    /// exceedance probability $\zeta_u = P(X > u) \in (0, 1]$.
    #[verified_engine::verified]
    pub fn var_at(
        &self,
        threshold: f64,
        exceedance_rate: f64,
        confidence: f64,
    ) -> Result<f64, ActuarialError> {
        validate_pot_inputs(threshold, exceedance_rate, confidence)?;
        let tail_ratio = (1.0 - confidence) / exceedance_rate;
        if tail_ratio > 0.0 && tail_ratio < 1.0 {
            let dist =
                Gpd::new(self.sigma, self.xi).map_err(|_| ActuarialError::InvalidParameter {
                    name: "sigma",
                    value: self.sigma,
                })?;
            let q =
                dist.quantile(1.0 - tail_ratio)
                    .map_err(|_| ActuarialError::InvalidParameter {
                        name: "confidence",
                        value: confidence,
                    })?;
            return Ok(threshold + q);
        }
        if self.xi.abs() < 1e-8 {
            Ok(threshold - self.sigma * log(tail_ratio))
        } else {
            Ok(threshold + (self.sigma / self.xi) * (pow(tail_ratio, -self.xi) - 1.0))
        }
    }

    /// Evaluates the unconditional Tail Value-at-Risk ($\mathrm{TVaR}_p$ / Expected Shortfall)
    /// given threshold $u$ and exceedance probability $\zeta_u$.
    #[verified_engine::verified]
    pub fn tvar_at(
        &self,
        threshold: f64,
        exceedance_rate: f64,
        confidence: f64,
    ) -> Result<f64, ActuarialError> {
        if self.xi >= 1.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "xi",
                value: self.xi,
            });
        }
        let var = self.var_at(threshold, exceedance_rate, confidence)?;
        Ok((var + self.sigma - self.xi * threshold) / (1.0 - self.xi))
    }
}

/// Fitted Peaks-Over-Threshold (`POT`) extreme risk summary.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PotRiskEstimate {
    /// Threshold $u$.
    pub threshold: f64,
    /// Empirical exceedance probability $\zeta_u = N_u / N$.
    pub exceedance_rate: f64,
    /// Number of exceedances $N_u$ above $u$.
    pub n_exceedances: usize,
    /// Fitted GPD tail distribution.
    pub gpd: GpdDistribution,
    /// Extreme Value-at-Risk $\mathrm{VaR}_p$ (e.g., Solvency II 99.5% `SCR`).
    pub var: f64,
    /// Extreme Tail Value-at-Risk $\mathrm{TVaR}_p$ (Expected Shortfall).
    pub tvar: f64,
}

#[verified_engine::verified]
fn validate_pot_inputs(
    threshold: f64,
    exceedance_rate: f64,
    confidence: f64,
) -> Result<(), ActuarialError> {
    if !threshold.is_finite() {
        return Err(ActuarialError::InvalidParameter {
            name: "threshold",
            value: threshold,
        });
    }
    if !exceedance_rate.is_finite() || exceedance_rate <= 0.0 || exceedance_rate > 1.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "exceedance_rate",
            value: exceedance_rate,
        });
    }
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "confidence",
            value: confidence,
        });
    }
    Ok(())
}

/// Fits a [`GpdDistribution`] to strictly positive exceedances $y_i = x_i - u > 0$ via
/// Hosking & Wallis (1987) Probability Weighted Moments (`PWM`).
///
/// $$\hat{\xi} = 2 - \frac{a_0}{a_0 - 2 a_1}, \qquad
/// \hat{\sigma} = \frac{2 a_0 a_1}{a_0 - 2 a_1}$$
///
/// Reference: Hosking & Wallis (1987), *Technometrics* 29(3), DOI: `10.1080/00401706.1987.10488243`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Uses sorted order statistics and plotting positions $p_i = (i - 0.35)/n$ to yield unbiased,
/// finite-sample-stable scale and shape estimates for heavy-tailed catastrophe catalogs.
///
/// # Domain of Validity
/// Requires at least 3 strictly positive finite exceedances.
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn fit_gpd_pwm(exceedances: &[f64]) -> Result<GpdDistribution, ActuarialError> {
    let n = exceedances.len();
    if n < 3 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 3,
            actual: n,
        });
    }
    let mut sorted = vec![0.0; n];
    for (dst, &y) in sorted.iter_mut().zip(exceedances.iter()) {
        if !y.is_finite() || y <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "exceedance",
                value: y,
            });
        }
        *dst = y;
    }
    sorted.sort_unstable_by(f64::total_cmp);
    let nf = n as f64;
    let mut a0 = 0.0;
    let mut a1 = 0.0;
    for (i, &y) in sorted.iter().enumerate() {
        let p_i = ((i as f64) + 0.65) / nf;
        a0 += y;
        a1 += (1.0 - p_i) * y;
    }
    a0 /= nf;
    a1 /= nf;
    let denom = a0 - 2.0 * a1;
    if denom <= 1e-15 {
        return Err(ActuarialError::NumericalInstability {
            reason: "GPD PWM denominator a0 - 2*a1 is non-positive",
        });
    }
    let xi = 2.0 - a0 / denom;
    let sigma = 2.0 * a0 * a1 / denom;
    GpdDistribution::new(sigma, xi)
}

/// Estimates Peaks-Over-Threshold (`POT`) `VaR` and `TVaR` from a full loss catalog `losses`
/// above threshold `threshold` at confidence level `confidence`.
///
/// $$\mathrm{VaR}_p = u + \frac{\sigma}{\xi}\left[\left(\frac{1-p}{\zeta_u}\right)^{-\xi} - 1\right], \qquad
/// \mathrm{TVaR}_p = \frac{\mathrm{VaR}_p + \sigma - \xi u}{1 - \xi}$$
///
/// Reference: Pickands (1975), DOI: `10.1214/aos/1176343003`; McNeil, Frey & Embrechts (2015),
/// *Quantitative Risk Management*;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Extrapolates beyond the empirical catalog maximum without sample-max clamping.
///
/// # Domain of Validity
/// Requires at least 3 losses strictly exceeding `threshold`, finite losses, and `confidence` in `(0, 1)`.
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn pot_var_tvar(
    losses: &[f64],
    threshold: f64,
    confidence: f64,
) -> Result<PotRiskEstimate, ActuarialError> {
    if losses.len() < 3 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 3,
            actual: losses.len(),
        });
    }
    if !threshold.is_finite() {
        return Err(ActuarialError::InvalidParameter {
            name: "threshold",
            value: threshold,
        });
    }
    let mut exceedances = alloc::vec::Vec::new();
    for &x in losses {
        if !x.is_finite() {
            return Err(ActuarialError::InvalidParameter {
                name: "loss",
                value: x,
            });
        }
        if x > threshold {
            exceedances.push(x - threshold);
        }
    }
    let n_exc = exceedances.len();
    if n_exc < 3 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 3,
            actual: n_exc,
        });
    }
    let exceedance_rate = (n_exc as f64) / (losses.len() as f64);
    let gpd = fit_gpd_pwm(&exceedances)?;
    let var = gpd.var_at(threshold, exceedance_rate, confidence)?;
    let tvar = gpd.tvar_at(threshold, exceedance_rate, confidence)?;
    Ok(PotRiskEstimate {
        threshold,
        exceedance_rate,
        n_exceedances: n_exc,
        gpd,
        var,
        tvar,
    })
}
