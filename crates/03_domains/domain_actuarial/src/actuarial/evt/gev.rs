// [cite:actuarial_mathematics]
//! Generalized Extreme Value (`GEV`) block-maxima distribution and Probability Weighted Moments estimator.

use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec;
use libm::{exp, log, pow};

/// Generalized Extreme Value (`GEV`) distribution for block maxima with location $\mu$,
/// scale $\sigma > 0$, and shape $\xi$.
///
/// $$H_{\mu,\sigma,\xi}(x) = \exp\!\left(-\left[1 + \xi\frac{x - \mu}{\sigma}\right]_+^{-1/\xi}\right)$$
///
/// Reference: Fisher & Tippett (1928); Hosking, Wallis & Wood (1985), *Technometrics* 27(3),
/// DOI: `10.1080/00401706.1985.10488049`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Smoothly switches to the Gumbel limit $H(x) = \exp(-\exp(-(x-\mu)/\sigma))$ when $|\xi| < 10^{-8}$
/// to avoid $0/0$ cancellation.
///
/// # Domain of Validity
/// Requires finite $\mu$, $\sigma > 0$, and finite $\xi$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GevDistribution {
    /// Location parameter $\mu$.
    pub mu: f64,
    /// Scale parameter $\sigma > 0$.
    pub sigma: f64,
    /// Tail shape parameter $\xi$ ($\xi > 0$ Fréchet, $\xi = 0$ Gumbel, $\xi < 0$ Weibull).
    pub xi: f64,
}

impl GevDistribution {
    /// Constructs a validated [`GevDistribution`].
    #[verified_engine::verified]
    pub fn new(mu: f64, sigma: f64, xi: f64) -> Result<Self, ActuarialError> {
        if !mu.is_finite() {
            return Err(ActuarialError::InvalidParameter {
                name: "mu",
                value: mu,
            });
        }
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
        Ok(Self { mu, sigma, xi })
    }

    /// Evaluates the GEV cumulative distribution function $H_{\mu,\sigma,\xi}(x)$.
    #[verified_engine::verified]
    pub fn cdf(&self, x: f64) -> f64 {
        let z = (x - self.mu) / self.sigma;
        if self.xi.abs() < 1e-8 {
            return exp(-exp(-z)).clamp(0.0, 1.0);
        }
        let base = 1.0 + self.xi * z;
        if base <= 0.0 {
            return if self.xi > 0.0 { 0.0 } else { 1.0 };
        }
        exp(-pow(base, -1.0 / self.xi)).clamp(0.0, 1.0)
    }

    /// Evaluates the GEV quantile (return level) at probability $p \in (0, 1)$.
    #[verified_engine::verified]
    pub fn quantile(&self, p: f64) -> Result<f64, ActuarialError> {
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "p",
                value: p,
            });
        }
        let yp = -log(p);
        if self.xi.abs() < 1e-8 {
            Ok(self.mu - self.sigma * log(yp))
        } else {
            Ok(self.mu - (self.sigma / self.xi) * (1.0 - pow(yp, -self.xi)))
        }
    }

    /// Evaluates the $T$-year return level $x_T = H^{-1}(1 - 1/T)$ for return period $T > 1$.
    #[verified_engine::verified]
    pub fn return_level(&self, return_period: f64) -> Result<f64, ActuarialError> {
        if !return_period.is_finite() || return_period <= 1.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "return_period",
                value: return_period,
            });
        }
        self.quantile(1.0 - 1.0 / return_period)
    }
}

/// Fits a [`GevDistribution`] to block maxima via Probability Weighted Moments (`PWM`) using
/// caller-supplied `scratch` with zero heap allocations.
///
/// $$b_r = \frac{1}{n} \sum_{i=1}^n \frac{(i-1)\cdots(i-r)}{(n-1)\cdots(n-r)} x_{(i)}, \qquad
/// c = \frac{2 b_1 - b_0}{3 b_2 - b_0} - \frac{\ln 2}{\ln 3}$$
///
/// Reference: Hosking, Wallis & Wood (1985), *Technometrics* 27(3), DOI: `10.1080/00401706.1985.10488049`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Uses Hosking's closed-form polynomial approximation $\hat{k} \approx 7.8590 c + 2.9554 c^2$
/// ($\hat{\xi} = -\hat{k}$), avoiding MLE divergence on small block-maxima catalogs.
///
/// # Domain of Validity
/// Requires `maxima.len() >= 3` finite values with non-zero spread and `scratch.len() >= maxima.len()`.
#[verified_engine::verified]
pub fn fit_gev_pwm_into(
    maxima: &[f64],
    scratch: &mut [f64],
) -> Result<GevDistribution, ActuarialError> {
    let n = maxima.len();
    if n < 3 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 3,
            actual: n,
        });
    }
    if scratch.len() < n {
        return Err(ActuarialError::InsufficientScratch {
            required: n,
            actual: scratch.len(),
        });
    }
    for (dst, &src) in scratch.iter_mut().take(n).zip(maxima.iter()) {
        if !src.is_finite() {
            return Err(ActuarialError::InvalidParameter {
                name: "maxima",
                value: src,
            });
        }
        *dst = src;
    }
    insertion_sort_f64(&mut scratch[..n]);
    let (b0, b1, b2) = compute_pwm_b012(&scratch[..n]);
    let denom = 3.0 * b2 - b0;
    if denom.abs() <= 1e-15 {
        return Err(ActuarialError::NumericalInstability {
            reason: "Degenerate block maxima with zero PWM spread",
        });
    }
    let c = (2.0 * b1 - b0) / denom - log(2.0) / log(3.0);
    let k = (7.8590 * c + 2.9554 * c * c).clamp(-0.49, 0.99);
    let xi = -k;
    let gamma_1_plus_k = exp(libm::lgamma(1.0 + k));
    let (sigma, mu) = if k.abs() < 1e-6 {
        let s = (2.0 * b1 - b0) / log(2.0);
        (s, b0 - core::f64::consts::EULER_GAMMA * s)
    } else {
        let s = (2.0 * b1 - b0) * k / (gamma_1_plus_k * (1.0 - pow(2.0, -k)));
        let m = b0 - s * (1.0 - gamma_1_plus_k) / k;
        (s, m)
    };
    GevDistribution::new(mu, sigma, xi)
}

#[verified_engine::verified]
fn insertion_sort_f64(slice: &mut [f64]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1] > key {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}

#[verified_engine::verified]
fn compute_pwm_b012(sorted: &[f64]) -> (f64, f64, f64) {
    let n = sorted.len() as f64;
    let mut b0 = 0.0;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    for (i, &x) in sorted.iter().enumerate() {
        let idx = i as f64;
        b0 += x;
        b1 += x * idx / (n - 1.0);
        if i >= 2 {
            b2 += x * idx * (idx - 1.0) / ((n - 1.0) * (n - 2.0));
        }
    }
    (b0 / n, b1 / n, b2 / n)
}

/// Allocates scratch space and fits a [`GevDistribution`] to block maxima via PWM.
///
/// Reference: Hosking, Wallis & Wood (1985), DOI: `10.1080/00401706.1985.10488049`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Delegates to [`fit_gev_pwm_into`].
///
/// # Domain of Validity
/// Requires at least 3 finite block maxima with positive spread.
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn fit_gev_pwm(maxima: &[f64]) -> Result<GevDistribution, ActuarialError> {
    let mut scratch = vec![0.0; maxima.len()];
    fit_gev_pwm_into(maxima, &mut scratch)
}
