// [cite:engine_prob]
//! Student's $t$ ($t_\nu$) and Chi-Squared ($\chi^2_k$) continuous distributions.

use crate::continuous::beta_gamma::sample_gamma_unit;
use crate::continuous::bisect_cdf;
use crate::continuous::normal::Normal;
use crate::error::ProbError;
use crate::traits::{ContinuousDistribution, LogDensity, Quantile, SeededSampler};
use core::f64::consts::PI;
use libm::{log, log1p, sqrt};
use math_commons::math_kernel::types::sample_standard_normal;
use math_commons::special_functions::{ln_gamma, reg_incomplete_beta, reg_lower_incomplete_gamma};
use rand_core::RngCore;

/// Student's $t$ distribution $t_\nu$ with $\nu > 0$ degrees of freedom.
///
/// $$f(t) = \frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\,\Gamma\left(\frac{\nu}{2}\right)}
/// \left(1 + \frac{t^2}{\nu}\right)^{-(\nu+1)/2}$$
///
/// Reference: `docs/math_specs/engine_prob.md`.
///
/// # Stability
/// Uses `log1p(t^2 / nu)` in log-density and regularized incomplete beta for the CDF.
///
/// # Domain of Validity
/// Requires finite $\nu > 0$. Mean exists for $\nu > 1$; variance exists for $\nu > 2$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StudentT {
    dof: f64,
    log_norm: f64,
}

impl StudentT {
    /// Constructs a validated Student's $t_\nu$ distribution.
    pub fn new(dof: f64) -> Result<Self, ProbError> {
        if !dof.is_finite() || dof <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "dof",
                value: dof,
            });
        }
        let log_norm = ln_gamma(0.5 * (dof + 1.0)) - ln_gamma(0.5 * dof) - 0.5 * log(dof * PI);
        Ok(Self { dof, log_norm })
    }

    /// Returns the degrees of freedom $\nu$.
    #[must_use]
    pub const fn dof(&self) -> f64 {
        self.dof
    }
}

impl LogDensity<f64> for StudentT {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        self.log_norm - 0.5 * (self.dof + 1.0) * log1p((x * x) / self.dof)
    }
}

impl Quantile<f64> for StudentT {
    fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        if p == 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        if (p - 0.5).abs() < 1e-16 {
            return Ok(0.0);
        }
        let neg = p < 0.5;
        let target = if neg { 1.0 - p } else { p };
        let mut hi = Normal::standard().quantile(target)?.max(1.0);
        while self.cdf(hi) < target && hi < 1e8 {
            hi *= 2.0;
        }
        let val = bisect_cdf(|t| self.cdf(t), target, 0.0, hi);
        Ok(if neg { -val } else { val })
    }
}

impl SeededSampler<f64> for StudentT {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        let z = sample_standard_normal::<f64, R>(rng);
        let chi2 = 2.0 * sample_gamma_unit(0.5 * self.dof, rng);
        z / sqrt((chi2 / self.dof).max(f64::MIN_POSITIVE))
    }
}

impl ContinuousDistribution for StudentT {
    fn cdf(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        if t == f64::NEG_INFINITY {
            return 0.0;
        }
        if t == f64::INFINITY {
            return 1.0;
        }
        let x = self.dof / (t * t + self.dof);
        let ib = reg_incomplete_beta(0.5 * self.dof, 0.5, x);
        let c = if t >= 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib };
        c.clamp(0.0, 1.0)
    }

    fn mean(&self) -> Option<f64> {
        (self.dof > 1.0).then_some(0.0)
    }

    fn variance(&self) -> Option<f64> {
        (self.dof > 2.0).then(|| self.dof / (self.dof - 2.0))
    }
}

/// Chi-Squared distribution $\chi^2_k = \operatorname{Gamma}(k/2, 1/2)$ with $k > 0$ degrees of freedom.
///
/// $$f(x) = \frac{1}{2^{k/2}\Gamma(k/2)} x^{k/2 - 1} e^{-x/2}, \quad x > 0$$
///
/// Reference: `docs/math_specs/engine_prob.md`.
///
/// # Stability
/// Evaluates CDF via regularized lower incomplete gamma and quantiles via bracketed bisection.
///
/// # Domain of Validity
/// Requires finite $k > 0$; support is $x \in [0, \infty)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChiSquared {
    dof: f64,
    log_norm: f64,
}

impl ChiSquared {
    /// Constructs a validated $\chi^2_k$ distribution.
    pub fn new(dof: f64) -> Result<Self, ProbError> {
        if !dof.is_finite() || dof <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "dof",
                value: dof,
            });
        }
        let half = 0.5 * dof;
        let log_norm = -half * log(2.0) - ln_gamma(half);
        Ok(Self { dof, log_norm })
    }

    /// Returns the degrees of freedom $k$.
    #[must_use]
    pub const fn dof(&self) -> f64 {
        self.dof
    }
}

impl LogDensity<f64> for ChiSquared {
    fn log_density(&self, x: f64) -> f64 {
        if !x.is_finite() || x < 0.0 {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            if self.dof > 2.0 {
                return f64::NEG_INFINITY;
            }
            if (self.dof - 2.0).abs() <= f64::EPSILON {
                return -log(2.0);
            }
            return f64::INFINITY;
        }
        self.log_norm + (0.5 * self.dof - 1.0) * log(x) - 0.5 * x
    }
}

impl Quantile<f64> for ChiSquared {
    fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ProbError::InvalidProbability { value: p });
        }
        if p == 0.0 {
            return Ok(0.0);
        }
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        let mut hi = (self.dof + 4.0 * sqrt(2.0 * self.dof)).max(1.0);
        while self.cdf(hi) < p && hi < 1e12 {
            hi *= 2.0;
        }
        Ok(bisect_cdf(|x| self.cdf(x), p, 0.0, hi))
    }
}

impl SeededSampler<f64> for ChiSquared {
    fn sample_with_rng<R: RngCore + ?Sized>(&self, rng: &mut R) -> f64 {
        2.0 * sample_gamma_unit(0.5 * self.dof, rng)
    }
}

impl ContinuousDistribution for ChiSquared {
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        reg_lower_incomplete_gamma(0.5 * self.dof, 0.5 * x)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.dof)
    }

    fn variance(&self) -> Option<f64> {
        Some(2.0 * self.dof)
    }
}
