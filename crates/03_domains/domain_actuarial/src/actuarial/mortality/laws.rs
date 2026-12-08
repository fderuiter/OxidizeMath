// [cite:actuarial_mathematics]
//! Parametric and stochastic mortality laws: Gompertz-Makeham, Weibull, Constant Hazard, and Lee-Carter.

use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use libm::{exp, log, pow, sqrt};

/// Trait for continuous-time parametric mortality hazard laws.
///
/// Defines instantaneous force of mortality $\mu_x$ and survival probability
/// ${}_t p_x = \exp\left(-\int_0^t \mu_{x+s}\,ds\right)$.
///
/// Reference: Dickson, Hardy & Waters (2020), DOI: `10.1017/9781108784184`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Cumulative hazard integrals are evaluated analytically to avoid quadrature drift.
///
/// # Domain of Validity
/// Ages $x \ge 0$ and durations $t \ge 0$ with finite non-negative hazard rates.
pub trait MortalityLaw {
    /// Evaluates the instantaneous force of mortality $\mu_x$ at exact age `age`.
    fn force_of_mortality(&self, age: f64) -> f64;

    /// Evaluates the survival probability ${}_t p_x$ from `age` over duration `duration`.
    fn survival_probability(&self, age: f64, duration: f64) -> f64;

    /// Evaluates the mortality probability ${}_t q_x = 1 - {}_t p_x$.
    fn mortality_probability(&self, age: f64, duration: f64) -> f64 {
        (1.0 - self.survival_probability(age, duration)).clamp(0.0, 1.0)
    }
}

/// Gompertz-Makeham parametric law of mortality: $\mu_x = A + B c^x$.
///
/// Survival probability is closed-form:
/// $${}_t p_x = \exp\!\left(-A t - \frac{B c^x (c^t - 1)}{\ln c}\right)$$
///
/// Reference: Makeham (1860); Dickson, Hardy & Waters (2020), DOI: `10.1017/9781108784184`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Uses exact analytical cumulative hazard integration with clamped negative exponents so
/// ${}_t p_x \in [0, 1]$ never underflows to `NaN` even at extreme ages $x > 120$.
///
/// # Domain of Validity
/// Requires $A \ge 0$, $B > 0$, $c > 1$, and finite parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GompertzMakeham {
    /// Age-independent Makeham accident hazard $A \ge 0$.
    pub a: f64,
    /// Baseline Gompertz senescence scale $B > 0$.
    pub b: f64,
    /// Exponential aging factor $c > 1$.
    pub c: f64,
}

impl GompertzMakeham {
    /// Constructs a validated Gompertz-Makeham mortality law.
    #[verified_engine::verified]
    pub fn new(a: f64, b: f64, c: f64) -> Result<Self, ActuarialError> {
        if !a.is_finite() || a < 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "a",
                value: a,
            });
        }
        if !b.is_finite() || b <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "b",
                value: b,
            });
        }
        if !c.is_finite() || c <= 1.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "c",
                value: c,
            });
        }
        Ok(Self { a, b, c })
    }

    /// Returns the SOA LTAM Standard Ultimate Life Table (`SULT`) Makeham parameters
    /// ($A = 0.00022$, $B = 2.7 \times 10^{-6}$, $c = 1.124$).
    #[must_use]
    pub const fn soa_sult() -> Self {
        Self {
            a: 0.00022,
            b: 0.0000027,
            c: 1.124,
        }
    }
}

impl MortalityLaw for GompertzMakeham {
    #[verified_engine::verified]
    fn force_of_mortality(&self, age: f64) -> f64 {
        let x = age.max(0.0);
        self.a + self.b * pow(self.c, x)
    }

    #[verified_engine::verified]
    fn survival_probability(&self, age: f64, duration: f64) -> f64 {
        if duration <= 0.0 {
            return 1.0;
        }
        let x = age.max(0.0);
        let ln_c = log(self.c);
        let cum_hazard =
            self.a * duration + self.b * pow(self.c, x) * (pow(self.c, duration) - 1.0) / ln_c;
        if !cum_hazard.is_finite() || cum_hazard > 700.0 {
            0.0
        } else {
            exp(-cum_hazard).clamp(0.0, 1.0)
        }
    }
}

/// Weibull hazard mortality law: $\mu_x = (k / \lambda)(x / \lambda)^{k - 1}$.
///
/// Reference: Dickson, Hardy & Waters (2020), DOI: `10.1017/9781108784184`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Computes ${}_t p_x = \exp(-((x+t)/\lambda)^k + (x/\lambda)^k)$ directly in log space.
///
/// # Domain of Validity
/// Requires shape $k > 0$ and scale $\lambda > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WeibullMortality {
    /// Weibull shape parameter $k > 0$.
    pub shape: f64,
    /// Weibull scale parameter $\lambda > 0$.
    pub scale: f64,
}

impl WeibullMortality {
    /// Constructs a validated Weibull mortality law.
    #[verified_engine::verified]
    pub fn new(shape: f64, scale: f64) -> Result<Self, ActuarialError> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "shape",
                value: shape,
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "scale",
                value: scale,
            });
        }
        Ok(Self { shape, scale })
    }
}

impl MortalityLaw for WeibullMortality {
    #[verified_engine::verified]
    fn force_of_mortality(&self, age: f64) -> f64 {
        let x = age.max(1e-12);
        (self.shape / self.scale) * pow(x / self.scale, self.shape - 1.0)
    }

    #[verified_engine::verified]
    fn survival_probability(&self, age: f64, duration: f64) -> f64 {
        if duration <= 0.0 {
            return 1.0;
        }
        let x = age.max(0.0);
        let cum = pow((x + duration) / self.scale, self.shape) - pow(x / self.scale, self.shape);
        if !cum.is_finite() || cum > 700.0 {
            0.0
        } else {
            exp(-cum).clamp(0.0, 1.0)
        }
    }
}

/// Memoryless constant force of mortality baseline: $\mu_x = \mu$.
///
/// Used to quantify the reserve bias of constant-hazard approximations (${}_t V_x \equiv 0$).
///
/// Reference: Dickson, Hardy & Waters (2020), DOI: `10.1017/9781108784184`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Exact closed-form exponential decay $\exp(-\mu t)$ without discretization error.
///
/// # Domain of Validity
/// Requires finite $\mu > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConstantHazard {
    /// Constant instantaneous force of mortality $\mu > 0$.
    pub mu: f64,
}

impl ConstantHazard {
    /// Constructs a validated constant-hazard mortality law.
    #[verified_engine::verified]
    pub fn new(mu: f64) -> Result<Self, ActuarialError> {
        if !mu.is_finite() || mu <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "mu",
                value: mu,
            });
        }
        Ok(Self { mu })
    }
}

impl MortalityLaw for ConstantHazard {
    #[verified_engine::verified]
    fn force_of_mortality(&self, _age: f64) -> f64 {
        self.mu
    }

    #[verified_engine::verified]
    fn survival_probability(&self, _age: f64, duration: f64) -> f64 {
        if duration <= 0.0 {
            return 1.0;
        }
        exp(-(self.mu * duration).min(700.0)).clamp(0.0, 1.0)
    }
}

/// Fitted Lee-Carter stochastic mortality model parameters: $\ln m_{x,t} = a_x + b_x \kappa_t$.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LeeCarterFit {
    /// Age-specific average log-mortality profile $a_x$.
    pub a_x: Vec<f64>,
    /// Age-sensitivity loading vector $b_x$ normalized so $\sum_x b_x = 1$.
    pub b_x: Vec<f64>,
    /// Calendar-year mortality index $\kappa_t$ centered so $\sum_t \kappa_t = 0$.
    pub kappa_t: Vec<f64>,
    /// Leading singular value $\sigma_1$ of the centered log-mortality matrix.
    pub leading_singular_value: f64,
}

#[cfg(feature = "alloc")]
impl LeeCarterFit {
    /// Reconstructs central death rate $\hat{m}_{x,t} = \exp(a_x + b_x \kappa_t)$ for indices `(age_idx, year_idx)`.
    #[verified_engine::verified]
    pub fn predicted_rate(&self, age_idx: usize, year_idx: usize) -> Result<f64, ActuarialError> {
        let a = *self
            .a_x
            .get(age_idx)
            .ok_or(ActuarialError::AgeOutOfBounds {
                age: age_idx,
                min_age: 0,
                max_age: self.a_x.len().saturating_sub(1),
            })?;
        let b = self.b_x[age_idx];
        let k = *self
            .kappa_t
            .get(year_idx)
            .ok_or(ActuarialError::DimensionMismatch {
                expected: self.kappa_t.len(),
                actual: year_idx,
            })?;
        Ok(exp(a + b * k))
    }
}

/// Fits a Lee-Carter model $\ln m_{x,t} = a_x + b_x \kappa_t$ into caller-supplied buffers with zero heap allocations.
///
/// Reference: Lee & Carter (1992), *JASA* 87(419), DOI: `10.1080/01621459.1992.10475265`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Uses deterministic power iteration on the centered log-mortality matrix $Z = \ln m - a_x \mathbf{1}^T$
/// with unit-norm re-orthogonalization and identifiability normalization $\sum_x b_x = 1, \sum_t \kappa_t = 0$.
///
/// # Domain of Validity
/// Requires `n_ages >= 2`, `n_years >= 2`, `rates.len() == n_ages * n_years` with strictly positive finite rates,
/// `a_out.len() >= n_ages`, `b_out.len() >= n_ages`, `k_out.len() >= n_years`, and `z_scratch.len() >= n_ages * n_years`.
#[verified_engine::verified]
#[allow(clippy::too_many_arguments)]
pub fn fit_lee_carter_into(
    rates: &[f64],
    n_ages: usize,
    n_years: usize,
    a_out: &mut [f64],
    b_out: &mut [f64],
    k_out: &mut [f64],
    z_scratch: &mut [f64],
) -> Result<f64, ActuarialError> {
    let total = n_ages.saturating_mul(n_years);
    if n_ages < 2 || n_years < 2 || rates.len() != total {
        return Err(ActuarialError::DimensionMismatch {
            expected: total.max(4),
            actual: rates.len(),
        });
    }
    if a_out.len() < n_ages
        || b_out.len() < n_ages
        || k_out.len() < n_years
        || z_scratch.len() < total
    {
        return Err(ActuarialError::InsufficientScratch {
            required: total,
            actual: z_scratch
                .len()
                .min(a_out.len())
                .min(b_out.len())
                .min(k_out.len()),
        });
    }
    center_log_rates(rates, n_ages, n_years, a_out, z_scratch)?;
    let sigma = rank1_power_svd(z_scratch, n_ages, n_years, b_out, k_out);
    normalize_lee_carter(n_ages, n_years, sigma, b_out, k_out)?;
    Ok(sigma)
}

#[verified_engine::verified]
fn center_log_rates(
    rates: &[f64],
    n_ages: usize,
    n_years: usize,
    a_out: &mut [f64],
    z_scratch: &mut [f64],
) -> Result<(), ActuarialError> {
    let inv_years = 1.0 / (n_years as f64);
    for ((rate_row, z_row), a_slot) in rates
        .chunks_exact(n_years)
        .zip(z_scratch.chunks_exact_mut(n_years))
        .zip(a_out.iter_mut())
        .take(n_ages)
    {
        let mut sum = 0.0;
        for (&r, z_cell) in rate_row.iter().zip(z_row.iter_mut()) {
            if !r.is_finite() || r <= 0.0 {
                return Err(ActuarialError::InvalidParameter {
                    name: "death_rate",
                    value: r,
                });
            }
            let lr = log(r);
            *z_cell = lr;
            sum += lr;
        }
        let mean = sum * inv_years;
        *a_slot = mean;
        for z_cell in z_row.iter_mut() {
            *z_cell -= mean;
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn rank1_power_svd(z: &[f64], n_ages: usize, n_years: usize, u: &mut [f64], v: &mut [f64]) -> f64 {
    let mut init_norm_sq = 0.0;
    for (j, vj) in v.iter_mut().take(n_years).enumerate() {
        let val = (j as f64) - 0.5 * ((n_years - 1) as f64) + 0.125;
        *vj = val;
        init_norm_sq += val * val;
    }
    let init_norm = sqrt(init_norm_sq.max(1e-12));
    for vj in v.iter_mut().take(n_years) {
        *vj /= init_norm;
    }
    let mut sigma = 0.0;
    for _ in 0..80 {
        let mut u_norm_sq = 0.0;
        for (z_row, ui) in z.chunks_exact(n_years).zip(u.iter_mut()).take(n_ages) {
            let acc: f64 = z_row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
            *ui = acc;
            u_norm_sq += acc * acc;
        }
        let u_norm = sqrt(u_norm_sq);
        if u_norm <= 1e-15 {
            return 0.0;
        }
        for ui in u.iter_mut().take(n_ages) {
            *ui /= u_norm;
        }
        for vj in v.iter_mut().take(n_years) {
            *vj = 0.0;
        }
        for (z_row, &ui) in z.chunks_exact(n_years).zip(u.iter()).take(n_ages) {
            for (&zij, vj) in z_row.iter().zip(v.iter_mut()) {
                *vj += zij * ui;
            }
        }
        let v_norm_sq: f64 = v.iter().take(n_years).map(|&x| x * x).sum();
        sigma = sqrt(v_norm_sq);
        if sigma <= 1e-15 {
            return 0.0;
        }
        for vj in v.iter_mut().take(n_years) {
            *vj /= sigma;
        }
    }
    sigma
}

#[verified_engine::verified]
fn normalize_lee_carter(
    n_ages: usize,
    n_years: usize,
    sigma: f64,
    b_out: &mut [f64],
    k_out: &mut [f64],
) -> Result<(), ActuarialError> {
    let b_sum: f64 = b_out.iter().take(n_ages).sum();
    if b_sum.abs() <= 1e-15 {
        return Err(ActuarialError::NumericalInstability {
            reason: "Lee-Carter age loadings sum to zero",
        });
    }
    for b in b_out.iter_mut().take(n_ages) {
        *b /= b_sum;
    }
    let mut k_mean = 0.0;
    for k in k_out.iter_mut().take(n_years) {
        *k *= sigma * b_sum;
        k_mean += *k;
    }
    k_mean /= n_years as f64;
    for k in k_out.iter_mut().take(n_years) {
        *k -= k_mean;
    }
    Ok(())
}

/// Allocates and fits a Lee-Carter model $\ln m_{x,t} = a_x + b_x \kappa_t$ from row-major `n_ages x n_years` death rates.
///
/// Reference: Lee & Carter (1992), *JASA* 87(419), DOI: `10.1080/01621459.1992.10475265`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Delegates to [`fit_lee_carter_into`] with deterministic power iteration.
///
/// # Domain of Validity
/// Requires `n_ages >= 2`, `n_years >= 2`, and strictly positive finite central death rates.
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn fit_lee_carter(
    rates: &[f64],
    n_ages: usize,
    n_years: usize,
) -> Result<LeeCarterFit, ActuarialError> {
    let mut a_x = vec![0.0; n_ages];
    let mut b_x = vec![0.0; n_ages];
    let mut kappa_t = vec![0.0; n_years];
    let mut scratch = vec![0.0; n_ages.saturating_mul(n_years)];
    let sigma = fit_lee_carter_into(
        rates,
        n_ages,
        n_years,
        &mut a_x,
        &mut b_x,
        &mut kappa_t,
        &mut scratch,
    )?;
    Ok(LeeCarterFit {
        a_x,
        b_x,
        kappa_t,
        leading_singular_value: sigma,
    })
}
