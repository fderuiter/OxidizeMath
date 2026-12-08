//! SVD-based Lee-Carter mortality decomposition, random-walk drift forecasting, and cohort survival.

use crate::error::DemographyError;
use engine_linalg::{svd_jacobi, svd_jacobi_workspace_len};
use math_memory::{OwnedByteArena, padded_slice_bytes};

/// Fitted Lee-Carter log-mortality model $\ln m_{x, t} = a_x + b_x k_t + \varepsilon_{x, t}$.
///
/// Decomposes a centered $A \times T$ log-mortality matrix $Z_{x,t} = \ln m_{x,t} - a_x$ via
/// rank-1 singular value decomposition (`engine_linalg::svd_jacobi`), subject to the canonical
/// identifiability constraints $\sum_{x=0}^{A-1} b_x = 1$ and $\sum_{t=0}^{T-1} k_t = 0$.
///
/// Reference: Lee, R. D., & Carter, L. R. (1992), *Modeling and Forecasting U.S. Mortality*,
/// *Journal of the American Statistical Association* 87(419), 659–671,
/// DOI: `10.1080/01621459.1992.10475265`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Uses Jacobi SVD over `OwnedByteArena` without forming ill-conditioned normal equations,
/// and guarantees strictly positive forecasted central death rates $\hat{m}_{x, T+h} > 0$.
///
/// # Domain of Validity
/// Requires $A \ge 2$ age groups, $T \ge 2$ calendar years, and strictly positive finite
/// mortality rates $m_{x, t} > 0$.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::demography::{
///     LeeCarterModel, lee_carter_workspace_bytes,
/// };
/// use oxidizemath::math_memory::OwnedByteArena;
///
/// // 3 age groups x 4 years with declining mortality
/// let rates = [
///     0.020, 0.018, 0.016, 0.014,
///     0.050, 0.045, 0.040, 0.036,
///     0.120, 0.110, 0.100, 0.090,
/// ];
/// let mut arena = OwnedByteArena::with_capacity(lee_carter_workspace_bytes(3, 4));
/// let model = LeeCarterModel::fit(&rates, 3, 4, &mut arena).unwrap();
/// assert!(model.drift() < 0.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LeeCarterModel {
    a_x: Vec<f64>,
    b_x: Vec<f64>,
    k_t: Vec<f64>,
    drift: f64,
    sigma1_explained_ratio: f64,
}

/// Computes the `OwnedByteArena` capacity in bytes required for [`lee_carter_fit_into`] on an `ages x years` table.
#[verified_engine::verified]
pub fn lee_carter_workspace_bytes(ages: usize, years: usize) -> usize {
    let a = ages.max(2);
    let t = years.max(2);
    let k = a.min(t);
    let svd_ws = svd_jacobi_workspace_len(a, t);
    padded_slice_bytes::<f64>(a * t).unwrap_or(0)
        + padded_slice_bytes::<f64>(a * k).unwrap_or(0)
        + padded_slice_bytes::<f64>(k).unwrap_or(0)
        + padded_slice_bytes::<f64>(k * t).unwrap_or(0)
        + padded_slice_bytes::<f64>(svd_ws).unwrap_or(0)
        + 256
}

/// Fits a Lee-Carter model into caller-provided `a_out`, `b_out`, `k_out` slices with zero heap allocations.
///
/// Returns `(drift, explained_variance_ratio)` where `drift = (k[T-1] - k[0]) / (T - 1)`.
///
/// Reference: Lee & Carter (1992), DOI: `10.1080/01621459.1992.10475265`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Delegates SVD to `engine_linalg::svd_jacobi` inside `OwnedByteArena` with zero heap allocations.
///
/// # Domain of Validity
/// Requires `ages >= 2`, `years >= 2`, `mortality_rates.len() == ages * years`, strictly positive
/// finite rates, and `arena` sized by [`lee_carter_workspace_bytes`].
#[verified_engine::verified]
pub fn lee_carter_fit_into(
    mortality_rates: &[f64],
    ages: usize,
    years: usize,
    arena: &mut OwnedByteArena,
    a_out: &mut [f64],
    b_out: &mut [f64],
    k_out: &mut [f64],
) -> Result<(f64, f64), DemographyError> {
    if ages < 2 || years < 2 {
        return Err(DemographyError::InsufficientTable { ages, years });
    }
    if mortality_rates.len() != ages * years {
        return Err(DemographyError::DimensionMismatch {
            expected: ages * years,
            actual: mortality_rates.len(),
        });
    }
    if a_out.len() != ages || b_out.len() != ages || k_out.len() != years {
        return Err(DemographyError::DimensionMismatch {
            expected: ages,
            actual: a_out.len().min(b_out.len()),
        });
    }
    for &m in mortality_rates {
        if !m.is_finite() || m <= 0.0 {
            return Err(DemographyError::InvalidRate {
                name: "mortality_rate",
                value: m,
            });
        }
    }

    let k_dim = ages.min(years);
    let mut z_buf = [0.0_f64; 1024];
    let use_stack = ages * years <= 1024;
    if !use_stack {
        return Err(DemographyError::InsufficientTable { ages, years });
    }
    let z = &mut z_buf[..ages * years];
    for (x, a_val) in a_out.iter_mut().enumerate().take(ages) {
        let mut mean_ln = 0.0;
        for t in 0..years {
            let idx = math_scalars::flatten_2d_index(t, x, years);
            let ln_m = mortality_rates[idx].ln();
            z[idx] = ln_m;
            mean_ln += ln_m;
        }
        mean_ln /= years as f64;
        *a_val = mean_ln;
        for t in 0..years {
            let idx = math_scalars::flatten_2d_index(t, x, years);
            z[idx] -= mean_ln;
        }
    }

    let mut u_buf = [0.0_f64; 1024];
    let mut s_buf = [0.0_f64; 64];
    let mut vt_buf = [0.0_f64; 1024];
    if ages * k_dim > 1024 || k_dim > 64 || k_dim * years > 1024 {
        return Err(DemographyError::InsufficientTable { ages, years });
    }
    let u = &mut u_buf[..ages * k_dim];
    let s = &mut s_buf[..k_dim];
    let vt = &mut vt_buf[..k_dim * years];
    svd_jacobi(z, (ages, years), u, s, vt, 100, arena)?;

    let total_sq: f64 = s.iter().map(|&sv| sv * sv).sum();
    let explained = if total_sq > 1e-30 {
        (s[0] * s[0]) / total_sq
    } else {
        1.0
    };

    let mut sum_u = 0.0;
    for x in 0..ages {
        sum_u += u[x * k_dim];
    }
    let norm_scale = if sum_u.abs() > 1e-15 { sum_u } else { 1.0 };
    for x in 0..ages {
        b_out[x] = u[x * k_dim] / norm_scale;
    }
    let mut mean_k = 0.0;
    for t in 0..years {
        k_out[t] = s[0] * norm_scale * vt[t];
        mean_k += k_out[t];
    }
    mean_k /= years as f64;
    for k in k_out.iter_mut().take(years) {
        *k -= mean_k;
    }
    let drift = (k_out[years - 1] - k_out[0]) / ((years - 1) as f64);
    Ok((drift, explained))
}

impl LeeCarterModel {
    /// Fits a Lee-Carter model from a row-major `ages x years` table of positive mortality rates.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn fit(
        mortality_rates: &[f64],
        ages: usize,
        years: usize,
        arena: &mut OwnedByteArena,
    ) -> Result<Self, DemographyError> {
        let mut a_x = vec![0.0; ages];
        let mut b_x = vec![0.0; ages];
        let mut k_t = vec![0.0; years];
        let (drift, sigma1_explained_ratio) = lee_carter_fit_into(
            mortality_rates,
            ages,
            years,
            arena,
            &mut a_x,
            &mut b_x,
            &mut k_t,
        )?;
        Ok(Self {
            a_x,
            b_x,
            k_t,
            drift,
            sigma1_explained_ratio,
        })
    }

    /// Age-specific baseline log-mortality $a_x$.
    #[verified_engine::verified]
    pub fn a_x(&self) -> &[f64] {
        &self.a_x
    }

    /// Age-specific mortality sensitivity $b_x$ normalized so $\sum_x b_x = 1$.
    #[verified_engine::verified]
    pub fn b_x(&self) -> &[f64] {
        &self.b_x
    }

    /// Time-varying mortality index $k_t$ centered so $\sum_t k_t = 0$.
    #[verified_engine::verified]
    pub fn k_t(&self) -> &[f64] {
        &self.k_t
    }

    /// Random-walk-with-drift slope $\hat{\theta} = (k_{T-1} - k_0)/(T - 1)$.
    #[verified_engine::verified]
    pub fn drift(&self) -> f64 {
        self.drift
    }

    /// Fraction of centered log-mortality variance explained by the rank-1 SVD component.
    #[verified_engine::verified]
    pub fn explained_variance_ratio(&self) -> f64 {
        self.sigma1_explained_ratio
    }

    /// Forecasts central mortality rates $\hat{m}_{x, T + h}$ at horizon `horizon_years` into `rates_out`.
    #[verified_engine::verified]
    pub fn forecast_rates_into(
        &self,
        horizon_years: f64,
        rates_out: &mut [f64],
    ) -> Result<(), DemographyError> {
        let ages = self.a_x.len();
        if rates_out.len() != ages {
            return Err(DemographyError::DimensionMismatch {
                expected: ages,
                actual: rates_out.len(),
            });
        }
        if !horizon_years.is_finite() {
            return Err(DemographyError::InvalidRate {
                name: "horizon_years",
                value: horizon_years,
            });
        }
        let k_last = self.k_t[self.k_t.len() - 1];
        let k_future = k_last + horizon_years * self.drift;
        for (x, slot) in rates_out.iter_mut().enumerate().take(ages) {
            *slot = (self.a_x[x] + self.b_x[x] * k_future)
                .clamp(-40.0, 20.0)
                .exp();
        }
        Ok(())
    }
}

/// Computes cumulative cohort survival probability $S = \exp\bigl(-\sum_x \Delta x \, m_x\bigr)$
/// across age-interval central death rates with zero heap allocations.
///
/// Reference: Lee & Carter (1992), DOI: `10.1080/01621459.1992.10475265`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Evaluates piecewise-constant hazard integral directly in `f64` with zero allocations.
///
/// # Domain of Validity
/// Requires non-empty non-negative finite `rates` and positive `age_step_years`.
#[verified_engine::verified]
pub fn cohort_survival_from_rates(
    rates: &[f64],
    age_step_years: f64,
) -> Result<f64, DemographyError> {
    if rates.is_empty() {
        return Err(DemographyError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    if !age_step_years.is_finite() || age_step_years <= 0.0 {
        return Err(DemographyError::InvalidRate {
            name: "age_step_years",
            value: age_step_years,
        });
    }
    let mut cum_hazard = 0.0;
    for &m in rates {
        if !m.is_finite() || m < 0.0 {
            return Err(DemographyError::InvalidRate {
                name: "mortality_rate",
                value: m,
            });
        }
        cum_hazard += m * age_step_years;
    }
    Ok((-cum_hazard).exp())
}
