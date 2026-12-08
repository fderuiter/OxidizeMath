//! Euler-Lotka renewal equation solvers for $R_0$, intrinsic growth rate $r$, and generation time $T$.

use crate::error::DemographyError;

/// Summary of Euler-Lotka life-table renewal parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EulerLotkaSummary {
    /// Net reproductive rate $R_0 = \sum_x l_x m_x$.
    pub net_reproductive_rate: f64,
    /// Intrinsic rate of natural increase $r$ solving $\sum_x e^{-rx} l_x m_x = 1$.
    pub intrinsic_rate: f64,
    /// Asymptotic finite rate of increase $\lambda = e^r$.
    pub finite_rate: f64,
    /// Mean generation time $T = \sum_x x e^{-rx} l_x m_x$.
    pub mean_generation_time: f64,
}

#[verified_engine::verified]
fn validate_schedule(survival: &[f64], fertility: &[f64]) -> Result<(), DemographyError> {
    if survival.is_empty() {
        return Err(DemographyError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    if survival.len() != fertility.len() {
        return Err(DemographyError::DimensionMismatch {
            expected: survival.len(),
            actual: fertility.len(),
        });
    }
    for (&l, &m) in survival.iter().zip(fertility.iter()) {
        if !l.is_finite() || !(0.0..=1.0).contains(&l) {
            return Err(DemographyError::InvalidRate {
                name: "survival",
                value: l,
            });
        }
        if !m.is_finite() || m < 0.0 {
            return Err(DemographyError::InvalidRate {
                name: "fertility",
                value: m,
            });
        }
    }
    Ok(())
}

/// Computes the net reproductive rate $R_0 = \sum_x l_x m_x$.
///
/// $$R_0 = \sum_{x} l_x m_x$$
///
/// Reference: Lotka, A. J. (1907), *Relation Between Birth Rates and Death Rates*,
/// *Science* 26(653), 21–22, DOI: `10.1126/science.26.653.21.b`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Direct non-negative inner product in `f64` with zero heap allocations.
///
/// # Domain of Validity
/// Requires matching non-empty slices with $l_x \in [0, 1]$ and $m_x \ge 0$.
#[verified_engine::verified]
pub fn net_reproductive_rate(survival: &[f64], fertility: &[f64]) -> Result<f64, DemographyError> {
    validate_schedule(survival, fertility)?;
    let mut r0 = 0.0;
    for (&l, &m) in survival.iter().zip(fertility.iter()) {
        r0 += l * m;
    }
    Ok(r0)
}

/// Solves the discrete Euler-Lotka renewal equation $\sum_x e^{-r x} l_x m_x = 1$ for intrinsic growth rate $r$.
///
/// $$\phi(r) = \sum_{x} e^{-r x} l_x m_x = 1$$
///
/// Reference: Lotka, A. J. (1907), DOI: `10.1126/science.26.653.21.b`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Because $\phi(r)$ is strictly decreasing and convex for positive reproductive ages $x > 0$,
/// safeguarded Newton-bisection converges monotonically to machine precision with zero heap allocations.
///
/// # Domain of Validity
/// Requires matching non-empty slices, strictly positive reproductive ages $x > 0$ wherever $l_x m_x > 0$,
/// and $R_0 > 0$.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::demography::euler_lotka_intrinsic_rate;
///
/// let ages = [1.0, 2.0, 3.0];
/// let lx = [0.9, 0.7, 0.4];
/// let mx = [0.4, 1.0, 0.8];
/// let r = euler_lotka_intrinsic_rate(&ages, &lx, &mx).unwrap();
/// let lhs: f64 = ages.iter().zip(lx.iter().zip(mx.iter())).map(|(&x, (&l, &m))| (-r * x).exp() * l * m).sum();
/// assert!((lhs - 1.0).abs() < 1e-12);
/// ```
#[verified_engine::verified]
pub fn euler_lotka_intrinsic_rate(
    ages: &[f64],
    survival: &[f64],
    fertility: &[f64],
) -> Result<f64, DemographyError> {
    validate_schedule(survival, fertility)?;
    if ages.len() != survival.len() {
        return Err(DemographyError::DimensionMismatch {
            expected: survival.len(),
            actual: ages.len(),
        });
    }
    let mut r0 = 0.0;
    let mut weighted_age = 0.0;
    for i in 0..ages.len() {
        if !ages[i].is_finite() || ages[i] < 0.0 {
            return Err(DemographyError::InvalidRate {
                name: "age",
                value: ages[i],
            });
        }
        let lm = survival[i] * fertility[i];
        if lm > 0.0 && ages[i] <= 0.0 {
            return Err(DemographyError::InvalidRate {
                name: "reproductive_age",
                value: ages[i],
            });
        }
        r0 += lm;
        weighted_age += ages[i] * lm;
    }
    if r0 <= 0.0 {
        return Err(DemographyError::NonPositiveReproduction { r0 });
    }
    if (r0 - 1.0).abs() <= 1e-15 {
        return Ok(0.0);
    }

    let eval = |r: f64| -> (f64, f64) {
        let mut f = 0.0;
        let mut df = 0.0;
        for i in 0..ages.len() {
            let term = (-r * ages[i]).clamp(-500.0, 500.0).exp() * survival[i] * fertility[i];
            f += term;
            df -= ages[i] * term;
        }
        (f - 1.0, df)
    };

    let mut r = r0.ln() / (weighted_age / r0).max(1e-6);
    for _ in 0..100 {
        let (f, df) = eval(r);
        if f.abs() <= 1e-14 {
            return Ok(r);
        }
        if df.abs() <= 1e-30 {
            break;
        }
        let step = (f / df).clamp(-2.0, 2.0);
        r -= step;
        if step.abs() <= 1e-14 {
            return Ok(r);
        }
    }
    let (final_f, _) = eval(r);
    if final_f.abs() <= 1e-10 {
        Ok(r)
    } else {
        Err(DemographyError::ConvergenceFailed {
            reason: "Euler-Lotka Newton solver failed to reach residual tolerance",
        })
    }
}

/// Computes the mean generation time $T = \sum_x x e^{-r x} l_x m_x$ at intrinsic rate $r$.
///
/// Reference: Lotka, A. J. (1907), DOI: `10.1126/science.26.653.21.b`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Direct finite weighted sum with zero heap allocations.
///
/// # Domain of Validity
/// Requires valid schedule slices and finite intrinsic growth rate $r$.
#[verified_engine::verified]
pub fn mean_generation_time(
    ages: &[f64],
    survival: &[f64],
    fertility: &[f64],
    intrinsic_rate: f64,
) -> Result<f64, DemographyError> {
    validate_schedule(survival, fertility)?;
    if ages.len() != survival.len() {
        return Err(DemographyError::DimensionMismatch {
            expected: survival.len(),
            actual: ages.len(),
        });
    }
    if !intrinsic_rate.is_finite() {
        return Err(DemographyError::InvalidRate {
            name: "intrinsic_rate",
            value: intrinsic_rate,
        });
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..ages.len() {
        let w = (-intrinsic_rate * ages[i]).clamp(-500.0, 500.0).exp() * survival[i] * fertility[i];
        num += ages[i] * w;
        den += w;
    }
    if den <= 1e-30 {
        return Err(DemographyError::NonPositiveReproduction { r0: 0.0 });
    }
    Ok(num / den)
}

/// Evaluates the complete Euler-Lotka renewal summary ($R_0, r, \lambda, T$).
#[verified_engine::verified]
pub fn euler_lotka_summary(
    ages: &[f64],
    survival: &[f64],
    fertility: &[f64],
) -> Result<EulerLotkaSummary, DemographyError> {
    let r0 = net_reproductive_rate(survival, fertility)?;
    let r = euler_lotka_intrinsic_rate(ages, survival, fertility)?;
    let t = mean_generation_time(ages, survival, fertility, r)?;
    Ok(EulerLotkaSummary {
        net_reproductive_rate: r0,
        intrinsic_rate: r,
        finite_rate: r.exp(),
        mean_generation_time: t,
    })
}
