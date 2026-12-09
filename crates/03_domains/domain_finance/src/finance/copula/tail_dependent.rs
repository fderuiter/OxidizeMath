//! Tail-dependent copulas (`Clayton`, `Gumbel`, and `Student-t`) for joint extreme-event
//! crash probability modeling alongside [`super::GaussianCopula`].

use super::core::Probability;
use super::transforms::{inverse_standard_normal, standard_normal_cdf};
use crate::error::CopulaError;
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use pure_math::pure_math::special_functions::distributions::students_t_inverse_cdf;
use serde::{Deserialize, Serialize};

/// Copula family selector for joint tail-risk evaluation.
///
/// $$ \lambda_L^{\text{Clayton}} = 2^{-1/\theta}, \quad \lambda_U^{\text{Gumbel}} = 2 - 2^{1/\theta}, \quad \lambda^{\text{Gaussian}} = 0 $$
///
/// Reference: McNeil, A. J., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management*
/// (2nd ed., Ch. 7, DOI: `10.1515/9781400866281`); `docs/math_specs/domain_actuarial.md`.
///
/// # Stability
/// All parameterizations guard against singular boundaries ($\theta \to 0$, $\nu \le 1$) and
/// clamp evaluated copula CDF values to $[0, 1]$.
///
/// # Domain of Validity
/// - `Gaussian`: any valid correlation $\rho \in (-1, 1)$.
/// - `StudentT { nu }`: degrees of freedom $\nu > 1$.
/// - `Clayton { theta }`: dependence parameter $\theta > 0$ (lower tail dependence).
/// - `Gumbel { theta }`: dependence parameter $\theta \ge 1$ (upper tail dependence).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CopulaFamily {
    /// Gaussian copula with zero asymptotic tail dependence ($\lambda_L = \lambda_U = 0$).
    Gaussian,
    /// Elliptical Student-$t_\nu$ copula with symmetric lower and upper tail dependence.
    StudentT {
        /// Degrees of freedom $\nu > 1$.
        nu: f64,
    },
    /// Archimedean Clayton copula with lower tail dependence $\lambda_L = 2^{-1/\theta}$.
    Clayton {
        /// Dependence parameter $\theta > 0$.
        theta: f64,
    },
    /// Archimedean Gumbel copula with upper tail dependence $\lambda_U = 2 - 2^{1/\theta}$.
    Gumbel {
        /// Dependence parameter $\theta \ge 1$.
        theta: f64,
    },
}

/// Archimedean Clayton copula with lower tail dependence $\lambda_L = 2^{-1/\theta}$.
///
/// $$ C_\theta(u_1, \dots, u_d) = \left(\sum_{i=1}^d u_i^{-\theta} - d + 1\right)^{-1/\theta} $$
///
/// Reference: Nelsen, R. B. (2006). *An Introduction to Copulas* (DOI: `10.1007/0-387-28678-0`);
/// `docs/math_specs/domain_actuarial.md`.
///
/// # Stability
/// Evaluates the power sum in `f64` with explicit boundary handling at $u_i \le 0$ and clamping
/// to $[0, 1]$ to avoid overflow for large $\theta$.
///
/// # Domain of Validity
/// Requires $\theta > 0$ and marginal probabilities $u_i \in [0, 1]$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClaytonCopula {
    /// Clayton generator parameter $\theta > 0$.
    pub theta: f64,
}

impl ClaytonCopula {
    /// Constructs a validated Clayton copula with $\theta > 0$.
    #[verified_engine::verified]
    pub fn new(theta: f64) -> Result<Self, CopulaError> {
        if !theta.is_finite() || theta <= 0.0 {
            return Err(CopulaError::Math(MathError::StrictlyOutOfBounds {
                value: theta,
                min: 0.0,
                max: f64::INFINITY,
            }));
        }
        Ok(Self { theta })
    }

    /// Constructs a Clayton copula matched to Kendall's $\tau \in (0, 1)$ via $\theta = 2\tau/(1-\tau)$.
    #[verified_engine::verified]
    pub fn from_kendall_tau(tau: f64) -> Result<Self, CopulaError> {
        if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
            return Err(CopulaError::InvalidCorrelation { value: tau });
        }
        Self::new(2.0 * tau / (1.0 - tau))
    }

    /// Returns the lower tail dependence coefficient $\lambda_L = 2^{-1/\theta}$.
    #[must_use]
    pub fn lower_tail_dependence(&self) -> f64 {
        2.0_f64.powf(-1.0 / self.theta)
    }

    /// Evaluates $C_\theta(u_1, \dots, u_d)$ for arbitrary dimension $d \ge 1$.
    #[verified_engine::verified]
    pub fn cdf(&self, u: &[f64]) -> Result<f64, CopulaError> {
        if u.is_empty() {
            return Err(CopulaError::Math(MathError::DimensionMismatch {
                expected: Dimension(1),
                actual: Dimension(0),
            }));
        }
        let mut has_zero = false;
        let mut u_min = 1.0_f64;
        for &ui in u {
            if !ui.is_finite() || !(0.0..=1.0).contains(&ui) {
                return Err(CopulaError::InvalidProbability { value: ui });
            }
            if ui <= 0.0 {
                has_zero = true;
            } else if ui < u_min {
                u_min = ui;
            }
        }
        if has_zero {
            return Ok(0.0);
        }
        if u_min >= 1.0 {
            return Ok(1.0);
        }
        let ln_u_min = u_min.ln();
        let m = -self.theta * ln_u_min;
        if m <= 1.0 {
            let mut excess = 0.0;
            for &ui in u {
                excess += (-self.theta * ui.ln()).exp_m1();
            }
            if excess <= -1.0 {
                return Ok(0.0);
            }
            return Ok((-excess.ln_1p() / self.theta).exp().clamp(0.0, 1.0));
        }
        let mut scaled_sum = -((u.len() - 1) as f64) * (-m).exp();
        for &ui in u {
            scaled_sum += (-self.theta * (ui.ln() - ln_u_min)).exp();
        }
        if scaled_sum <= 0.0 {
            return Ok(0.0);
        }
        let val = u_min * (-scaled_sum.max(1.0).ln() / self.theta).exp();
        Ok(val.clamp(0.0, 1.0))
    }
}

/// Archimedean Gumbel copula with upper tail dependence $\lambda_U = 2 - 2^{1/\theta}$.
///
/// $$ C_\theta(u_1, \dots, u_d) = \exp\!\left(-\left(\sum_{i=1}^d (-\ln u_i)^\theta\right)^{1/\theta}\right) $$
///
/// Reference: Nelsen, R. B. (2006). *An Introduction to Copulas* (DOI: `10.1007/0-387-28678-0`);
/// `docs/math_specs/domain_actuarial.md`.
///
/// # Stability
/// Uses log-space accumulation $(-\ln u_i)^\theta$ and short-circuits $u_i = 0$ to `0.0`.
///
/// # Domain of Validity
/// Requires $\theta \ge 1$ and marginal probabilities $u_i \in [0, 1]$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GumbelCopula {
    /// Gumbel generator parameter $\theta \ge 1$.
    pub theta: f64,
}

impl GumbelCopula {
    /// Constructs a validated Gumbel copula with $\theta \ge 1$.
    #[verified_engine::verified]
    pub fn new(theta: f64) -> Result<Self, CopulaError> {
        if !theta.is_finite() || theta < 1.0 {
            return Err(CopulaError::Math(MathError::OutOfBounds {
                value: theta,
                min: 1.0,
                max: f64::INFINITY,
            }));
        }
        Ok(Self { theta })
    }

    /// Constructs a Gumbel copula matched to Kendall's $\tau \in [0, 1)$ via $\theta = 1/(1-\tau)$.
    #[verified_engine::verified]
    pub fn from_kendall_tau(tau: f64) -> Result<Self, CopulaError> {
        if !tau.is_finite() || !(0.0..1.0).contains(&tau) {
            return Err(CopulaError::InvalidCorrelation { value: tau });
        }
        Self::new(1.0 / (1.0 - tau))
    }

    /// Returns the upper tail dependence coefficient $\lambda_U = 2 - 2^{1/\theta}$.
    #[must_use]
    pub fn upper_tail_dependence(&self) -> f64 {
        2.0 - 2.0_f64.powf(1.0 / self.theta)
    }

    /// Evaluates $C_\theta(u_1, \dots, u_d)$ for arbitrary dimension $d \ge 1$.
    #[verified_engine::verified]
    pub fn cdf(&self, u: &[f64]) -> Result<f64, CopulaError> {
        if u.is_empty() {
            return Err(CopulaError::Math(MathError::DimensionMismatch {
                expected: Dimension(1),
                actual: Dimension(0),
            }));
        }
        let mut acc = 0.0;
        for &ui in u {
            if !ui.is_finite() || !(0.0..=1.0).contains(&ui) {
                return Err(CopulaError::InvalidProbability { value: ui });
            }
            if ui <= 0.0 {
                return Ok(0.0);
            }
            if ui < 1.0 {
                acc += (-ui.ln()).powf(self.theta);
            }
        }
        Ok((-acc.powf(1.0 / self.theta)).exp().clamp(0.0, 1.0))
    }
}

/// Equicorrelated elliptical Student-$t_\nu$ copula with symmetric tail dependence.
///
/// $$ P(U_1 \le q, \dots, U_d \le q) = \int_0^\infty \int_{-\infty}^\infty \Phi\!\left(\frac{\sqrt{w/\nu}\, t_\nu^{-1}(q) - \sqrt{\rho}\,z}{\sqrt{1-\rho}}\right)^d \phi(z)\,f_{\chi^2_\nu}(w)\,dz\,dw $$
///
/// Reference: Demarta, S., & McNeil, A. J. (2005). *The t Copula and Related Copulas*,
/// Int. Stat. Rev., 73(1), 111–129 (DOI: `10.1111/j.1751-5823.2005.tb00254.x`);
/// `docs/math_specs/domain_actuarial.md`.
///
/// # Stability
/// Evaluates the one-factor scale mixture via deterministic midpoint quadrature over standard
/// normal $z$ and $\chi^2_\nu$ scale $w$ with zero dynamic heap allocation.
///
/// # Domain of Validity
/// Requires $\nu > 1$, equicorrelation $\rho \in [0, 1)$, dimension $d \ge 1$, and $q \in (0, 1)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StudentTCopula {
    /// Degrees of freedom $\nu > 1$.
    pub nu: f64,
    /// Equicorrelation parameter $\rho \in [0, 1)$.
    pub rho: f64,
}

impl StudentTCopula {
    /// Constructs a validated equicorrelated Student-$t_\nu$ copula.
    #[verified_engine::verified]
    pub fn new(nu: f64, rho: f64) -> Result<Self, CopulaError> {
        if !nu.is_finite() || nu <= 1.0 {
            return Err(CopulaError::Math(MathError::StrictlyOutOfBounds {
                value: nu,
                min: 1.0,
                max: f64::INFINITY,
            }));
        }
        if !rho.is_finite() || !(0.0..1.0).contains(&rho) {
            return Err(CopulaError::InvalidCorrelation { value: rho });
        }
        Ok(Self { nu, rho })
    }

    /// Evaluates the equicorrelated joint lower-tail crash probability $C_{t_\nu}(q, \dots, q)$.
    #[verified_engine::verified]
    pub fn equicorr_joint_crash(&self, dim: usize, q: f64) -> Result<f64, CopulaError> {
        if dim == 0 {
            return Err(CopulaError::Math(MathError::DimensionMismatch {
                expected: Dimension(1),
                actual: Dimension(0),
            }));
        }
        if !q.is_finite() || q <= 0.0 || q >= 1.0 {
            return Err(CopulaError::InvalidProbability { value: q });
        }
        let x_q = students_t_inverse_cdf(q, self.nu);
        let sqrt_rho = self.rho.sqrt();
        let sqrt_1m_rho = (1.0 - self.rho).sqrt();
        let half_nu = 0.5 * self.nu;
        let log_norm = half_nu * 2.0_f64.ln() + ln_gamma(half_nu);

        let n_w = 160usize;
        let w_max = (self.nu + 12.0 * (2.0 * self.nu).sqrt()).max(40.0);
        let mut total = 0.0;
        if self.nu <= 2.0 {
            // Singularity-removing substitution w = t^(2/nu) with t = t_max * s^2 clusters
            // nodes near w = 0 where f_{chi^2_nu}(w) ~ w^(nu/2 - 1) diverges for nu in (1, 2).
            let t_max = w_max.powf(half_nu);
            let ds = 1.0 / (n_w as f64);
            let jac_const = (2.0 / self.nu) * 2.0 * t_max;
            for iw in 0..n_w {
                let s = ((iw as f64) + 0.5) * ds;
                let t = t_max * s * s;
                let w = t.powf(2.0 / self.nu);
                let weight = (-0.5 * w - log_norm).exp() * jac_const * s * ds;
                if weight < 1e-18 {
                    continue;
                }
                let inner =
                    student_t_factor_inner((w / self.nu).sqrt(), x_q, sqrt_rho, sqrt_1m_rho, dim)?;
                total += inner * weight;
            }
        } else {
            // Smooth substitution w = u^2 (dw = 2 u du) avoids overflow for large nu.
            let u_max = w_max.sqrt();
            let du = u_max / (n_w as f64);
            for iw in 0..n_w {
                let u = ((iw as f64) + 0.5) * du;
                let w = u * u;
                let weight = 2.0 * ((self.nu - 1.0) * u.ln() - 0.5 * w - log_norm).exp() * du;
                if weight < 1e-18 {
                    continue;
                }
                let inner =
                    student_t_factor_inner(u / self.nu.sqrt(), x_q, sqrt_rho, sqrt_1m_rho, dim)?;
                total += inner * weight;
            }
        }
        Ok(total.clamp(0.0, 1.0))
    }
}

/// Evaluates the joint lower-tail crash probability $P(U_1 \le q, \dots, U_d \le q)$ under an
/// equicorrelated copula family matched to linear correlation $\rho$.
///
/// $$ \tau = \frac{2}{\pi}\arcsin(\rho), \quad \theta_{\text{Clayton}} = \frac{2\tau}{1-\tau}, \quad \theta_{\text{Gumbel}} = \frac{1}{1-\tau} $$
///
/// Reference: McNeil, Frey & Embrechts (2015), DOI: `10.1515/9781400866281`;
/// `docs/math_specs/domain_actuarial.md`.
///
/// # Stability
/// Performs deterministic quadrature with zero dynamic heap allocation for `Gaussian`,
/// `StudentT`, `Clayton`, and `Gumbel` families, clamping results to $[0, 1]$.
///
/// # Domain of Validity
/// Requires `dim >= 1`, `rho in [0, 1)`, and `q in (0, 1)`.
#[verified_engine::verified]
pub fn equicorr_crash_probability(
    family: CopulaFamily,
    dim: usize,
    rho: f64,
    q: f64,
) -> Result<f64, CopulaError> {
    if dim == 0 {
        return Err(CopulaError::Math(MathError::DimensionMismatch {
            expected: Dimension(1),
            actual: Dimension(0),
        }));
    }
    if !rho.is_finite() || !(0.0..1.0).contains(&rho) {
        return Err(CopulaError::InvalidCorrelation { value: rho });
    }
    if !q.is_finite() || q <= 0.0 || q >= 1.0 {
        return Err(CopulaError::InvalidProbability { value: q });
    }
    match family {
        CopulaFamily::Gaussian => gaussian_equicorr_crash(dim, rho, q),
        CopulaFamily::StudentT { nu } => StudentTCopula::new(nu, rho)?.equicorr_joint_crash(dim, q),
        CopulaFamily::Clayton { theta } => {
            let c = ClaytonCopula::new(theta)?;
            let m = -c.theta * q.ln();
            let log_s = (-((dim - 1) as f64) * (-m).exp_m1()).ln_1p();
            Ok((q * (-log_s / c.theta).exp()).clamp(0.0, 1.0))
        }
        CopulaFamily::Gumbel { theta } => {
            let g = GumbelCopula::new(theta)?;
            let acc = (dim as f64) * (-q.ln()).powf(g.theta);
            Ok((-acc.powf(1.0 / g.theta)).exp().clamp(0.0, 1.0))
        }
    }
}

/// Converts a Gaussian linear correlation $\rho \in (-1, 1)$ to Kendall's $\tau = \frac{2}{\pi}\arcsin(\rho)$.
#[must_use]
pub fn kendall_tau_from_gaussian_rho(rho: f64) -> f64 {
    (2.0 / std::f64::consts::PI) * rho.clamp(-0.999_999, 0.999_999).asin()
}

#[verified_engine::verified]
fn gaussian_equicorr_crash(dim: usize, rho: f64, q: f64) -> Result<f64, CopulaError> {
    let x_q = inverse_standard_normal(Probability::new(q)?)?;
    let sqrt_rho = rho.sqrt();
    let sqrt_1m_rho = (1.0 - rho).sqrt();
    let n_z = 200usize;
    let z_min = -7.0;
    let z_max = 7.0;
    let dz = (z_max - z_min) / (n_z as f64);
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let mut sum = 0.0_f64;
    for iz in 0..n_z {
        let z = z_min + ((iz as f64) + 0.5) * dz;
        let phi_z = inv_sqrt_2pi * (-0.5 * z * z).exp();
        let arg = (x_q - sqrt_rho * z) / sqrt_1m_rho;
        let cdf_val = standard_normal_cdf(arg)?.value();
        sum += cdf_val.powi(dim as i32) * phi_z * dz;
    }
    Ok(sum.clamp(0.0, 1.0))
}

#[verified_engine::verified]
fn ln_gamma(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z_m1 = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (z_m1 + i as f64);
    }
    let t = z_m1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_m1 + 0.5) * t.ln() - t + x.ln()
}

#[verified_engine::verified]
fn student_t_factor_inner(
    scale: f64,
    x_q: f64,
    sqrt_rho: f64,
    sqrt_1m_rho: f64,
    dim: usize,
) -> Result<f64, CopulaError> {
    let n_z = 80usize;
    let z_min = -6.5;
    let z_max = 6.5;
    let dz = (z_max - z_min) / (n_z as f64);
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let mut inner = 0.0;
    for iz in 0..n_z {
        let z = z_min + ((iz as f64) + 0.5) * dz;
        let phi_z = inv_sqrt_2pi * (-0.5 * z * z).exp();
        let arg = (scale * x_q - sqrt_rho * z) / sqrt_1m_rho;
        let cdf_val = standard_normal_cdf(arg)?.value();
        inner += cdf_val.powi(dim as i32) * phi_z * dz;
    }
    Ok(inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tail_dependent_copula_crash_amplification() {
        let tau = kendall_tau_from_gaussian_rho(0.45);
        let clayton = ClaytonCopula::from_kendall_tau(tau).unwrap();
        let gumbel = GumbelCopula::from_kendall_tau(tau).unwrap();

        let p_gauss = equicorr_crash_probability(CopulaFamily::Gaussian, 4, 0.45, 0.005).unwrap();
        let p_clayton = equicorr_crash_probability(
            CopulaFamily::Clayton {
                theta: clayton.theta,
            },
            4,
            0.45,
            0.005,
        )
        .unwrap();
        let p_t4 =
            equicorr_crash_probability(CopulaFamily::StudentT { nu: 4.0 }, 4, 0.45, 0.005).unwrap();
        let p_gumbel = equicorr_crash_probability(
            CopulaFamily::Gumbel {
                theta: gumbel.theta,
            },
            4,
            0.45,
            0.005,
        )
        .unwrap();

        assert!((p_clayton - 9.80e-4).abs() < 2e-5, "p_clayton={p_clayton}");
        assert!(p_clayton / p_gauss > 35.0 && p_clayton / p_gauss < 42.0);
        assert!(p_t4 > 3.0e-4 && p_t4 < 3.6e-4, "p_t4={p_t4}");
        assert!(p_gumbel > 0.0 && p_gumbel < p_clayton);
    }
}
