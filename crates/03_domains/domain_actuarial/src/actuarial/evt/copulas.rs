// [cite:actuarial_mathematics]
//! Lower- and upper-tail-dependent copulas (`Clayton`, `Gumbel`, `Student-t`) and Gaussian crash baseline.

use super::copulas_special::{
    standard_normal_cdf, standard_normal_inv, student_t_cdf, student_t_inv,
};
use crate::error::ActuarialError;
use core::f64::consts::PI;
use libm::{asin, exp, lgamma, log, pow, sqrt};

/// Clayton Archimedean copula capturing asymmetric lower-tail crash dependence.
///
/// $$C_\theta(u_1, \dots, u_d) = \left(\sum_{j=1}^d u_j^{-\theta} - d + 1\right)^{-1/\theta},
/// \qquad \lambda_L = 2^{-1/\theta}$$
///
/// Reference: Clayton (1978), *Biometrika* 65(1), DOI: `10.1093/biomet/65.1.141`;
/// Nelsen (2006), DOI: `10.1007/0-387-28678-0`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Exact closed-form generator evaluation with zero heap allocations and Fréchet clamping.
///
/// # Domain of Validity
/// Requires finite $\theta > 0$ and marginal probabilities $u_j \in [0, 1]$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClaytonCopula {
    /// Positive dependence parameter $\theta > 0$.
    pub theta: f64,
}

impl ClaytonCopula {
    /// Constructs a validated [`ClaytonCopula`].
    #[verified_engine::verified]
    pub fn new(theta: f64) -> Result<Self, ActuarialError> {
        if !theta.is_finite() || theta <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "theta",
                value: theta,
            });
        }
        Ok(Self { theta })
    }

    /// Calibrates $\theta = 2 \tau / (1 - \tau)$ from Kendall's rank correlation $\tau \in (0, 1)$.
    #[verified_engine::verified]
    pub fn from_kendall_tau(tau: f64) -> Result<Self, ActuarialError> {
        if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "tau",
                value: tau,
            });
        }
        Self::new(2.0 * tau / (1.0 - tau))
    }

    /// Calibrates $\theta$ to match the Kendall's $\tau = \frac{2}{\pi}\arcsin(\rho)$ of a
    /// Gaussian copula with correlation $\rho \in (0, 1)$.
    #[verified_engine::verified]
    pub fn from_gaussian_rho(rho: f64) -> Result<Self, ActuarialError> {
        if !rho.is_finite() || rho <= 0.0 || rho >= 1.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "rho",
                value: rho,
            });
        }
        let tau = (2.0 / PI) * asin(rho);
        Self::from_kendall_tau(tau)
    }

    /// Analytical lower-tail dependence coefficient $\lambda_L = 2^{-1/\theta}$.
    #[must_use]
    pub fn lower_tail_dependence(&self) -> f64 {
        pow(2.0, -1.0 / self.theta)
    }

    /// Analytical upper-tail dependence coefficient ($\lambda_U = 0$ for Clayton).
    #[must_use]
    pub const fn upper_tail_dependence(&self) -> f64 {
        0.0
    }

    /// Evaluates the $d$-dimensional Clayton copula CDF $C_\theta(u_1, \dots, u_d)$.
    #[verified_engine::verified]
    pub fn cdf(&self, u: &[f64]) -> Result<f64, ActuarialError> {
        if u.is_empty() {
            return Err(ActuarialError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let mut sum = 1.0 - (u.len() as f64);
        for &ui in u {
            if !ui.is_finite() || !(0.0..=1.0).contains(&ui) {
                return Err(ActuarialError::InvalidParameter {
                    name: "u",
                    value: ui,
                });
            }
            if ui == 0.0 {
                return Ok(0.0);
            }
            sum += pow(ui, -self.theta);
        }
        if sum <= 0.0 {
            return Ok(0.0);
        }
        Ok(pow(sum, -1.0 / self.theta).clamp(0.0, 1.0))
    }
}

/// Gumbel-Hougaard extreme-value Archimedean copula capturing upper-tail catastrophe dependence.
///
/// $$C_\theta(u_1, \dots, u_d) = \exp\!\left(-\left[\sum_{j=1}^d (-\ln u_j)^\theta\right]^{1/\theta}\right),
/// \qquad \lambda_U = 2 - 2^{1/\theta}$$
///
/// Reference: Gumbel (1960); Nelsen (2006), DOI: `10.1007/0-387-28678-0`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Exact closed-form evaluation with zero heap allocations; handles $u_j = 0$ and $u_j = 1$ cleanly.
///
/// # Domain of Validity
/// Requires finite $\theta \ge 1$ and marginal probabilities $u_j \in [0, 1]$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GumbelCopula {
    /// Dependence parameter $\theta \ge 1$ ($\theta = 1$ is independence).
    pub theta: f64,
}

impl GumbelCopula {
    /// Constructs a validated [`GumbelCopula`].
    #[verified_engine::verified]
    pub fn new(theta: f64) -> Result<Self, ActuarialError> {
        if !theta.is_finite() || theta < 1.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "theta",
                value: theta,
            });
        }
        Ok(Self { theta })
    }

    /// Calibrates $\theta = 1 / (1 - \tau)$ from Kendall's rank correlation $\tau \in [0, 1)$.
    #[verified_engine::verified]
    pub fn from_kendall_tau(tau: f64) -> Result<Self, ActuarialError> {
        if !tau.is_finite() || !(0.0..1.0).contains(&tau) {
            return Err(ActuarialError::InvalidParameter {
                name: "tau",
                value: tau,
            });
        }
        Self::new(1.0 / (1.0 - tau))
    }

    /// Calibrates $\theta$ to match Kendall's $\tau = \frac{2}{\pi}\arcsin(\rho)$ for $\rho \in [0, 1)$.
    #[verified_engine::verified]
    pub fn from_gaussian_rho(rho: f64) -> Result<Self, ActuarialError> {
        if !rho.is_finite() || !(0.0..1.0).contains(&rho) {
            return Err(ActuarialError::InvalidParameter {
                name: "rho",
                value: rho,
            });
        }
        let tau = (2.0 / PI) * asin(rho);
        Self::from_kendall_tau(tau)
    }

    /// Analytical upper-tail dependence coefficient $\lambda_U = 2 - 2^{1/\theta}$.
    #[must_use]
    pub fn upper_tail_dependence(&self) -> f64 {
        (2.0 - pow(2.0, 1.0 / self.theta)).clamp(0.0, 1.0)
    }

    /// Analytical lower-tail dependence coefficient ($\lambda_L = 0$ for Gumbel).
    #[must_use]
    pub const fn lower_tail_dependence(&self) -> f64 {
        0.0
    }

    /// Evaluates the $d$-dimensional Gumbel copula CDF $C_\theta(u_1, \dots, u_d)$.
    #[verified_engine::verified]
    pub fn cdf(&self, u: &[f64]) -> Result<f64, ActuarialError> {
        if u.is_empty() {
            return Err(ActuarialError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let mut sum = 0.0;
        for &ui in u {
            if !ui.is_finite() || !(0.0..=1.0).contains(&ui) {
                return Err(ActuarialError::InvalidParameter {
                    name: "u",
                    value: ui,
                });
            }
            if ui == 0.0 {
                return Ok(0.0);
            }
            if ui < 1.0 {
                sum += pow(-log(ui), self.theta);
            }
        }
        Ok(exp(-pow(sum, 1.0 / self.theta)).clamp(0.0, 1.0))
    }
}

/// Elliptical Student-$t_\nu$ copula with symmetric lower and upper tail dependence.
///
/// For equicorrelated perils ($\rho \in [0, 1)$), the joint tail probability satisfies the exact
/// 1-factor representation:
/// $$C_{\nu,\rho}(q, \dots, q) = \mathbb{E}_{W \sim \chi^2_\nu / \nu,\, Y \sim \mathcal{N}(0,1)}
/// \!\left[\Phi\!\left(\frac{t_\nu^{-1}(q)\sqrt{W} - \sqrt{\rho}\,Y}{\sqrt{1 - \rho}}\right)^d\right]$$
///
/// Reference: Demarta & McNeil (2005), *Int. Stat. Rev.* 73(1), DOI: `10.1111/j.1751-5823.2005.tb00254.x`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Evaluates the 1-factor integral deterministically via 2D midpoint quadrature over the
/// $\chi^2_\nu$ mixing variable and standard normal factor with zero heap allocations.
///
/// # Domain of Validity
/// Requires finite degrees of freedom $\nu > 0$ and correlation $\rho \in [0, 1)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StudentTCopula {
    /// Degrees of freedom $\nu > 0$ (smaller $\nu$ implies heavier joint tails).
    pub nu: f64,
    /// Equicorrelation parameter $\rho \in [0, 1)$.
    pub rho: f64,
}

impl StudentTCopula {
    /// Constructs a validated equicorrelated [`StudentTCopula`].
    #[verified_engine::verified]
    pub fn new(nu: f64, rho: f64) -> Result<Self, ActuarialError> {
        if !nu.is_finite() || nu <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "nu",
                value: nu,
            });
        }
        if !rho.is_finite() || !(0.0..1.0).contains(&rho) {
            return Err(ActuarialError::InvalidParameter {
                name: "rho",
                value: rho,
            });
        }
        Ok(Self { nu, rho })
    }

    /// Analytical symmetric lower and upper tail dependence coefficient
    /// $\lambda = 2 \, t_{\nu+1}\!\left(-\sqrt{(\nu + 1)(1 - \rho)/(1 + \rho)}\right)$.
    #[verified_engine::verified]
    pub fn tail_dependence(&self) -> f64 {
        let arg = -sqrt((self.nu + 1.0) * (1.0 - self.rho) / (1.0 + self.rho));
        (2.0 * student_t_cdf(arg, self.nu + 1.0)).clamp(0.0, 1.0)
    }

    /// Evaluates the $d$-dimensional symmetric joint lower-tail probability $C_{\nu,\rho}(q, \dots, q)$
    /// with zero heap allocations.
    #[verified_engine::verified]
    pub fn equicorr_joint_tail(&self, d: usize, q: f64) -> Result<f64, ActuarialError> {
        if d == 0 {
            return Err(ActuarialError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(ActuarialError::InvalidParameter {
                name: "q",
                value: q,
            });
        }
        if q == 0.0 || q == 1.0 || d == 1 {
            return Ok(q);
        }
        let t_q = student_t_inv(q, self.nu);
        let sqrt_rho = sqrt(self.rho);
        let sqrt_one_minus_rho = sqrt(1.0 - self.rho);
        let half_nu = 0.5 * self.nu;
        let log_norm = half_nu * log(0.5) - lgamma(half_nu);
        let s_max = (self.nu + 10.0 * sqrt(2.0 * self.nu)).max(32.0);
        let ns = 80usize;
        let ny = 80usize;
        let ds = s_max / (ns as f64);
        let dy = 14.0 / (ny as f64);
        let inv_sqrt_2pi = 1.0 / sqrt(2.0 * PI);
        let mut total = 0.0;
        for is_idx in 0..ns {
            let s = ((is_idx as f64) + 0.5) * ds;
            let pdf_s = exp(log_norm + (half_nu - 1.0) * log(s) - 0.5 * s);
            let sw = sqrt(s / self.nu);
            let mut inner = 0.0;
            for iy in 0..ny {
                let y = -7.0 + ((iy as f64) + 0.5) * dy;
                let phi_y = exp(-0.5 * y * y) * inv_sqrt_2pi;
                let cond = standard_normal_cdf((t_q * sw - sqrt_rho * y) / sqrt_one_minus_rho);
                inner += pow(cond, d as f64) * phi_y * dy;
            }
            total += inner * pdf_s * ds;
        }
        Ok(total.clamp(0.0, q))
    }
}

/// Evaluates the $d$-dimensional equicorrelated Gaussian copula joint tail probability
/// $C_{\text{Gauss},\rho}(q, \dots, q)$ via 1-factor quadrature with zero heap allocations.
///
/// $$C_{\text{Gauss},\rho}(q, \dots, q) = \int_{-\infty}^{\infty}
/// \Phi\!\left(\frac{\Phi^{-1}(q) - \sqrt{\rho}\,y}{\sqrt{1 - \rho}}\right)^d \phi(y)\,dy$$
///
/// Reference: Li (2000); Nelsen (2006), DOI: `10.1007/0-387-28678-0`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Uses 200-point midpoint quadrature over $y \in [-8, 8]$ with zero heap allocations.
///
/// # Domain of Validity
/// Requires $d \ge 1$, $\rho \in [0, 1)$, and $q \in [0, 1]$.
#[verified_engine::verified]
pub fn equicorr_gaussian_joint_tail(d: usize, rho: f64, q: f64) -> Result<f64, ActuarialError> {
    if d == 0 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    if !rho.is_finite() || !(0.0..1.0).contains(&rho) {
        return Err(ActuarialError::InvalidParameter {
            name: "rho",
            value: rho,
        });
    }
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Err(ActuarialError::InvalidParameter {
            name: "q",
            value: q,
        });
    }
    if q == 0.0 || q == 1.0 || d == 1 {
        return Ok(q);
    }
    let z_q = standard_normal_inv(q);
    let sqrt_rho = sqrt(rho);
    let sqrt_one_minus_rho = sqrt(1.0 - rho);
    let n = 200usize;
    let dy = 16.0 / (n as f64);
    let inv_sqrt_2pi = 1.0 / sqrt(2.0 * PI);
    let mut sum = 0.0;
    for i in 0..n {
        let y = -8.0 + ((i as f64) + 0.5) * dy;
        let phi_y = exp(-0.5 * y * y) * inv_sqrt_2pi;
        let cond = standard_normal_cdf((z_q - sqrt_rho * y) / sqrt_one_minus_rho);
        sum += pow(cond, d as f64) * phi_y * dy;
    }
    Ok(sum.clamp(0.0, q))
}

/// Side-by-side joint crash probability comparison across Gaussian, Student-$t$, Clayton, and Gumbel copulas.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CopulaTailComparison {
    /// Gaussian joint crash probability.
    pub gaussian: f64,
    /// Student-$t_\nu$ joint crash probability.
    pub student_t: f64,
    /// Clayton ($\tau$-matched) joint lower-tail crash probability.
    pub clayton: f64,
    /// Gumbel ($\tau$-matched) joint lower-tail crash probability.
    pub gumbel_lower: f64,
    /// Gumbel ($\tau$-matched) joint upper-tail catastrophe survival probability.
    pub gumbel_upper: f64,
    /// Clayton-to-Gaussian crash amplification ratio.
    pub clayton_amplification: f64,
    /// Student-$t$-to-Gaussian crash amplification ratio.
    pub student_t_amplification: f64,
}

/// Compares simultaneous $d$-peril crash probabilities at marginal quantile $q$ across
/// Gaussian, Student-$t_\nu$, Kendall-$\tau$-matched Clayton, and Gumbel copulas.
///
/// Reference: Demarta & McNeil (2005), DOI: `10.1111/j.1751-5823.2005.tb00254.x`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Evaluates all four copulas deterministically without Monte Carlo variance.
///
/// # Domain of Validity
/// Requires $d \ge 2$, $\rho \in (0, 1)$, $\nu > 0$, and $q \in (0, 0.5]$.
#[verified_engine::verified]
pub fn compare_tail_crash_copulas(
    d: usize,
    rho: f64,
    nu: f64,
    q: f64,
) -> Result<CopulaTailComparison, ActuarialError> {
    let gaussian = equicorr_gaussian_joint_tail(d, rho, q)?;
    let student_t = StudentTCopula::new(nu, rho)?.equicorr_joint_tail(d, q)?;
    let clayton_cop = ClaytonCopula::from_gaussian_rho(rho)?;
    let gumbel_cop = GumbelCopula::from_gaussian_rho(rho)?;
    let clayton = pow(
        (d as f64) * pow(q, -clayton_cop.theta) - ((d - 1) as f64),
        -1.0 / clayton_cop.theta,
    )
    .clamp(0.0, q);
    let gumbel_lower = exp(-pow(
        (d as f64) * pow(-log(q), gumbel_cop.theta),
        1.0 / gumbel_cop.theta,
    ))
    .clamp(0.0, q);
    // Survival Gumbel upper-tail probability via inclusion-exclusion / bivariate-consistent upper bound for d=2 or survival dual:
    let gumbel_upper = if d == 2 {
        let c1mq = exp(-pow(
            2.0 * pow(-log(1.0 - q), gumbel_cop.theta),
            1.0 / gumbel_cop.theta,
        ));
        (1.0 - 2.0 * (1.0 - q) + c1mq).clamp(0.0, q)
    } else {
        // Upper tail probability of survival Gumbel (Clayton-dual upper tail):
        (gumbel_cop.upper_tail_dependence() * q).clamp(0.0, q)
    };
    let clayton_amplification = if gaussian > 0.0 {
        clayton / gaussian
    } else {
        1.0
    };
    let student_t_amplification = if gaussian > 0.0 {
        student_t / gaussian
    } else {
        1.0
    };
    Ok(CopulaTailComparison {
        gaussian,
        student_t,
        clayton,
        gumbel_lower,
        gumbel_upper,
        clayton_amplification,
        student_t_amplification,
    })
}
