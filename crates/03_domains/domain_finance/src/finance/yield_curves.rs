// [cite:quantitative_finance]
//! Affine short-rate term-structure models (Vasicek, Cox-Ingersoll-Ross, and 1-factor Hull-White)
//! with closed-form zero-coupon bond prices, spot yields, forward curves, and exact path steppers.

use engine_diffeq::{CirExactStepper, CirParams, DiffeqError};
use math_commons::primitives::{NonNegativeFloat, PositiveFloat};
use math_rng::OxidizeRng;
use pure_math::pure_math::statistics::ou_process::{
    ExactOuSolver, LongTermMean, OuParams, TimeStep,
};
use thiserror::Error;

/// Errors returned by affine short-rate and yield curve models.
#[derive(Debug, Clone, Copy, PartialEq, Error, math_diagnostics::Diagnostic)]
pub enum YieldCurveError {
    /// Model or maturity parameter violated positivity or finiteness bounds.
    #[error("Invalid yield curve parameter `{parameter}`: {value}")]
    InvalidParameter {
        /// Parameter identifier.
        parameter: &'static str,
        /// Supplied value.
        value: f64,
    },
    /// Caller output buffer length did not match the maturity grid.
    #[error("Output buffer `{buffer}` too small: required {required}, got {actual}")]
    BufferTooSmall {
        /// Buffer identifier.
        buffer: &'static str,
        /// Minimum required length.
        required: usize,
        /// Actual length.
        actual: usize,
    },
    /// Underlying exact CIR stepper error.
    #[error(transparent)]
    Diffeq(#[from] DiffeqError),
}

/// Evaluated term-structure metrics at a single maturity $\tau > 0$.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct YieldCurvePoint {
    /// Time to maturity $\tau$ (years).
    pub maturity: f64,
    /// Zero-coupon bond price $P(t, t+\tau) = A(\tau) e^{-B(\tau) r_t}$.
    pub bond_price: f64,
    /// Continuously compounded spot yield $y(\tau) = -\ln P(t, t+\tau) / \tau$.
    pub spot_yield: f64,
    /// Instantaneous forward rate $f(t, t+\tau) = -\partial_\tau \ln P(t, t+\tau)$.
    pub forward_rate: f64,
}

/// Vasicek (1977) Gaussian affine short-rate model:
/// $$dr_t = \kappa(\theta - r_t)\,dt + \sigma\,dW_t, \qquad P(t, T) = A(\tau) e^{-B(\tau) r_t}.$$
///
/// Reference: Vasicek (1977), *An Equilibrium Characterization of the Term Structure*,
/// *J. Financial Economics* 5(2), 177–188, DOI: 10.1016/0304-405X(77)90016-2.
///
/// # Stability
/// Evaluates $1 - e^{-\kappa\tau} = -\operatorname{expm1}(-\kappa\tau)$ to avoid cancellation as
/// $\kappa\tau \to 0^+$; exact path sampling delegates to [`ExactOuSolver`].
///
/// # Domain of Validity
/// Requires $\kappa > 0$, finite $\theta$, and $\sigma \ge 0$.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VasicekModel {
    /// Mean-reversion speed $\kappa > 0$.
    pub kappa: f64,
    /// Long-run short-rate mean $\theta$.
    pub theta: f64,
    /// Short-rate volatility $\sigma \ge 0$.
    pub sigma: f64,
}

impl VasicekModel {
    /// Validates and constructs a [`VasicekModel`].
    #[verified_engine::verified]
    pub fn try_new(kappa: f64, theta: f64, sigma: f64) -> Result<Self, YieldCurveError> {
        if !kappa.is_finite() || kappa <= 0.0 {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "kappa",
                value: kappa,
            });
        }
        if !theta.is_finite() {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "theta",
                value: theta,
            });
        }
        if !sigma.is_finite() || sigma < 0.0 {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "sigma",
                value: sigma,
            });
        }
        Ok(Self {
            kappa,
            theta,
            sigma,
        })
    }

    /// Computes affine coefficients $(\ln A(\tau), B(\tau))$ for maturity $\tau > 0$.
    #[verified_engine::verified]
    pub fn affine_coeffs(&self, tau: f64) -> Result<(f64, f64), YieldCurveError> {
        if !tau.is_finite() || tau <= 0.0 {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "tau",
                value: tau,
            });
        }
        let b = -(-self.kappa * tau).exp_m1() / self.kappa;
        let r_inf = self.theta - (self.sigma * self.sigma) / (2.0 * self.kappa * self.kappa);
        let ln_a = r_inf * (b - tau) - (self.sigma * self.sigma * b * b) / (4.0 * self.kappa);
        Ok((ln_a, b))
    }

    /// Evaluates zero-coupon bond price, spot yield, and instantaneous forward rate at maturity `tau`.
    #[verified_engine::verified]
    pub fn curve_point(
        &self,
        short_rate: f64,
        tau: f64,
    ) -> Result<YieldCurvePoint, YieldCurveError> {
        if !short_rate.is_finite() {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "short_rate",
                value: short_rate,
            });
        }
        let (ln_a, b) = self.affine_coeffs(tau)?;
        let ln_p = ln_a - b * short_rate;
        let bond_price = ln_p.exp();
        let spot_yield = -ln_p / tau;
        let exp_k = (-self.kappa * tau).exp();
        let r_inf = self.theta - (self.sigma * self.sigma) / (2.0 * self.kappa * self.kappa);
        let forward_rate = r_inf * (1.0 - exp_k)
            + (self.sigma * self.sigma / (2.0 * self.kappa)) * b * exp_k
            + exp_k * short_rate;
        Ok(YieldCurvePoint {
            maturity: tau,
            bond_price,
            spot_yield,
            forward_rate,
        })
    }

    /// Simulates an exact short-rate path into `out` via [`ExactOuSolver`] with zero allocations.
    #[verified_engine::verified]
    pub fn simulate_path_into(
        &self,
        r0: f64,
        dt: f64,
        rng: &mut OxidizeRng,
        out: &mut [f64],
    ) -> Result<(), YieldCurveError> {
        if out.is_empty() {
            return Err(YieldCurveError::BufferTooSmall {
                buffer: "out",
                required: 1,
                actual: 0,
            });
        }
        let mu = LongTermMean::new(self.theta).map_err(|_| YieldCurveError::InvalidParameter {
            parameter: "theta",
            value: self.theta,
        })?;
        let kappa =
            PositiveFloat::new(self.kappa).map_err(|_| YieldCurveError::InvalidParameter {
                parameter: "kappa",
                value: self.kappa,
            })?;
        let sigma =
            NonNegativeFloat::new(self.sigma).map_err(|_| YieldCurveError::InvalidParameter {
                parameter: "sigma",
                value: self.sigma,
            })?;
        let params = OuParams::new(mu, kappa, sigma);
        let step = TimeStep::new(dt).map_err(|_| YieldCurveError::InvalidParameter {
            parameter: "dt",
            value: dt,
        })?;
        let solver = ExactOuSolver::new(params, step);
        solver.simulate_into(r0, out, rng);
        Ok(())
    }
}

/// Cox-Ingersoll-Ross (1985) positivity-preserving affine short-rate model:
/// $$dr_t = \kappa(\theta - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t.$$
///
/// Reference: Cox, Ingersoll & Ross (1985), *Econometrica* 53(2), 385–407,
/// DOI: 10.2307/1911242.
///
/// # Stability
/// Closed-form affine coefficients use $\gamma = \sqrt{\kappa^2 + 2\sigma^2}$ and exact path
/// simulation delegates to [`engine_diffeq::CirExactStepper`] so $r_t \ge 0$ for 100% of paths.
///
/// # Domain of Validity
/// Requires $\kappa > 0$, $\theta \ge 0$, $\sigma \ge 0$, and $r_t \ge 0$.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CirModel {
    /// Underlying validated CIR parameters.
    pub params: CirParams,
}

impl CirModel {
    /// Validates and constructs a [`CirModel`].
    #[verified_engine::verified]
    pub fn try_new(kappa: f64, theta: f64, sigma: f64) -> Result<Self, YieldCurveError> {
        let params = CirParams::try_new(kappa, theta, sigma)?;
        Ok(Self { params })
    }

    /// Returns the Feller ratio $2\kappa\theta / \sigma^2$.
    #[inline]
    #[must_use]
    pub fn feller_ratio(&self) -> f64 {
        self.params.feller_ratio()
    }

    /// Computes affine coefficients $(\ln A(\tau), B(\tau))$ for maturity $\tau > 0$.
    #[verified_engine::verified]
    pub fn affine_coeffs(&self, tau: f64) -> Result<(f64, f64), YieldCurveError> {
        if !tau.is_finite() || tau <= 0.0 {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "tau",
                value: tau,
            });
        }
        let k = self.params.kappa;
        let theta = self.params.theta;
        let s2 = self.params.xi * self.params.xi;
        if s2 == 0.0 {
            let b = -(-k * tau).exp_m1() / k;
            let ln_a = theta * (b - tau);
            return Ok((ln_a, b));
        }
        let h = (k * k + 2.0 * s2).sqrt();
        let one_m_exp = -(-h * tau).exp_m1();
        let exp_neg_ht = (-h * tau).exp();
        let denom = 2.0 * h * exp_neg_ht + (k + h) * one_m_exp;
        let b = (2.0 * one_m_exp) / denom;
        let ln_a_ratio = 0.5 * (k - h) * tau - (((k - h) / (2.0 * h)) * one_m_exp).ln_1p();
        let ln_a = ((2.0 * k * theta) / s2) * ln_a_ratio;
        Ok((ln_a, b))
    }

    /// Evaluates zero-coupon bond price, spot yield, and instantaneous forward rate at maturity `tau`.
    #[verified_engine::verified]
    pub fn curve_point(
        &self,
        short_rate: f64,
        tau: f64,
    ) -> Result<YieldCurvePoint, YieldCurveError> {
        if !short_rate.is_finite() || short_rate < 0.0 {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "short_rate",
                value: short_rate,
            });
        }
        let (ln_a, b) = self.affine_coeffs(tau)?;
        let ln_p = ln_a - b * short_rate;
        let bond_price = ln_p.exp();
        let spot_yield = -ln_p / tau;
        let k = self.params.kappa;
        let theta = self.params.theta;
        let s2 = self.params.xi * self.params.xi;
        let forward_rate = k * theta * b + (1.0 - k * b - 0.5 * s2 * b * b) * short_rate;
        Ok(YieldCurvePoint {
            maturity: tau,
            bond_price,
            spot_yield,
            forward_rate,
        })
    }

    /// Simulates a positivity-preserving exact CIR short-rate path into `out` with zero allocations.
    #[verified_engine::verified]
    pub fn simulate_path_into(
        &self,
        r0: f64,
        dt: f64,
        rng: &mut OxidizeRng,
        out: &mut [f64],
    ) -> Result<(), YieldCurveError> {
        let stepper = CirExactStepper::new(self.params);
        stepper.try_simulate_path_into(r0, dt, rng, out)?;
        Ok(())
    }
}

/// 1-factor Hull-White (1990) extended Vasicek model calibrated to an initial flat or Nelson-Siegel
/// market forward curve $f^{\text{mkt}}(0, T)$:
/// $$dr_t = \bigl(\theta(t) - a r_t\bigr)\,dt + \sigma\,dW_t.$$
///
/// Reference: Hull & White (1990), *Pricing Interest-Rate-Derivative Securities*,
/// *Rev. Financial Studies* 3(4), 573–592, DOI: 10.1093/rfs/3.4.573; Brigo & Mercurio (2006), Section 3.3.
///
/// # Stability
/// Matches the initial market discount curve $P(0, T) = P^{\text{mkt}}(0, T)$ identically at $t = 0$
/// and computes exact convexity-adjusted forward bond prices $P(t, T)$ for $t > 0$.
///
/// # Domain of Validity
/// Requires $a > 0$, $\sigma \ge 0$, and $0 \le t < T$.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HullWhiteModel {
    /// Mean-reversion speed $a > 0$.
    pub mean_reversion: f64,
    /// Short-rate volatility $\sigma \ge 0$.
    pub sigma: f64,
    /// Initial market forward curve level $f_0$.
    pub initial_short_rate: f64,
    /// Long-end asymptotic market forward rate $f_\infty$.
    pub long_forward_rate: f64,
    /// Curve transition rate $\lambda_{\text{curve}} > 0$.
    pub curve_decay: f64,
}

impl HullWhiteModel {
    /// Validates and constructs a [`HullWhiteModel`].
    #[verified_engine::verified]
    pub fn try_new(
        mean_reversion: f64,
        sigma: f64,
        initial_short_rate: f64,
        long_forward_rate: f64,
        curve_decay: f64,
    ) -> Result<Self, YieldCurveError> {
        if !mean_reversion.is_finite() || mean_reversion <= 0.0 {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "mean_reversion",
                value: mean_reversion,
            });
        }
        if !sigma.is_finite() || sigma < 0.0 {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "sigma",
                value: sigma,
            });
        }
        if !initial_short_rate.is_finite() || !long_forward_rate.is_finite() {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "forward_rates",
                value: initial_short_rate,
            });
        }
        if !curve_decay.is_finite() || curve_decay <= 0.0 {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "curve_decay",
                value: curve_decay,
            });
        }
        Ok(Self {
            mean_reversion,
            sigma,
            initial_short_rate,
            long_forward_rate,
            curve_decay,
        })
    }

    /// Initial market instantaneous forward rate $f^{\text{mkt}}(0, T) = f_\infty + (f_0 - f_\infty) e^{-\lambda T}$.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn market_forward(&self, maturity: f64) -> f64 {
        self.long_forward_rate
            + (self.initial_short_rate - self.long_forward_rate)
                * (-self.curve_decay * maturity).exp()
    }

    /// Initial market zero-coupon bond price $P^{\text{mkt}}(0, T) = \exp\!\bigl(-\int_0^T f^{\text{mkt}}(0, u)\,du\bigr)$.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn market_discount(&self, maturity: f64) -> f64 {
        let integral = self.long_forward_rate * maturity
            + (self.initial_short_rate - self.long_forward_rate)
                * (-(-self.curve_decay * maturity).exp_m1() / self.curve_decay);
        (-integral).exp()
    }

    /// Evaluates Hull-White bond price $P(t, T) = A(t, T) e^{-B(t, T) r_t}$ for $0 \le t < T$.
    #[verified_engine::verified]
    pub fn bond_price(
        &self,
        t: f64,
        maturity: f64,
        short_rate_t: f64,
    ) -> Result<f64, YieldCurveError> {
        if !t.is_finite()
            || t < 0.0
            || !maturity.is_finite()
            || maturity <= t
            || !short_rate_t.is_finite()
        {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "maturity",
                value: maturity,
            });
        }
        let tau = maturity - t;
        let a = self.mean_reversion;
        let b = -(-a * tau).exp_m1() / a;
        let p0_t = self.market_discount(t);
        let p0_cap_t = self.market_discount(maturity);
        let f0_t = self.market_forward(t);
        let conv = (self.sigma * self.sigma / (4.0 * a)) * (-(-2.0 * a * t).exp_m1()) * b * b;
        let ln_a = (p0_cap_t / p0_t).ln() + b * f0_t - conv;
        Ok((ln_a - b * short_rate_t).exp())
    }

    /// Evaluates zero-coupon bond price, spot yield, and forward rate at `(t, t + tau)`.
    #[verified_engine::verified]
    pub fn curve_point(
        &self,
        t: f64,
        tau: f64,
        short_rate_t: f64,
    ) -> Result<YieldCurvePoint, YieldCurveError> {
        if !t.is_finite() || t < 0.0 || !tau.is_finite() || tau <= 0.0 || !short_rate_t.is_finite()
        {
            return Err(YieldCurveError::InvalidParameter {
                parameter: "maturity",
                value: t + tau,
            });
        }
        let maturity = t + tau;
        let a = self.mean_reversion;
        let b = -(-a * tau).exp_m1() / a;
        let exp_a = (-a * tau).exp();
        let f0_t = self.market_forward(t);
        let f0_cap_t = self.market_forward(maturity);
        let mkt_int_delta = self.long_forward_rate * tau
            + (self.initial_short_rate - self.long_forward_rate)
                * (-self.curve_decay * t).exp()
                * (-(-self.curve_decay * tau).exp_m1() / self.curve_decay);
        let one_m_exp2at = -(-2.0 * a * t).exp_m1();
        let conv = (self.sigma * self.sigma / (4.0 * a)) * one_m_exp2at * b * b;
        let ln_p = -mkt_int_delta + b * (f0_t - short_rate_t) - conv;
        let bond_price = ln_p.exp();
        let spot_yield = -ln_p / tau;
        let forward_rate = f0_cap_t
            + exp_a * (short_rate_t - f0_t)
            + (self.sigma * self.sigma / (2.0 * a)) * one_m_exp2at * b * exp_a;
        Ok(YieldCurvePoint {
            maturity: tau,
            bond_price,
            spot_yield,
            forward_rate,
        })
    }
}

#[cfg(test)]
#[path = "yield_curves_tests.rs"]
mod tests;
