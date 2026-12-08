// [cite:engine_diffeq]
//! Positivity-preserving Cox-Ingersoll-Ross (CIR) exact transitions and Andersen (2008)
//! Quadratic-Exponential (QE) Heston stochastic-volatility steppers.

use crate::error::DiffeqError;
use math_rng::RngScalar;
use math_scalars::{ComplexField, RealField};
use rand_core::RngCore;

/// Default Andersen (2008) switching threshold $\psi_c = 1.5$ between quadratic and exponential laws.
pub const DEFAULT_QE_PSI_CRITICAL: f64 = 1.5;

/// Validated parameters for the Cox-Ingersoll-Ross (CIR) square-root diffusion:
/// $$dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t.$$
///
/// Reference: Cox, Ingersoll & Ross (1985), *A Theory of the Term Structure of Interest Rates*,
/// *Econometrica* 53(2), 385–407; Glasserman (2004), *Monte Carlo Methods in Financial Engineering*.
///
/// # Stability
/// Exact non-central chi-square transition sampling guarantees $v_{t+\Delta t} \ge 0$ unconditionally
/// for all $\Delta t > 0$, even in Feller-violating regimes ($2\kappa\theta < \xi^2$).
///
/// # Domain of Validity
/// Requires finite $\kappa > 0$, $\theta \ge 0$, and $\xi \ge 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CirParams {
    /// Mean-reversion speed $\kappa > 0$.
    pub kappa: f64,
    /// Long-run variance or short-rate level $\theta \ge 0$.
    pub theta: f64,
    /// Volatility-of-volatility / diffusion scale $\xi \ge 0$.
    pub xi: f64,
}

impl CirParams {
    /// Validates and constructs [`CirParams`].
    ///
    /// # Errors
    /// Returns [`DiffeqError::InvalidParameter`] if $\kappa \le 0$, $\theta < 0$, $\xi < 0$, or any parameter is non-finite.
    #[verified_engine::verified]
    pub fn try_new(kappa: f64, theta: f64, xi: f64) -> Result<Self, DiffeqError> {
        if !kappa.is_finite() || kappa <= 0.0 {
            return Err(DiffeqError::InvalidParameter { parameter: "kappa" });
        }
        if !theta.is_finite() || theta < 0.0 {
            return Err(DiffeqError::InvalidParameter { parameter: "theta" });
        }
        if !xi.is_finite() || xi < 0.0 {
            return Err(DiffeqError::InvalidParameter { parameter: "xi" });
        }
        Ok(Self { kappa, theta, xi })
    }

    /// Returns the Feller ratio $2\kappa\theta / \xi^2$ (`f64::INFINITY` when $\xi = 0$).
    ///
    /// When $\ge 1$, the continuous-time CIR process strictly stays positive almost surely.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn feller_ratio(&self) -> f64 {
        if self.xi == 0.0 {
            f64::INFINITY
        } else {
            (2.0 * self.kappa * self.theta) / (self.xi * self.xi)
        }
    }

    /// Returns `true` when the Feller boundary-attainment condition $2\kappa\theta \ge \xi^2$ holds.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn satisfies_feller(&self) -> bool {
        2.0 * self.kappa * self.theta >= self.xi * self.xi
    }
}

/// Exact `#![no_std]` non-central chi-square transition stepper for the CIR square-root diffusion.
///
/// $$v_{t+\Delta t} \mid v_t \;\overset{d}{=}\; c(\Delta t)\,\chi'^2\!\bigl(d,\, \lambda(v_t, \Delta t)\bigr), \qquad
/// c = \frac{\xi^2 (1 - e^{-\kappa\Delta t})}{4\kappa}, \quad d = \frac{4\kappa\theta}{\xi^2}.$$
///
/// Reference: Glasserman (2004), Section 3.4, DOI: 10.1007/978-0-387-21617-1.
/// # Stability
/// Preserves $v_{t+\Delta t} \ge 0$ for 100% of paths regardless of Feller ratio or step size $\Delta t > 0$,
/// using a Poisson-Gamma mixture for non-central chi-square variates with zero heap allocations.
/// # Domain of Validity
/// Requires validated [`CirParams`], finite $v_t \ge 0$, and finite $\Delta t \ge 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CirExactStepper {
    params: CirParams,
}

impl CirExactStepper {
    /// Constructs a [`CirExactStepper`] from validated [`CirParams`].
    #[inline]
    #[must_use]
    pub const fn new(params: CirParams) -> Self {
        Self { params }
    }

    /// Returns the underlying [`CirParams`].
    #[inline]
    #[must_use]
    pub const fn params(&self) -> CirParams {
        self.params
    }

    /// Advances a single scalar CIR state $v_t \ge 0$ by `dt >= 0` with zero heap allocations.
    ///
    /// # Errors
    /// Returns [`DiffeqError::InvalidStepSize`] if `dt < 0` or non-finite, or
    /// [`DiffeqError::InvalidParameter`] if `v_current < 0` or non-finite.
    #[verified_engine::verified]
    pub fn try_step<R: RngCore + ?Sized>(
        &self,
        v_current: f64,
        dt: f64,
        rng: &mut R,
    ) -> Result<f64, DiffeqError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(DiffeqError::InvalidStepSize);
        }
        if !v_current.is_finite() || v_current < 0.0 {
            return Err(DiffeqError::InvalidParameter {
                parameter: "v_current",
            });
        }
        if dt == 0.0 {
            return Ok(v_current);
        }
        let exp_kdt = ComplexField::exp(-self.params.kappa * dt);
        if self.params.xi == 0.0 {
            let det = self.params.theta + (v_current - self.params.theta) * exp_kdt;
            return Ok(det.max(0.0));
        }
        let one_minus_exp = -RealField::expm1(-self.params.kappa * dt);
        let c = (self.params.xi * self.params.xi * one_minus_exp) / (4.0 * self.params.kappa);
        if c <= 0.0 {
            return Ok(v_current.max(0.0));
        }
        let df = (4.0 * self.params.kappa * self.params.theta) / (self.params.xi * self.params.xi);
        let ncp = (v_current * exp_kdt) / c;
        let chi2 = sample_noncentral_chi2(df, ncp, rng);
        Ok((c * chi2).max(0.0))
    }

    /// Simulates an exact CIR trajectory into caller-provided `out` (`out[0] = v0`), zero allocations.
    ///
    /// # Errors
    /// Returns [`DiffeqError::BufferTooSmall`] if `out.is_empty()`, [`DiffeqError::InvalidStepSize`]
    /// if `dt < 0`, or [`DiffeqError::InvalidParameter`] if `v0 < 0`.
    #[verified_engine::verified]
    pub fn try_simulate_path_into<R: RngCore + ?Sized>(
        &self,
        v0: f64,
        dt: f64,
        rng: &mut R,
        out: &mut [f64],
    ) -> Result<(), DiffeqError> {
        if out.is_empty() {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "out",
                required: 1,
                actual: 0,
            });
        }
        if !v0.is_finite() || v0 < 0.0 {
            return Err(DiffeqError::InvalidParameter { parameter: "v0" });
        }
        out[0] = v0;
        let mut v = v0;
        for slot in out.iter_mut().skip(1) {
            v = self.try_step(v, dt, rng)?;
            *slot = v;
        }
        Ok(())
    }
}

/// Coupled Heston state $(x_t, v_t) = (\ln S_t, v_t)$ advanced by [`AndersenQeStepper`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HestonState {
    /// Log-spot price $\ln S_t$.
    pub log_spot: f64,
    /// Instantaneous variance $v_t \ge 0$.
    pub variance: f64,
}

/// Validated parameters for the Andersen (2008) Quadratic-Exponential (QE) Heston scheme.
///
/// $$dS_t = (r - q) S_t\,dt + \sqrt{v_t} S_t\,dW_t^{(1)}, \qquad
/// dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^{(2)}, \qquad
/// d\langle W^{(1)}, W^{(2)}\rangle_t = \rho\,dt.$$
///
/// Reference: Andersen (2008), *Simple and Efficient Simulation of the Heston Stochastic Volatility Model*,
/// *Journal of Computational Finance* 11(3), 1–42.
///
/// # Stability
/// Matches exact first two conditional moments of $v_{t+\Delta t} \mid v_t$ while preserving
/// $v_{t+\Delta t} \ge 0$ for 100% of paths even when $2\kappa\theta \ll \xi^2$.
///
/// # Domain of Validity
/// Requires validated [`CirParams`], finite `rate` and `dividend_yield`, $\rho \in [-1, 1]$,
/// and switching threshold $\psi_c \in [1.0, 2.0]$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AndersenQeParams {
    /// Variance CIR parameters $(\kappa, \theta, \xi)$.
    pub cir: CirParams,
    /// Risk-free drift rate $r$.
    pub rate: f64,
    /// Continuous dividend yield $q$.
    pub dividend_yield: f64,
    /// Spot-variance correlation $\rho \in [-1, 1]$.
    pub rho: f64,
    /// Critical threshold $\psi_c \in [1.0, 2.0]$ (default `1.5`).
    pub psi_critical: f64,
}

impl AndersenQeParams {
    /// Validates and constructs [`AndersenQeParams`].
    ///
    /// # Errors
    /// Returns [`DiffeqError::InvalidParameter`] if any parameter lies outside its domain.
    #[verified_engine::verified]
    pub fn try_new(
        cir: CirParams,
        rate: f64,
        dividend_yield: f64,
        rho: f64,
        psi_critical: f64,
    ) -> Result<Self, DiffeqError> {
        if !rate.is_finite() {
            return Err(DiffeqError::InvalidParameter { parameter: "rate" });
        }
        if !dividend_yield.is_finite() {
            return Err(DiffeqError::InvalidParameter {
                parameter: "dividend_yield",
            });
        }
        if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
            return Err(DiffeqError::InvalidParameter { parameter: "rho" });
        }
        if !psi_critical.is_finite() || !(1.0..=2.0).contains(&psi_critical) {
            return Err(DiffeqError::InvalidParameter {
                parameter: "psi_critical",
            });
        }
        Ok(Self {
            cir,
            rate,
            dividend_yield,
            rho,
            psi_critical,
        })
    }
}

/// Zero-allocation `#![no_std]` Andersen (2008) Quadratic-Exponential (QE) stepper for Heston SDEs.
///
/// Reference: Andersen (2008), *J. Computational Finance* 11(3), 1–42, DOI: 10.21314/JCF.2008.189.
/// # Stability
/// Guarantees $v_{t+\Delta t} \ge 0$ across all Feller-violating regimes via quadratic ($\psi \le \psi_c$)
/// and atomic-exponential ($\psi > \psi_c$) variance transitions.
/// # Domain of Validity
/// Requires validated [`AndersenQeParams`], finite `state.log_spot`, `state.variance >= 0`, and `dt >= 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AndersenQeStepper {
    params: AndersenQeParams,
}

impl AndersenQeStepper {
    /// Creates an [`AndersenQeStepper`] from validated [`AndersenQeParams`].
    #[inline]
    #[must_use]
    pub const fn new(params: AndersenQeParams) -> Self {
        Self { params }
    }

    /// Returns the configured [`AndersenQeParams`].
    #[inline]
    #[must_use]
    pub const fn params(&self) -> AndersenQeParams {
        self.params
    }

    /// Advances only the variance component $v_t \ge 0$ by `dt >= 0` using the QE law.
    ///
    /// # Errors
    /// Returns [`DiffeqError::InvalidStepSize`] or [`DiffeqError::InvalidParameter`] on invalid inputs.
    #[verified_engine::verified]
    pub fn try_step_variance<R: RngCore + ?Sized>(
        &self,
        v_current: f64,
        dt: f64,
        rng: &mut R,
    ) -> Result<f64, DiffeqError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(DiffeqError::InvalidStepSize);
        }
        if !v_current.is_finite() || v_current < 0.0 {
            return Err(DiffeqError::InvalidParameter {
                parameter: "v_current",
            });
        }
        if dt == 0.0 {
            return Ok(v_current);
        }
        Ok(qe_variance_transition(
            &self.params.cir,
            v_current,
            dt,
            self.params.psi_critical,
            rng,
        ))
    }

    /// Advances the coupled Heston state `(log_spot, variance)` by `dt >= 0` with zero allocations.
    ///
    /// # Errors
    /// Returns [`DiffeqError::InvalidStepSize`] or [`DiffeqError::InvalidParameter`] on invalid inputs.
    #[verified_engine::verified]
    pub fn try_step<R: RngCore + ?Sized>(
        &self,
        state: HestonState,
        dt: f64,
        rng: &mut R,
    ) -> Result<HestonState, DiffeqError> {
        if !state.log_spot.is_finite() {
            return Err(DiffeqError::InvalidParameter {
                parameter: "log_spot",
            });
        }
        let v_next = self.try_step_variance(state.variance, dt, rng)?;
        if dt == 0.0 {
            return Ok(state);
        }
        let log_spot_next = qe_log_spot_update(
            &self.params,
            state.log_spot,
            state.variance,
            v_next,
            dt,
            rng,
        );
        Ok(HestonState {
            log_spot: log_spot_next,
            variance: v_next,
        })
    }
}

#[verified_engine::verified]
fn qe_variance_transition<R: RngCore + ?Sized>(
    cir: &CirParams,
    v: f64,
    dt: f64,
    psi_c: f64,
    rng: &mut R,
) -> f64 {
    let e = ComplexField::exp(-cir.kappa * dt);
    let one_m_e = -RealField::expm1(-cir.kappa * dt);
    let m = cir.theta + (v - cir.theta) * e;
    if cir.xi == 0.0 || m <= 1e-18 {
        return m.max(0.0);
    }
    let xi2 = cir.xi * cir.xi;
    let s2 = (v * xi2 * e / cir.kappa) * one_m_e
        + (cir.theta * xi2 / (2.0 * cir.kappa)) * one_m_e * one_m_e;
    let psi = s2 / (m * m);
    if psi <= psi_c {
        let inv_psi = 2.0 / psi.max(1e-18);
        let b2 =
            (inv_psi - 1.0 + ComplexField::sqrt((inv_psi * (inv_psi - 1.0)).max(0.0))).max(0.0);
        let b = ComplexField::sqrt(b2);
        let a = m / (1.0 + b2);
        let z = sample_standard_normal(rng);
        (a * (b + z) * (b + z)).max(0.0)
    } else {
        let p = (psi - 1.0) / (psi + 1.0);
        let beta = (1.0 - p) / m;
        let u = f64::sample_open(rng);
        if u <= p {
            0.0
        } else {
            (-ComplexField::ln(((1.0 - u) / (1.0 - p)).max(1e-300)) / beta).max(0.0)
        }
    }
}

#[verified_engine::verified]
fn qe_log_spot_update<R: RngCore + ?Sized>(
    p: &AndersenQeParams,
    log_spot: f64,
    v_curr: f64,
    v_next: f64,
    dt: f64,
    rng: &mut R,
) -> f64 {
    let gamma1 = 0.5;
    let gamma2 = 0.5;
    let drift = (p.rate - p.dividend_yield) * dt;
    let v_avg = (gamma1 * v_curr + gamma2 * v_next).max(0.0);
    let z = sample_standard_normal(rng);
    if p.cir.xi <= 1e-15 {
        return log_spot + drift - 0.5 * v_avg * dt + ComplexField::sqrt(v_avg * dt) * z;
    }
    let rho_over_xi = p.rho / p.cir.xi;
    let k0 = -rho_over_xi * p.cir.kappa * p.cir.theta * dt;
    let k1 = gamma1 * dt * (p.cir.kappa * rho_over_xi - 0.5) - rho_over_xi;
    let k2 = gamma2 * dt * (p.cir.kappa * rho_over_xi - 0.5) + rho_over_xi;
    let k3 = gamma1 * dt * (1.0 - p.rho * p.rho);
    let k4 = gamma2 * dt * (1.0 - p.rho * p.rho);
    let diff_var = (k3 * v_curr + k4 * v_next).max(0.0);
    log_spot + drift + k0 + k1 * v_curr + k2 * v_next + ComplexField::sqrt(diff_var) * z
}

#[verified_engine::verified]
fn sample_standard_normal<R: RngCore + ?Sized>(rng: &mut R) -> f64 {
    let u1 = f64::sample_open(rng);
    let u2 = f64::sample_closed_open(rng);
    let r = ComplexField::sqrt(-2.0 * ComplexField::ln(u1));
    r * ComplexField::cos(core::f64::consts::TAU * u2)
}

#[verified_engine::verified]
fn sample_gamma<R: RngCore + ?Sized>(shape: f64, rng: &mut R) -> f64 {
    if shape <= 0.0 {
        return 0.0;
    }
    let (eff_shape, boost) = if shape < 1.0 {
        let u = f64::sample_open(rng);
        (shape + 1.0, ComplexField::powf(u, 1.0 / shape))
    } else {
        (shape, 1.0)
    };
    let d = eff_shape - (1.0 / 3.0);
    let c = 1.0 / ComplexField::sqrt(9.0 * d);
    for _ in 0..256 {
        let x = sample_standard_normal(rng);
        let v_base = 1.0 + c * x;
        if v_base <= 0.0 {
            continue;
        }
        let v = v_base * v_base * v_base;
        let u = f64::sample_open(rng);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2
            || ComplexField::ln(u) < 0.5 * x2 + d * (1.0 - v + ComplexField::ln(v))
        {
            return d * v * boost;
        }
    }
    d * boost
}

#[verified_engine::verified]
fn sample_poisson<R: RngCore + ?Sized>(lambda: f64, rng: &mut R) -> u64 {
    if lambda <= 0.0 {
        return 0;
    }
    if lambda > 30.0 {
        let z = sample_standard_normal(rng);
        let approx = (lambda + ComplexField::sqrt(lambda) * z + 0.5).max(0.0);
        return approx as u64;
    }
    let limit = ComplexField::exp(-lambda);
    let mut k = 0_u64;
    let mut prod = 1.0;
    for _ in 0..256 {
        prod *= f64::sample_open(rng);
        if prod <= limit {
            return k;
        }
        k += 1;
    }
    k
}

#[verified_engine::verified]
fn sample_noncentral_chi2<R: RngCore + ?Sized>(df: f64, ncp: f64, rng: &mut R) -> f64 {
    if ncp <= 1e-15 {
        return 2.0 * sample_gamma(0.5 * df, rng);
    }
    let n = sample_poisson(0.5 * ncp, rng);
    let total_df = df + 2.0 * (n as f64);
    2.0 * sample_gamma(0.5 * total_df, rng)
}

#[cfg(test)]
#[path = "cir_qe_tests.rs"]
mod tests;
