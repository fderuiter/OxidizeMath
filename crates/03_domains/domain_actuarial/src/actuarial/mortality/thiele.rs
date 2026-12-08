// [cite:actuarial_mathematics]
//! Classical 4th-order Runge-Kutta (`RK4`) solver for Thiele's continuous policy reserve ODE.

use crate::actuarial::mortality::laws::MortalityLaw;
use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use libm::{exp, log};

/// Configuration for Thiele continuous reserve integration.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ThieleConfig {
    /// Policyholder issue age $x$.
    pub issue_age: f64,
    /// Face death benefit $B > 0$.
    pub face_benefit: f64,
    /// Annual effective interest rate $i > -1$ (converted to $\delta = \ln(1 + i)$).
    pub interest_rate: f64,
    /// Continuous integration step size $\Delta t > 0$ in years (e.g., `0.01`).
    pub dt: f64,
    /// Total duration horizon $T > 0$ in years.
    pub horizon: f64,
}

/// Single point on a continuous Thiele policy reserve trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ThieleTrajectoryPoint {
    /// Policy duration $t$ in years since issue.
    pub duration: f64,
    /// Continuous net level policy reserve ${}_t \bar{V}_x$.
    pub reserve: f64,
    /// Instantaneous force of mortality $\mu_{x+t}$.
    pub force_of_mortality: f64,
    /// Survival probability ${}_t p_x$.
    pub survival_probability: f64,
}

/// Computes continuous whole-life net single premium $\bar{A}_x$ and continuous annuity $\bar{a}_x$
/// via composite Simpson quadrature.
///
/// $$\bar{A}_x = \int_0^T e^{-\delta t} \, {}_t p_x \, \mu_{x+t}\,dt, \qquad
/// \bar{a}_x = \int_0^T e^{-\delta t} \, {}_t p_x\,dt$$
///
/// Reference: Dickson, Hardy & Waters (2020), DOI: `10.1017/9781108784184`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Uses an even-panel composite Simpson rule over $[0, T]$ with $O(h^4)$ global accuracy and zero heap allocations.
///
/// # Domain of Validity
/// Requires finite `issue_age >= 0`, `interest_rate > -1`, `horizon > 0`, and `panels >= 2`.
#[verified_engine::verified]
pub fn continuous_whole_life_nsp<L: MortalityLaw>(
    law: &L,
    issue_age: f64,
    interest_rate: f64,
    horizon: f64,
    panels: usize,
) -> Result<(f64, f64), ActuarialError> {
    if !issue_age.is_finite() || issue_age < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "issue_age",
            value: issue_age,
        });
    }
    if !interest_rate.is_finite() || interest_rate <= -1.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "interest_rate",
            value: interest_rate,
        });
    }
    if !horizon.is_finite() || horizon <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "horizon",
            value: horizon,
        });
    }
    let n = if panels < 2 { 2 } else { panels + (panels % 2) };
    let delta = log(1.0 + interest_rate);
    let h = horizon / (n as f64);
    let mut sum_ins = 0.0;
    let mut sum_ann = 0.0;
    for k in 0..=n {
        let t = (k as f64) * h;
        let w = if k == 0 || k == n {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let disc_surv = exp(-delta * t) * law.survival_probability(issue_age, t);
        sum_ann += w * disc_surv;
        sum_ins += w * disc_surv * law.force_of_mortality(issue_age + t);
    }
    Ok((sum_ins * h / 3.0, sum_ann * h / 3.0))
}

/// Integrates Thiele's differential equation via `RK4` into caller-supplied `out` with zero heap allocations.
///
/// $$\frac{dV_t}{dt} = \delta V_t + \bar{P} - \mu_{x+t}(B - V_t), \qquad V_0 = 0$$
///
/// Returns `(continuous_annual_premium, points_written)`.
///
/// Reference: Thiele (1875); Dickson, Hardy & Waters (2020), DOI: `10.1017/9781108784184`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Classical 4th-order Runge-Kutta achieves $O(\Delta t^4)$ global accuracy; step size
/// $\Delta t = 0.01$ years recovers ${}_{20}\bar{V}_{35}$ to sub-cent accuracy.
///
/// # Domain of Validity
/// Requires finite positive `face_benefit`, `dt`, `horizon`, `interest_rate > -1`, and
/// `out.len() >= floor(horizon / dt) + 1`.
#[verified_engine::verified]
pub fn solve_thiele_reserve_into<L: MortalityLaw>(
    law: &L,
    config: &ThieleConfig,
    out: &mut [ThieleTrajectoryPoint],
) -> Result<(f64, usize), ActuarialError> {
    validate_thiele_config(config)?;
    let steps = libm::floor(config.horizon / config.dt) as usize;
    let required = steps + 1;
    if out.len() < required {
        return Err(ActuarialError::InsufficientScratch {
            required,
            actual: out.len(),
        });
    }
    let integ_horizon = (130.0 - config.issue_age).max(config.horizon);
    let (bar_a, bar_ann) = continuous_whole_life_nsp(
        law,
        config.issue_age,
        config.interest_rate,
        integ_horizon,
        4000,
    )?;
    if bar_ann <= 1e-15 {
        return Err(ActuarialError::NumericalInstability {
            reason: "Continuous annuity present value is zero",
        });
    }
    let delta = log(1.0 + config.interest_rate);
    let premium = config.face_benefit * (bar_a / bar_ann);
    let mut v = 0.0;
    for (step, slot) in out.iter_mut().enumerate().take(steps + 1) {
        let t = (step as f64) * config.dt;
        *slot = ThieleTrajectoryPoint {
            duration: t,
            reserve: v,
            force_of_mortality: law.force_of_mortality(config.issue_age + t),
            survival_probability: law.survival_probability(config.issue_age, t),
        };
        if step < steps {
            v = rk4_thiele_step(law, config, delta, premium, t, v);
        }
    }
    Ok((premium, required))
}

#[verified_engine::verified]
fn validate_thiele_config(config: &ThieleConfig) -> Result<(), ActuarialError> {
    if !config.issue_age.is_finite() || config.issue_age < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "issue_age",
            value: config.issue_age,
        });
    }
    if !config.face_benefit.is_finite() || config.face_benefit <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "face_benefit",
            value: config.face_benefit,
        });
    }
    if !config.interest_rate.is_finite() || config.interest_rate <= -1.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "interest_rate",
            value: config.interest_rate,
        });
    }
    if !config.dt.is_finite() || config.dt <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "dt",
            value: config.dt,
        });
    }
    if !config.horizon.is_finite() || config.horizon <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "horizon",
            value: config.horizon,
        });
    }
    Ok(())
}

#[verified_engine::verified]
fn rk4_thiele_step<L: MortalityLaw>(
    law: &L,
    config: &ThieleConfig,
    delta: f64,
    premium: f64,
    t: f64,
    v: f64,
) -> f64 {
    let dt = config.dt;
    let b = config.face_benefit;
    let x = config.issue_age;
    let rhs = |tt: f64, vv: f64| -> f64 {
        delta * vv + premium - law.force_of_mortality(x + tt) * (b - vv)
    };
    let k1 = rhs(t, v);
    let k2 = rhs(t + 0.5 * dt, v + 0.5 * dt * k1);
    let k3 = rhs(t + 0.5 * dt, v + 0.5 * dt * k2);
    let k4 = rhs(t + dt, v + dt * k3);
    v + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
}

/// Allocates and integrates Thiele's differential equation via `RK4`.
///
/// $$\frac{dV_t}{dt} = \delta V_t + \bar{P} - \mu_{x+t}(B - V_t)$$
///
/// Reference: Dickson, Hardy & Waters (2020), DOI: `10.1017/9781108784184`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Delegates to [`solve_thiele_reserve_into`].
///
/// # Domain of Validity
/// Same parameter bounds as [`solve_thiele_reserve_into`].
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn solve_thiele_reserve<L: MortalityLaw>(
    law: &L,
    config: &ThieleConfig,
) -> Result<(f64, Vec<ThieleTrajectoryPoint>), ActuarialError> {
    validate_thiele_config(config)?;
    let steps = libm::floor(config.horizon / config.dt) as usize;
    let mut out = vec![ThieleTrajectoryPoint::default(); steps + 1];
    let (prem, len) = solve_thiele_reserve_into(law, config, &mut out)?;
    out.truncate(len);
    Ok((prem, out))
}
