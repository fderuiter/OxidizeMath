// [cite:quantitative_finance]
//! Cox-Ross-Rubinstein American/European binomial trees, analytical Reiner-Rubinstein barrier
//! options, and Kemna-Vorst closed-form continuous geometric Asian options.

use crate::finance::black_scholes::{
    BlackScholesParams, OptionPricingError, OptionType, black_scholes_merton,
};
use std::f64::consts::FRAC_1_SQRT_2;

/// Option exercise style for lattice tree pricing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExerciseStyle {
    /// Exercise permitted only at expiration $T$.
    European,
    /// Early exercise permitted at any tree node $t_j \le T$.
    American,
}

/// Barrier monitoring direction and knock-in/knock-out activation type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BarrierType {
    /// Knocked out if spot touches or breaches $H < S_0$.
    DownAndOut,
    /// Activated only if spot touches or breaches $H < S_0$.
    DownAndIn,
    /// Knocked out if spot touches or breaches $H > S_0$.
    UpAndOut,
    /// Activated only if spot touches or breaches $H > S_0$.
    UpAndIn,
}

/// Standard normal cumulative distribution $\Phi(x) = \frac{1}{2}\operatorname{erfc}(-x/\sqrt{2})$.
#[inline]
#[verified_engine::verified]
pub(crate) fn norm_cdf(x: f64) -> f64 {
    0.5 * pure_math::pure_math::special_functions::gamma_beta::erfc(-x * FRAC_1_SQRT_2)
}

/// Zero-allocation Cox-Ross-Rubinstein (1979) binomial tree pricer for European and American options.
///
/// $$u = e^{\sigma\sqrt{\Delta t}}, \quad d = u^{-1}, \quad p = \frac{e^{(r - q)\Delta t} - d}{u - d}, \quad \Delta t = \frac{T}{N}.$$
///
/// Reference: Cox, Ross & Rubinstein (1979), *Option Pricing: A Simplified Approach*,
/// *J. Financial Economics* 7(3), 229–263.
///
/// # Stability
/// Risk-neutral probability $p \in (0, 1)$ is verified before backward induction; backward pass
/// mutates caller-supplied `scratch` (`len >= steps + 1`) in place with zero heap allocations.
///
/// # Domain of Validity
/// Requires validated [`BlackScholesParams`], `steps >= 1`, `scratch.len() >= steps + 1`, and
/// arbitrage-free lattice condition $d < e^{(r-q)\Delta t} < u$.
#[verified_engine::verified]
pub fn crr_binomial_price_into(
    params: &BlackScholesParams,
    option_type: OptionType,
    style: ExerciseStyle,
    steps: usize,
    scratch: &mut [f64],
) -> Result<f64, OptionPricingError> {
    if steps == 0 || scratch.len() < steps + 1 {
        return Err(OptionPricingError::InvalidTimeToExpiry {
            value: params.time_to_expiry(),
        });
    }
    let dt = params.time_to_expiry() / (steps as f64);
    let u = (params.volatility() * dt.sqrt()).exp();
    let d = 1.0 / u;
    let growth = ((params.rate() - params.dividend_yield()) * dt).exp();
    let p = (growth - d) / (u - d);
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(OptionPricingError::InvalidVolatility {
            value: params.volatility(),
        });
    }
    let disc = (-params.rate() * dt).exp();
    let values = &mut scratch[..=steps];
    let s0 = params.spot();
    let k = params.strike();

    for (j, slot) in values.iter_mut().enumerate() {
        let s_t = s0 * u.powi(j as i32) * d.powi((steps - j) as i32);
        *slot = intrinsic_payoff(s_t, k, option_type);
    }

    for step in (0..steps).rev() {
        for j in 0..=step {
            let cont = disc * (p * values[j + 1] + (1.0 - p) * values[j]);
            values[j] = match style {
                ExerciseStyle::European => cont,
                ExerciseStyle::American => {
                    let s_node = s0 * u.powi(j as i32) * d.powi((step - j) as i32);
                    cont.max(intrinsic_payoff(s_node, k, option_type))
                }
            };
        }
    }
    Ok(values[0])
}

#[inline]
#[verified_engine::verified]
fn intrinsic_payoff(spot: f64, strike: f64, option_type: OptionType) -> f64 {
    match option_type {
        OptionType::Call => (spot - strike).max(0.0),
        OptionType::Put => (strike - spot).max(0.0),
    }
}

/// Closed-form continuous-monitoring Reiner-Rubinstein (1991) barrier option pricer (zero rebate).
///
/// Satisfies exact in-out parity $V_{\text{in}} + V_{\text{out}} = V_{\text{European}}$.
///
/// Reference: Reiner & Rubinstein (1991), *Breaking Down the Barriers*, *Risk* 4(8), 28–35;
/// Haug (2007), *The Complete Guide to Option Pricing Formulas*, Section 4.17.
///
/// # Stability
/// Evaluates barrier reflection terms using `ln(H / S)` and `erfc`-backed normal CDFs without
/// cancellation for arbitrary valid barrier levels $H > 0$.
///
/// # Domain of Validity
/// Requires validated [`BlackScholesParams`] and strictly positive finite `barrier > 0`.
#[verified_engine::verified]
pub fn barrier_option_price(
    params: &BlackScholesParams,
    option_type: OptionType,
    barrier: f64,
    barrier_type: BarrierType,
) -> Result<f64, OptionPricingError> {
    if !barrier.is_finite() || barrier <= 0.0 {
        return Err(OptionPricingError::InvalidStrike { value: barrier });
    }
    let s = params.spot();
    let vanilla_pair = black_scholes_merton(params);
    let vanilla = match option_type {
        OptionType::Call => vanilla_pair.call.price,
        OptionType::Put => vanilla_pair.put.price,
    };
    let is_down = matches!(
        barrier_type,
        BarrierType::DownAndOut | BarrierType::DownAndIn
    );
    let is_out = matches!(
        barrier_type,
        BarrierType::DownAndOut | BarrierType::UpAndOut
    );
    if (is_down && s <= barrier) || (!is_down && s >= barrier) {
        return Ok(if is_out { 0.0 } else { vanilla });
    }
    let out_price = barrier_out_closed_form(params, option_type, barrier, is_down, vanilla);
    let clamped_out = out_price.clamp(0.0, vanilla);
    Ok(if is_out {
        clamped_out
    } else {
        (vanilla - clamped_out).max(0.0)
    })
}

#[verified_engine::verified]
fn barrier_out_closed_form(
    p: &BlackScholesParams,
    option_type: OptionType,
    h: f64,
    is_down: bool,
    vanilla: f64,
) -> f64 {
    let s = p.spot();
    let k = p.strike();
    let r = p.rate();
    let q = p.dividend_yield();
    let v = p.volatility();
    let t = p.time_to_expiry();
    let vt = v * t.sqrt();
    let b = r - q;
    let mu = (b - 0.5 * v * v) / (v * v);
    let disc_q = (-q * t).exp();
    let disc_r = (-r * t).exp();
    let h_over_s = h / s;
    let pow_2mu = h_over_s.powf(2.0 * mu);
    let pow_2mu2 = pow_2mu * h_over_s * h_over_s;

    let x1 = (s / k).ln() / vt + (1.0 + mu) * vt;
    let x2 = (s / h).ln() / vt + (1.0 + mu) * vt;
    let y1 = ((h * h) / (s * k)).ln() / vt + (1.0 + mu) * vt;
    let y2 = (h / s).ln() / vt + (1.0 + mu) * vt;

    let term = |phi: f64, eta: f64, arg: f64, refl: bool| -> f64 {
        let (c1, c2) = if refl {
            (pow_2mu2, pow_2mu)
        } else {
            (1.0, 1.0)
        };
        phi * s * disc_q * c1 * norm_cdf(eta * arg)
            - phi * k * disc_r * c2 * norm_cdf(eta * (arg - vt))
    };

    match (option_type, is_down) {
        (OptionType::Call, true) => {
            if k >= h {
                let c_di = term(1.0, 1.0, y1, true);
                vanilla - c_di
            } else {
                term(1.0, 1.0, x2, false) - term(1.0, 1.0, y2, true)
            }
        }
        (OptionType::Call, false) => {
            if k >= h {
                0.0
            } else {
                term(1.0, 1.0, x1, false) - term(1.0, 1.0, x2, false) - term(1.0, -1.0, y1, true)
                    + term(1.0, -1.0, y2, true)
            }
        }
        (OptionType::Put, true) => {
            if k <= h {
                0.0
            } else {
                term(-1.0, -1.0, x1, false)
                    - term(-1.0, -1.0, x2, false)
                    - term(-1.0, 1.0, y1, true)
                    + term(-1.0, 1.0, y2, true)
            }
        }
        (OptionType::Put, false) => {
            if k <= h {
                let p_ui = term(-1.0, -1.0, y1, true);
                vanilla - p_ui
            } else {
                term(-1.0, -1.0, x2, false) - term(-1.0, -1.0, y2, true)
            }
        }
    }
}

/// Exact Kemna-Vorst (1990) closed-form pricer for continuous-monitoring geometric Asian options.
///
/// $$G_T = \exp\!\left(\frac{1}{T}\int_0^T \ln S_t\,dt\right), \qquad
/// \sigma_G = \frac{\sigma}{\sqrt{3}}, \quad b_G = \frac{1}{2}\!\left(r - q - \frac{\sigma^2}{6}\right).$$
///
/// Reference: Kemna & Vorst (1990), *A Pricing Method for Options Based on Average Asset Values*,
/// *J. Banking & Finance* 14(1), 113–129.
///
/// # Stability
/// Exact closed-form log-normal expectation with zero heap allocations and no discretization error.
///
/// # Domain of Validity
/// Requires validated [`BlackScholesParams`].
#[verified_engine::verified]
pub fn geometric_asian_price(params: &BlackScholesParams, option_type: OptionType) -> f64 {
    let s = params.spot();
    let k = params.strike();
    let r = params.rate();
    let q = params.dividend_yield();
    let sigma = params.volatility();
    let t = params.time_to_expiry();

    let sigma_g = sigma / 3.0_f64.sqrt();
    let b_g = 0.5 * (r - q - sigma * sigma / 6.0);
    let vol_sqrt_t = sigma_g * t.sqrt();
    let d1 = ((s / k).ln() + (b_g + 0.5 * sigma_g * sigma_g) * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let disc_r = (-r * t).exp();
    let disc_bg = ((b_g - r) * t).exp();

    match option_type {
        OptionType::Call => s * disc_bg * norm_cdf(d1) - k * disc_r * norm_cdf(d2),
        OptionType::Put => k * disc_r * norm_cdf(-d2) - s * disc_bg * norm_cdf(-d1),
    }
}

#[cfg(test)]
#[path = "options_tests.rs"]
mod tests;
