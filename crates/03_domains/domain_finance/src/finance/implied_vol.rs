// [cite:quantitative_finance]
//! Safeguarded rational Halley-Brent implied volatility inversion for Black-Scholes-Merton options.

use crate::finance::black_scholes::{
    BlackScholesParams, OptionPricingError, OptionType, price_and_greeks,
};
use pure_math::pure_math::analysis::roots::{Brent, RootFinder};
use thiserror::Error;

/// Errors returned during implied volatility inversion.
#[derive(Debug, Clone, Copy, PartialEq, Error, math_diagnostics::Diagnostic)]
pub enum ImpliedVolError {
    /// Underlying Black-Scholes contract parameters failed validation.
    #[error(transparent)]
    Pricing(#[from] OptionPricingError),
    /// Observed option price violates no-arbitrage bounds `(intrinsic, upper_bound)`.
    #[error("Option price {price} violates no-arbitrage bounds ({lower_bound}, {upper_bound})")]
    PriceOutOfBounds {
        /// Supplied market price.
        price: f64,
        /// Discounted intrinsic lower bound.
        lower_bound: f64,
        /// No-arbitrage upper bound.
        upper_bound: f64,
    },
    /// Supplied volatility search bracket `[min_vol, max_vol]` is invalid.
    #[error("Invalid volatility bracket [{min_vol}, {max_vol}]")]
    InvalidBracket {
        /// Lower volatility bound.
        min_vol: f64,
        /// Upper volatility bound.
        max_vol: f64,
    },
    /// Solver failed to converge within the iteration budget.
    #[error("Implied volatility solver failed to converge after {iterations} iterations")]
    ConvergenceFailed {
        /// Number of iterations attempted.
        iterations: usize,
    },
}

/// European option contract specification for implied volatility inversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptionContract {
    /// Underlying spot price $S > 0$.
    pub spot: f64,
    /// Option strike price $K > 0$.
    pub strike: f64,
    /// Continuously compounded risk-free rate $r$.
    pub rate: f64,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield: f64,
    /// Time to expiration $T > 0$ (years).
    pub time_to_expiry: f64,
    /// Payoff direction (`Call` or `Put`).
    pub option_type: OptionType,
}

/// Configuration for [`implied_volatility_halley_brent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpliedVolConfig {
    /// Lower volatility bracket bound $\sigma_{\min} > 0$ (default `0.001`).
    pub min_vol: f64,
    /// Upper volatility bracket bound $\sigma_{\max} > \sigma_{\min}$ (default `5.0`).
    pub max_vol: f64,
    /// Absolute volatility/price convergence tolerance (default `1e-10`).
    pub tolerance: f64,
    /// Maximum safeguarded Halley-Brent iterations (default `100`).
    pub max_iterations: usize,
}

impl Default for ImpliedVolConfig {
    fn default() -> Self {
        Self {
            min_vol: 0.001,
            max_vol: 5.0,
            tolerance: 1e-10,
            max_iterations: 100,
        }
    }
}

/// Result of a converged implied volatility inversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpliedVolResult {
    /// Recovered Black-Scholes implied volatility $\sigma_{\text{IV}}$.
    pub volatility: f64,
    /// Number of iterations used.
    pub iterations: usize,
    /// Absolute pricing residual $|C_{\text{BSM}}(\sigma_{\text{IV}}) - C_{\text{mkt}}|$.
    pub price_error: f64,
}

/// Computes Black-Scholes implied volatility via safeguarded third-order rational Halley
/// iteration with automatic bracketed [`Brent`] fallback on low-Vega deep OTM/ITM wings.
///
/// $$
/// \sigma_{n+1} = \sigma_n - \frac{f(\sigma_n)}{\mathcal{V}(\sigma_n) - \frac{1}{2} f(\sigma_n)\,\frac{d_1 d_2}{\sigma_n}},
/// \qquad f(\sigma) = V_{\text{BSM}}(\sigma) - V_{\text{mkt}}.
/// $$
///
/// Reference: Jäckel (2015), *Let's Be Rational*, *Wilmott*; Brent (1973), *Algorithms for
/// Minimization without Derivatives*.
///
/// # Stability
/// Maintains a strict sign-changing bracket $[\sigma_{\text{lo}}, \sigma_{\text{hi}}] \subset [\sigma_{\min}, \sigma_{\max}]$.
/// Whenever Vega $\mathcal{V} < 10^{-12}$ or a rational Halley proposal exits the interior of the
/// bracket, the solver falls back to guaranteed-convergent [`Brent`] / bisection without ever
/// producing `DerivativeTooSmall` or negative volatility steps.
///
/// # Domain of Validity
/// Requires valid [`OptionContract`], valid bracket $0 < \sigma_{\min} < \sigma_{\max}$, and
/// market price strictly inside no-arbitrage bounds.
#[verified_engine::verified]
pub fn implied_volatility_halley_brent(
    market_price: f64,
    contract: &OptionContract,
    cfg: &ImpliedVolConfig,
) -> Result<ImpliedVolResult, ImpliedVolError> {
    validate_iv_inputs(market_price, contract, cfg)?;

    let mut lo = cfg.min_vol;
    let mut hi = cfg.max_vol;
    let f_lo = bsm_residual(contract, lo, market_price);
    let f_hi = bsm_residual(contract, hi, market_price);

    if f_lo.abs() <= cfg.tolerance {
        return Ok(ImpliedVolResult {
            volatility: lo,
            iterations: 0,
            price_error: f_lo.abs(),
        });
    }
    if f_hi.abs() <= cfg.tolerance {
        return Ok(ImpliedVolResult {
            volatility: hi,
            iterations: 0,
            price_error: f_hi.abs(),
        });
    }
    if f_lo * f_hi > 0.0 {
        return Err(ImpliedVolError::InvalidBracket {
            min_vol: lo,
            max_vol: hi,
        });
    }

    let mut sigma = initial_vol_guess(contract, lo, hi);
    for iter in 1..=cfg.max_iterations {
        let params = BlackScholesParams::with_dividend_yield(
            contract.spot,
            contract.strike,
            contract.rate,
            contract.dividend_yield,
            sigma,
            contract.time_to_expiry,
        )?;
        let g = price_and_greeks(&params, contract.option_type);
        let diff = g.price - market_price;
        if diff.abs() <= cfg.tolerance || (hi - lo) <= cfg.tolerance * (1.0 + sigma) {
            return Ok(ImpliedVolResult {
                volatility: sigma,
                iterations: iter,
                price_error: diff.abs(),
            });
        }
        if diff < 0.0 {
            lo = sigma;
        } else {
            hi = sigma;
        }
        sigma = propose_safeguarded_halley_step(sigma, diff, g.vega, g.d1, g.d2, lo, hi);
    }

    let brent = Brent::new(cfg.max_iterations, cfg.tolerance);
    let root = brent
        .find_root(|v| bsm_residual(contract, v, market_price), lo, hi)
        .map_err(|_| ImpliedVolError::ConvergenceFailed {
            iterations: cfg.max_iterations,
        })?;
    let err = bsm_residual(contract, root, market_price).abs();
    Ok(ImpliedVolResult {
        volatility: root,
        iterations: cfg.max_iterations,
        price_error: err,
    })
}

#[verified_engine::verified]
fn validate_iv_inputs(
    market_price: f64,
    c: &OptionContract,
    cfg: &ImpliedVolConfig,
) -> Result<(), ImpliedVolError> {
    if !cfg.min_vol.is_finite()
        || !cfg.max_vol.is_finite()
        || cfg.min_vol <= 0.0
        || cfg.min_vol >= cfg.max_vol
    {
        return Err(ImpliedVolError::InvalidBracket {
            min_vol: cfg.min_vol,
            max_vol: cfg.max_vol,
        });
    }
    let _ = BlackScholesParams::with_dividend_yield(
        c.spot,
        c.strike,
        c.rate,
        c.dividend_yield,
        cfg.min_vol,
        c.time_to_expiry,
    )?;
    let disc_s = c.spot * (-c.dividend_yield * c.time_to_expiry).exp();
    let disc_k = c.strike * (-c.rate * c.time_to_expiry).exp();
    let (lower, upper) = match c.option_type {
        OptionType::Call => ((disc_s - disc_k).max(0.0), disc_s),
        OptionType::Put => ((disc_k - disc_s).max(0.0), disc_k),
    };
    if !market_price.is_finite() || market_price < lower || market_price > upper {
        return Err(ImpliedVolError::PriceOutOfBounds {
            price: market_price,
            lower_bound: lower,
            upper_bound: upper,
        });
    }
    Ok(())
}

#[verified_engine::verified]
fn bsm_residual(c: &OptionContract, vol: f64, market_price: f64) -> f64 {
    match BlackScholesParams::with_dividend_yield(
        c.spot,
        c.strike,
        c.rate,
        c.dividend_yield,
        vol,
        c.time_to_expiry,
    ) {
        Ok(p) => price_and_greeks(&p, c.option_type).price - market_price,
        Err(_) => f64::NAN,
    }
}

#[verified_engine::verified]
fn initial_vol_guess(c: &OptionContract, lo: f64, hi: f64) -> f64 {
    let fwd = c.spot * ((c.rate - c.dividend_yield) * c.time_to_expiry).exp();
    let manaster_koehler = (2.0 * (fwd / c.strike).ln().abs() / c.time_to_expiry).sqrt();
    let guess = if manaster_koehler.is_finite() && manaster_koehler > lo && manaster_koehler < hi {
        manaster_koehler
    } else {
        0.5 * (lo + hi)
    };
    guess.clamp(lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
}

#[verified_engine::verified]
fn propose_safeguarded_halley_step(
    sigma: f64,
    diff: f64,
    vega: f64,
    d1: f64,
    d2: f64,
    lo: f64,
    hi: f64,
) -> f64 {
    let mid = 0.5 * (lo + hi);
    if !vega.is_finite() || vega < 1e-12 {
        return mid;
    }
    let ratio = (d1 * d2) / sigma;
    let denom = vega - 0.5 * diff * ratio;
    let candidate = if denom.is_finite() && denom.abs() > 1e-14 {
        sigma - diff / denom
    } else {
        sigma - diff / vega
    };
    if candidate.is_finite() && candidate > lo && candidate < hi {
        candidate
    } else {
        mid
    }
}

#[cfg(test)]
#[path = "implied_vol_tests.rs"]
mod tests;
