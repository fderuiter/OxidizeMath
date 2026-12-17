// [cite:quantitative_finance]
//! Carr-Madan (1999) FFT Heston stochastic-volatility smiles, direct quadrature benchmarks,
//! and Hagan et al. (2002) SABR implied volatility formulas.

use crate::finance::black_scholes::OptionType;
use crate::finance::implied_vol::{
    ImpliedVolConfig, OptionContract, implied_volatility_halley_brent,
};
use engine_pde::error::PdeError;
use engine_pde::fft::try_fft_1d_inplace;
use math_scalars::Complex64;
use std::f64::consts::PI;
use thiserror::Error;

/// Errors returned by volatility surface pricers (Carr-Madan Heston FFT and Hagan SABR).
#[derive(Debug, Clone, Copy, PartialEq, Error, math_diagnostics::Diagnostic)]
pub enum VolSurfaceError {
    /// Model or contract parameter violated positivity or domain constraints.
    #[error("Invalid volatility surface parameter `{parameter}`: {value}")]
    InvalidParameter {
        /// Parameter identifier.
        parameter: &'static str,
        /// Supplied value.
        value: f64,
    },
    /// Caller scratch or output buffer was undersized.
    #[error("Buffer `{buffer}` too small: required {required}, got {actual}")]
    BufferTooSmall {
        /// Buffer identifier.
        buffer: &'static str,
        /// Minimum required length.
        required: usize,
        /// Actual length.
        actual: usize,
    },
    /// Underlying FFT error from `engine_pde`.
    #[error(transparent)]
    Fft(#[from] PdeError),
}

/// Market environment shared across strikes for volatility surface pricing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketContext {
    /// Spot price $S_0 > 0$.
    pub spot: f64,
    /// Continuously compounded risk-free rate $r$.
    pub rate: f64,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield: f64,
    /// Time to expiry $T > 0$ (years).
    pub expiry: f64,
}

/// Validated Heston (1993) stochastic volatility parameters.
///
/// $$dS_t = (r - q) S_t\,dt + \sqrt{v_t} S_t\,dW_t^{(1)}, \qquad
/// dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^{(2)}.$$
///
/// Reference: Heston (1993), *Rev. Financial Studies* 6(2), 327–343; Albrecher et al. (2007),
/// *The Little Heston Trap*, *Wilmott Magazine*.
///
/// # Stability
/// Uses the branch-cut-free Albrecher (2007) formulation of the characteristic function $\varphi(u)$
/// so complex logarithms never jump across the negative real axis for any maturity $T > 0$.
///
/// # Domain of Validity
/// Requires $v_0 > 0$, $\kappa > 0$, $\theta > 0$, $\xi > 0$, and $\rho \in [-1, 1]$.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HestonParams {
    /// Initial variance $v_0 > 0$.
    pub v0: f64,
    /// Mean-reversion speed $\kappa > 0$.
    pub kappa: f64,
    /// Long-run variance $\theta > 0$.
    pub theta: f64,
    /// Volatility of variance $\xi > 0$.
    pub xi: f64,
    /// Spot-variance correlation $\rho \in [-1, 1]$.
    pub rho: f64,
}

impl HestonParams {
    /// Validates and constructs [`HestonParams`].
    #[verified_engine::verified]
    pub fn try_new(
        v0: f64,
        kappa: f64,
        theta: f64,
        xi: f64,
        rho: f64,
    ) -> Result<Self, VolSurfaceError> {
        if !v0.is_finite() || v0 <= 0.0 {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "v0",
                value: v0,
            });
        }
        if !kappa.is_finite() || kappa <= 0.0 {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "kappa",
                value: kappa,
            });
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "theta",
                value: theta,
            });
        }
        if !xi.is_finite() || xi <= 0.0 {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "xi",
                value: xi,
            });
        }
        if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "rho",
                value: rho,
            });
        }
        Ok(Self {
            v0,
            kappa,
            theta,
            xi,
            rho,
        })
    }

    /// Returns the Feller ratio $2\kappa\theta / \xi^2$.
    #[inline]
    #[must_use]
    pub fn feller_ratio(&self) -> f64 {
        (2.0 * self.kappa * self.theta) / (self.xi * self.xi)
    }
}

/// Evaluates the branch-cut-free Albrecher (2007) Heston characteristic function
/// $\varphi(u) = \mathbb{E}\bigl[e^{i u \ln S_T}\bigr]$.
#[verified_engine::verified]
pub fn heston_characteristic_fn(u: Complex64, mkt: &MarketContext, p: &HestonParams) -> Complex64 {
    let i = Complex64::new(0.0, 1.0);
    let x0 = mkt.spot.ln();
    let xi2 = p.xi * p.xi;
    let b = Complex64::new(p.kappa, 0.0) - p.rho * p.xi * i * u;
    let d = (b * b + xi2 * (i * u + u * u)).sqrt();
    let g = (b - d) / (b + d);
    let exp_neg_dt = (-d * mkt.expiry).exp();
    let one = Complex64::new(1.0, 0.0);
    let denom = one - g * exp_neg_dt;
    let c_term = i * u * (x0 + (mkt.rate - mkt.dividend_yield) * mkt.expiry)
        + (p.kappa * p.theta / xi2) * ((b - d) * mkt.expiry - 2.0 * (denom / (one - g)).ln());
    let d_term = ((b - d) / xi2) * ((one - exp_neg_dt) / denom);
    (c_term + d_term * p.v0).exp()
}

/// Configuration for Carr-Madan (1999) FFT Heston call pricing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrMadanConfig {
    /// Radix-2 FFT grid size $N$ (e.g. `1024` or `4096`).
    pub fft_size: usize,
    /// Frequency spacing $\eta > 0$ (e.g. `0.25`).
    pub eta: f64,
    /// Damping parameter $\alpha > 0$ (e.g. `1.5`).
    pub alpha: f64,
}

impl Default for CarrMadanConfig {
    fn default() -> Self {
        Self {
            fft_size: 1024,
            eta: 0.25,
            alpha: 1.5,
        }
    }
}

/// Zero-allocation Carr-Madan (1999) FFT pricer for European Heston calls across `strikes`.
///
/// Uses Simpson's rule weights and [`engine_pde::fft::try_fft_1d_inplace`] over caller-provided
/// `fft_buf` (`len >= 2 * cfg.fft_size`), then linearly interpolates call prices onto `strikes`.
///
/// Reference: Carr & Madan (1999), *Option Valuation Using the Fast Fourier Transform*,
/// *J. Computational Finance* 2(4), 61–73.
///
/// # Stability
/// Damping exponent $\alpha > 0$ ensures square-integrability of the modified call price while
/// Albrecher's Little Heston Trap eliminates branch-cut discontinuities.
///
/// # Domain of Validity
/// Requires `cfg.fft_size` power of two (`>= 16`), `cfg.eta > 0`, `cfg.alpha > 0`,
/// `fft_buf.len() >= 2 * cfg.fft_size`, and `prices_out.len() >= strikes.len()`.
#[verified_engine::verified]
pub fn heston_carr_madan_fft_into(
    params: &HestonParams,
    mkt: &MarketContext,
    strikes: &[f64],
    cfg: &CarrMadanConfig,
    fft_buf: &mut [f64],
    prices_out: &mut [f64],
) -> Result<(), VolSurfaceError> {
    if !mkt.spot.is_finite() || mkt.spot <= 0.0 || !mkt.expiry.is_finite() || mkt.expiry <= 0.0 {
        return Err(VolSurfaceError::InvalidParameter {
            parameter: "spot_or_expiry",
            value: mkt.expiry,
        });
    }
    let n = cfg.fft_size;
    if n < 16 || !n.is_power_of_two() || cfg.eta <= 0.0 || cfg.alpha <= 0.0 {
        return Err(VolSurfaceError::InvalidParameter {
            parameter: "carr_madan_cfg",
            value: n as f64,
        });
    }
    if fft_buf.len() < 2 * n {
        return Err(VolSurfaceError::BufferTooSmall {
            buffer: "fft_buf",
            required: 2 * n,
            actual: fft_buf.len(),
        });
    }
    if prices_out.len() < strikes.len() {
        return Err(VolSurfaceError::BufferTooSmall {
            buffer: "prices_out",
            required: strikes.len(),
            actual: prices_out.len(),
        });
    }

    let lambda = (2.0 * PI) / ((n as f64) * cfg.eta);
    let b = mkt.spot.ln() - 0.5 * (n as f64) * lambda;
    let disc = (-mkt.rate * mkt.expiry).exp();
    let i = Complex64::new(0.0, 1.0);

    for j in 0..n {
        let v = (j as f64) * cfg.eta;
        let u = Complex64::new(v, -(cfg.alpha + 1.0));
        let phi = heston_characteristic_fn(u, mkt, params);
        let denom = Complex64::new(
            cfg.alpha * cfg.alpha + cfg.alpha - v * v,
            (2.0 * cfg.alpha + 1.0) * v,
        );
        let psi = (disc * phi) / denom;
        let simpson = if j == 0 {
            1.0 / 3.0
        } else if j % 2 == 1 {
            4.0 / 3.0
        } else {
            2.0 / 3.0
        };
        let val = (-i * v * b).exp() * psi * (cfg.eta * simpson);
        fft_buf[2 * j] = val.re;
        fft_buf[2 * j + 1] = val.im;
    }

    try_fft_1d_inplace(&mut fft_buf[..2 * n], n, false)?;

    for (idx, &k) in strikes.iter().enumerate() {
        let pos = ((k.ln() - b) / lambda).clamp(0.0, (n - 2) as f64);
        let lo = pos.floor() as usize;
        let frac = pos - (lo as f64);
        let k_lo = b + (lo as f64) * lambda;
        let c_lo = ((-cfg.alpha * k_lo).exp() / PI) * fft_buf[2 * lo];
        let c_hi = ((-cfg.alpha * (k_lo + lambda)).exp() / PI) * fft_buf[2 * (lo + 1)];
        prices_out[idx] = (c_lo + frac * (c_hi - c_lo)).max(0.0);
    }
    Ok(())
}

/// Direct Simpson quadrature benchmark for a single European Heston call price.
#[verified_engine::verified]
pub fn heston_quadrature_call_price(
    params: &HestonParams,
    mkt: &MarketContext,
    strike: f64,
    alpha: f64,
    n_points: usize,
    v_max: f64,
) -> f64 {
    let n = n_points.max(64) | 1;
    let dv = v_max / ((n - 1) as f64);
    let log_k = strike.ln();
    let disc = (-mkt.rate * mkt.expiry).exp();
    let i = Complex64::new(0.0, 1.0);
    let mut sum = 0.0;
    for j in 0..n {
        let v = (j as f64) * dv;
        let u = Complex64::new(v, -(alpha + 1.0));
        let phi = heston_characteristic_fn(u, mkt, params);
        let denom = Complex64::new(alpha * alpha + alpha - v * v, (2.0 * alpha + 1.0) * v);
        let integrand = ((-i * v * log_k).exp() * disc * phi / denom).re;
        let w = if j == 0 || j == n - 1 {
            1.0
        } else if j % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * integrand;
    }
    (((-alpha * log_k).exp() / PI) * sum * (dv / 3.0)).max(0.0)
}

/// Validated parameters for the Hagan et al. (2002) SABR stochastic volatility model:
/// $$dF_t = \alpha_t F_t^\beta\,dW_t^{(1)}, \qquad d\alpha_t = \nu \alpha_t\,dW_t^{(2)}.$$
///
/// Reference: Hagan, Kumar, Lesniewski & Woodward (2002), *Managing Smile Risk*, *Wilmott Magazine*.
///
/// # Stability
/// Switches smoothly to the exact ATM expansion when $|F - K| / F < 10^{-8}$ and uses small-argument
/// expansions for $z / x(z)$ as $z \to 0$, eliminating $0/0$ cancellation.
///
/// # Domain of Validity
/// Requires $\alpha > 0$, $\beta \in [0, 1]$, $\rho \in (-1, 1)$, $\nu \ge 0$, $F > 0$, $K > 0$, $T > 0$.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SabrParams {
    /// Initial volatility level $\alpha > 0$.
    pub alpha: f64,
    /// CEV backbone exponent $\beta \in [0, 1]$.
    pub beta: f64,
    /// Forward-volatility correlation $\rho \in (-1, 1)$.
    pub rho: f64,
    /// Volatility-of-volatility $\nu \ge 0$.
    pub nu: f64,
}

impl SabrParams {
    /// Validates and constructs [`SabrParams`].
    #[verified_engine::verified]
    pub fn try_new(alpha: f64, beta: f64, rho: f64, nu: f64) -> Result<Self, VolSurfaceError> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "alpha",
                value: alpha,
            });
        }
        if !beta.is_finite() || !(0.0..=1.0).contains(&beta) {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "beta",
                value: beta,
            });
        }
        if !rho.is_finite() || rho <= -1.0 || rho >= 1.0 {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "rho",
                value: rho,
            });
        }
        if !nu.is_finite() || nu < 0.0 {
            return Err(VolSurfaceError::InvalidParameter {
                parameter: "nu",
                value: nu,
            });
        }
        Ok(Self {
            alpha,
            beta,
            rho,
            nu,
        })
    }
}

/// Evaluates the Hagan et al. (2002) asymptotic Black implied volatility $\sigma_{\text{SABR}}(F, K, T)$.
#[verified_engine::verified]
pub fn sabr_implied_volatility(
    params: &SabrParams,
    forward: f64,
    strike: f64,
    expiry: f64,
) -> Result<f64, VolSurfaceError> {
    if !forward.is_finite()
        || forward <= 0.0
        || !strike.is_finite()
        || strike <= 0.0
        || !expiry.is_finite()
        || expiry <= 0.0
    {
        return Err(VolSurfaceError::InvalidParameter {
            parameter: "forward_strike_expiry",
            value: expiry,
        });
    }
    let one_m_b = 1.0 - params.beta;
    let fk_pow = (forward * strike).powf(0.5 * one_m_b);
    let log_fk = (forward / strike).ln();
    let log_fk2 = log_fk * log_fk;

    let corr_t = 1.0
        + (((one_m_b * one_m_b) / 24.0) * (params.alpha * params.alpha) / (fk_pow * fk_pow)
            + 0.25 * (params.rho * params.beta * params.nu * params.alpha) / fk_pow
            + ((2.0 - 3.0 * params.rho * params.rho) / 24.0) * params.nu * params.nu)
            * expiry;

    if log_fk.abs() < 1e-8 {
        return Ok((params.alpha / forward.powf(one_m_b)) * corr_t);
    }

    let denom_log = 1.0
        + ((one_m_b * one_m_b) / 24.0) * log_fk2
        + ((one_m_b.powi(4)) / 1920.0) * log_fk2 * log_fk2;
    let z = (params.nu / params.alpha) * fk_pow * log_fk;
    let z_over_xz = if z.abs() < 1e-7 {
        1.0
    } else {
        let root = (1.0 - 2.0 * params.rho * z + z * z).sqrt();
        let x_z = ((root + z - params.rho) / (1.0 - params.rho)).ln();
        z / x_z
    };
    Ok((params.alpha / (fk_pow * denom_log)) * z_over_xz * corr_t)
}

/// Convenience helper converting Heston Carr-Madan FFT call prices into implied volatilities in place.
#[verified_engine::verified]
pub fn heston_smile_iv_into(
    mkt: &MarketContext,
    strikes: &[f64],
    call_prices: &[f64],
    iv_out: &mut [f64],
) {
    let cfg = ImpliedVolConfig::default();
    for i in 0..strikes.len().min(call_prices.len()).min(iv_out.len()) {
        let contract = OptionContract {
            spot: mkt.spot,
            strike: strikes[i],
            rate: mkt.rate,
            dividend_yield: mkt.dividend_yield,
            time_to_expiry: mkt.expiry,
            option_type: OptionType::Call,
        };
        iv_out[i] = implied_volatility_halley_brent(call_prices[i], &contract, &cfg)
            .map_or(f64::NAN, |r| r.volatility);
    }
}

#[cfg(test)]
#[path = "vol_surface_tests.rs"]
mod tests;
