// [cite:quantitative_finance]
//! Zero-allocation hybrid Volterra FFT convolution kernel and Rough Bergomi ($H < 0.5$)
//! volatility surface pricing following Gatheral-Jaisson-Rosenbaum (2018) and
//! Bennedsen-Lunde-Pakkanen (2017).

use crate::finance::black_scholes::{BlackScholesParams, OptionType, black_scholes_merton};
use crate::finance::implied_vol::{
    ImpliedVolConfig, OptionContract, implied_volatility_halley_brent,
};
use engine_pde::error::PdeError;
use engine_pde::fft::try_fft_1d_inplace;
use math_rng::{OxidizeRng, RngScalar};
use thiserror::Error;

/// Errors returned by rough volatility Volterra kernels and Rough Bergomi pricers.
#[derive(Debug, Clone, Copy, PartialEq, Error, math_diagnostics::Diagnostic)]
pub enum RoughVolError {
    /// Hurst exponent must lie strictly in `(0.0, 0.5)` for rough volatility.
    #[error("Invalid Hurst exponent H: {value} (must be finite and in (0, 0.5))")]
    InvalidHurst {
        /// Supplied Hurst exponent $H$.
        value: f64,
    },
    /// Generic invalid scalar parameter.
    #[error("Invalid rough volatility parameter `{parameter}`: {value}")]
    InvalidParameter {
        /// Parameter name.
        parameter: &'static str,
        /// Supplied value.
        value: f64,
    },
    /// Caller-provided slice or scratch buffer was undersized.
    #[error("Buffer `{buffer}` too small: required {required}, got {actual}")]
    BufferTooSmall {
        /// Buffer identifier.
        buffer: &'static str,
        /// Minimum required length.
        required: usize,
        /// Actual length.
        actual: usize,
    },
    /// Underlying radix-2 FFT error from `engine_pde`.
    #[error(transparent)]
    Fft(#[from] PdeError),
}

/// Validated parameters for the Rough Bergomi (Bayer-Friz-Gatheral, 2016) stochastic volatility model:
/// $$v_t = \xi_0 \exp\!\left(\eta \sqrt{2H} \int_0^t (t - s)^{H - 1/2}\,dW_s - \frac{1}{2}\eta^2 t^{2H}\right).$$
///
/// Reference: Gatheral, Jaisson & Rosenbaum (2018), *Volatility is Rough*, *Quant. Finance* 18(6),
/// arXiv:1410.3394; Bennedsen, Lunde & Pakkanen (2017), *Hybrid Scheme for Brownian Semistationary Processes*.
///
/// # Stability
/// Uses the $\kappa = 1$ hybrid scheme pairing an exact 2D Gaussian draw for the singular lag $k=1$
/// with zero-allocation radix-2 FFT convolution via [`engine_pde::fft::try_fft_1d_inplace`] for lags $k \ge 1$.
///
/// # Domain of Validity
/// Requires $H \in (0, 0.5)$, $\eta > 0$, $\xi_0 > 0$, and $\rho \in [-1, 1]$.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RoughBergomiParams {
    /// Initial forward variance $\xi_0 > 0$ (e.g. $0.04$ for $20\%$ initial vol).
    pub xi0: f64,
    /// Volatility-of-volatility $\eta > 0$.
    pub eta: f64,
    /// Spot-volatility correlation $\rho \in [-1, 1]$.
    pub rho: f64,
    /// Hurst exponent $H \in (0, 0.5)$ (rough regime, typically $H \approx 0.10$).
    pub hurst: f64,
}

impl RoughBergomiParams {
    /// Validates and constructs [`RoughBergomiParams`].
    #[verified_engine::verified]
    pub fn try_new(xi0: f64, eta: f64, rho: f64, hurst: f64) -> Result<Self, RoughVolError> {
        if !hurst.is_finite() || hurst <= 0.0 || hurst >= 0.5 {
            return Err(RoughVolError::InvalidHurst { value: hurst });
        }
        if !xi0.is_finite() || xi0 <= 0.0 {
            return Err(RoughVolError::InvalidParameter {
                parameter: "xi0",
                value: xi0,
            });
        }
        if !eta.is_finite() || eta <= 0.0 {
            return Err(RoughVolError::InvalidParameter {
                parameter: "eta",
                value: eta,
            });
        }
        if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
            return Err(RoughVolError::InvalidParameter {
                parameter: "rho",
                value: rho,
            });
        }
        Ok(Self {
            xi0,
            eta,
            rho,
            hurst,
        })
    }
}

/// Simulation settings for [`rough_bergomi_smile_into`] and [`rough_bergomi_atm_skew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoughSmileConfig {
    /// Underlying spot price $S_0 > 0$.
    pub spot: f64,
    /// Continuously compounded risk-free rate $r$.
    pub rate: f64,
    /// Time to expiration $T > 0$.
    pub expiry: f64,
    /// Time discretization steps $N \ge 4$.
    pub steps: usize,
    /// Monte Carlo path count.
    pub paths: usize,
    /// Deterministic `OxidizeRng` seed.
    pub seed: u64,
}

/// Caller-owned zero-allocation scratch slices for Rough Bergomi Volterra FFT evaluation.
pub struct RoughVolWorkspace<'a> {
    /// Brownian increments $\Delta W_i$ (`len >= steps`).
    pub dw: &'a mut [f64],
    /// Correlated singular lag-1 increments (`len >= steps`).
    pub dw_sing: &'a mut [f64],
    /// Evaluated Volterra path $W_{t_i}^H$ (`len >= steps`).
    pub volterra: &'a mut [f64],
    /// Interleaved FFT buffer A (`len >= volterra_fft_buf_len(steps)`).
    pub fft_a: &'a mut [f64],
    /// Interleaved FFT buffer B (`len >= volterra_fft_buf_len(steps)`).
    pub fft_b: &'a mut [f64],
}

/// Minimum radix-2 FFT size $M \ge 2 N$ for linear Volterra convolution of `steps` increments.
#[inline]
#[must_use]
pub const fn volterra_fft_len(steps: usize) -> usize {
    if steps == 0 {
        2
    } else {
        (2 * steps).next_power_of_two()
    }
}

/// Minimum interleaved `(re, im)` `f64` scratch buffer length (`2 * volterra_fft_len(steps)`) per FFT buffer.
#[inline]
#[must_use]
pub const fn volterra_fft_buf_len(steps: usize) -> usize {
    2 * volterra_fft_len(steps)
}

/// Zero-allocation hybrid Volterra convolution kernel for fractional Brownian motion $W_t^H$ ($H < 0.5$).
///
/// Computes $W_{t_i}^H \approx \sqrt{2H}\bigl(W_{i}^{(1)} + \sum_{k=1}^{i-1} b_k^* \Delta W_{i-k}\bigr)$
/// where $W_{i}^{(1)}$ is the exact singular first-lag integral and the smooth tail convolution is
/// evaluated in $O(N \log N)$ via [`engine_pde::fft::try_fft_1d_inplace`] with zero heap allocations.
///
/// Reference: Bennedsen, Lunde & Pakkanen (2017), *Finance and Stochastics* 21, 931–965;
/// Gatheral, Jaisson & Rosenbaum (2018), arXiv:1410.3394.
///
/// # Stability
/// Optimal $L^2$ kernel weights $b_k^* = \bigl(((k+1)^{2H} - k^{2H}) / (2H)\bigr)^{1/2} \Delta t^{H - 1/2}$
/// prevent $0^{\alpha}$ singularity blowup while preserving exact lag-1 covariance.
///
/// # Domain of Validity
/// Requires `hurst` in `(0, 0.5)`, `dt > 0`, `dw.len() == dw_sing.len() == steps`,
/// `out.len() >= steps`, and `fft_a.len(), fft_b.len() >= volterra_fft_buf_len(steps)`.
#[verified_engine::verified]
pub fn hybrid_volterra_convolve_into(
    hurst: f64,
    dt: f64,
    dw: &[f64],
    dw_sing: &[f64],
    fft_a: &mut [f64],
    fft_b: &mut [f64],
    out: &mut [f64],
) -> Result<(), RoughVolError> {
    if !hurst.is_finite() || hurst <= 0.0 || hurst >= 0.5 {
        return Err(RoughVolError::InvalidHurst { value: hurst });
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(RoughVolError::InvalidParameter {
            parameter: "dt",
            value: dt,
        });
    }
    let n = dw.len();
    if n == 0 || dw_sing.len() != n {
        return Err(RoughVolError::BufferTooSmall {
            buffer: "dw_sing",
            required: n.max(1),
            actual: dw_sing.len(),
        });
    }
    if out.len() < n {
        return Err(RoughVolError::BufferTooSmall {
            buffer: "out",
            required: n,
            actual: out.len(),
        });
    }
    let m = volterra_fft_len(n);
    let buf_len = 2 * m;
    if fft_a.len() < buf_len || fft_b.len() < buf_len {
        return Err(RoughVolError::BufferTooSmall {
            buffer: "fft_scratch",
            required: buf_len,
            actual: fft_a.len().min(fft_b.len()),
        });
    }

    let a = &mut fft_a[..buf_len];
    let b = &mut fft_b[..buf_len];
    a.fill(0.0);
    b.fill(0.0);

    let two_h = 2.0 * hurst;
    let scale = two_h.sqrt();
    let dt_pow = dt.powf(hurst - 0.5);
    for k in 1..n {
        let kf = k as f64;
        let bk = (((kf + 1.0).powf(two_h) - kf.powf(two_h)) / two_h).sqrt() * dt_pow;
        a[2 * k] = bk;
    }
    for i in 0..n {
        b[2 * i] = dw[i];
    }

    try_fft_1d_inplace(a, m, false)?;
    try_fft_1d_inplace(b, m, false)?;
    for k in 0..m {
        let (ar, ai) = (a[2 * k], a[2 * k + 1]);
        let (br, bi) = (b[2 * k], b[2 * k + 1]);
        a[2 * k] = ar * br - ai * bi;
        a[2 * k + 1] = ar * bi + ai * br;
    }
    try_fft_1d_inplace(a, m, true)?;

    for i in 0..n {
        out[i] = scale * (dw_sing[i] + a[2 * i]);
    }
    Ok(())
}

/// Evaluates Rough Bergomi implied volatility smile across `strikes` into `iv_out` using
/// zero-allocation conditional Black-Scholes mixing (Romano-Touzi) over hybrid Volterra paths.
///
/// Reference: Bayer, Friz & Gatheral (2016), *Pricing under Rough Volatility*, *Quant. Finance* 16(6).
///
/// # Stability
/// Uses strictly adapted left-endpoint variance $v_{t_i}$ in the Romano-Touzi conditional
/// Black-Scholes integral with caller-preallocated [`RoughVolWorkspace`] buffers.
///
/// # Domain of Validity
/// Requires `cfg.steps >= 4`, `cfg.paths >= 1`, `strikes.len() == iv_out.len()`,
/// `price_accum.len() >= strikes.len()`, and properly sized [`RoughVolWorkspace`].
#[verified_engine::verified]
pub fn rough_bergomi_smile_into(
    params: &RoughBergomiParams,
    cfg: &RoughSmileConfig,
    strikes: &[f64],
    ws: &mut RoughVolWorkspace<'_>,
    price_accum: &mut [f64],
    iv_out: &mut [f64],
) -> Result<(), RoughVolError> {
    if !cfg.spot.is_finite()
        || cfg.spot <= 0.0
        || !cfg.expiry.is_finite()
        || cfg.expiry <= 0.0
        || !cfg.rate.is_finite()
    {
        return Err(RoughVolError::InvalidParameter {
            parameter: "contract",
            value: cfg.expiry,
        });
    }
    if cfg.steps < 4
        || cfg.paths == 0
        || strikes.len() != iv_out.len()
        || price_accum.len() < strikes.len()
    {
        return Err(RoughVolError::BufferTooSmall {
            buffer: "smile_buffers",
            required: strikes.len(),
            actual: iv_out.len().min(price_accum.len()),
        });
    }
    validate_rough_vol_workspace(ws, cfg.steps)?;
    let dt = cfg.expiry / (cfg.steps as f64);
    let sqrt_dt = dt.sqrt();
    let h = params.hurst;
    let var_sing = dt.powf(2.0 * h) / (2.0 * h);
    let cov_sing = dt.powf(h + 0.5) / (h + 0.5);
    let corr_1 = (cov_sing / (sqrt_dt * var_sing.sqrt())).clamp(-0.999_999, 0.999_999);
    let std_sing = var_sing.sqrt();
    let orth_sing = std_sing * (1.0 - corr_1 * corr_1).max(0.0).sqrt();

    let accum = &mut price_accum[..strikes.len()];
    accum.fill(0.0);
    let mut rng = OxidizeRng::new(cfg.seed);
    let steps = cfg.steps;

    for _ in 0..cfg.paths {
        sample_correlated_volterra_drivers(
            &mut rng,
            sqrt_dt,
            std_sing,
            corr_1,
            orth_sing,
            &mut ws.dw[..steps],
            &mut ws.dw_sing[..steps],
        );
        hybrid_volterra_convolve_into(
            h,
            dt,
            &ws.dw[..steps],
            &ws.dw_sing[..steps],
            ws.fft_a,
            ws.fft_b,
            &mut ws.volterra[..steps],
        )?;
        accumulate_romano_touzi_path(
            params,
            cfg,
            dt,
            strikes,
            &ws.dw[..steps],
            &ws.volterra[..steps],
            accum,
        );
    }

    let inv_paths = 1.0 / (cfg.paths as f64);
    let iv_cfg = ImpliedVolConfig::default();
    for (idx, &k) in strikes.iter().enumerate() {
        let contract = OptionContract {
            spot: cfg.spot,
            strike: k,
            rate: cfg.rate,
            dividend_yield: 0.0,
            time_to_expiry: cfg.expiry,
            option_type: OptionType::Call,
        };
        iv_out[idx] = implied_volatility_halley_brent(accum[idx] * inv_paths, &contract, &iv_cfg)
            .map_or(params.xi0.sqrt(), |r| r.volatility);
    }
    Ok(())
}

#[verified_engine::verified]
fn validate_rough_vol_workspace(
    ws: &RoughVolWorkspace<'_>,
    steps: usize,
) -> Result<(), RoughVolError> {
    let slices = [
        ("dw", ws.dw.len(), steps),
        ("dw_sing", ws.dw_sing.len(), steps),
        ("volterra", ws.volterra.len(), steps),
        ("fft_a", ws.fft_a.len(), volterra_fft_buf_len(steps)),
        ("fft_b", ws.fft_b.len(), volterra_fft_buf_len(steps)),
    ];
    for (buffer, actual, required) in slices {
        if actual < required {
            return Err(RoughVolError::BufferTooSmall {
                buffer,
                required,
                actual,
            });
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn sample_correlated_volterra_drivers(
    rng: &mut OxidizeRng,
    sqrt_dt: f64,
    std_sing: f64,
    corr_1: f64,
    orth_sing: f64,
    dw: &mut [f64],
    dw_sing: &mut [f64],
) {
    for (w, ws) in dw.iter_mut().zip(dw_sing.iter_mut()) {
        let u1 = f64::sample_open(rng);
        let u2 = f64::sample_closed_open(rng);
        let r = (-2.0 * u1.ln()).sqrt();
        let angle = core::f64::consts::TAU * u2;
        let z1 = r * angle.cos();
        let z2 = r * angle.sin();
        *w = sqrt_dt * z1;
        *ws = std_sing * corr_1 * z1 + orth_sing * z2;
    }
}

#[verified_engine::verified]
fn accumulate_romano_touzi_path(
    params: &RoughBergomiParams,
    cfg: &RoughSmileConfig,
    dt: f64,
    strikes: &[f64],
    dw: &[f64],
    volterra: &[f64],
    accum: &mut [f64],
) {
    let mut int_v = 0.0_f64;
    let mut int_sqrt_v_dw = 0.0_f64;
    let half_eta2 = 0.5 * params.eta * params.eta;
    let two_h = 2.0 * params.hurst;
    let one_m_rho2 = (1.0 - params.rho * params.rho).max(0.0);

    for i in 0..dw.len() {
        let v_i = if i == 0 {
            params.xi0
        } else {
            let t_i = (i as f64) * dt;
            let expo =
                (params.eta * volterra[i - 1] - half_eta2 * t_i.powf(two_h)).clamp(-12.0, 12.0);
            params.xi0 * expo.exp()
        };
        int_v += v_i * dt;
        int_sqrt_v_dw += v_i.sqrt() * dw[i];
    }

    let eff_spot =
        cfg.spot * (params.rho * int_sqrt_v_dw - 0.5 * params.rho * params.rho * int_v).exp();
    let eff_vol = ((one_m_rho2 * int_v) / cfg.expiry).max(1e-8).sqrt();
    for (idx, &k) in strikes.iter().enumerate() {
        if let Ok(bsm_p) = BlackScholesParams::new(eff_spot, k, cfg.rate, eff_vol, cfg.expiry) {
            accum[idx] += black_scholes_merton(&bsm_p).call.price;
        }
    }
}

/// Computes the ATM implied volatility skew $\left|\partial \sigma_{\text{IV}} / \partial k\right|_{k=0}$
/// for a Rough Bergomi model at expiry `cfg.expiry` using a symmetric log-moneyness stencil.
#[verified_engine::verified]
pub fn rough_bergomi_atm_skew(
    params: &RoughBergomiParams,
    cfg: &RoughSmileConfig,
    ws: &mut RoughVolWorkspace<'_>,
) -> Result<f64, RoughVolError> {
    let dk = 0.02_f64;
    let fwd = cfg.spot * (cfg.rate * cfg.expiry).exp();
    let strikes = [fwd * (-dk).exp(), fwd * dk.exp()];
    let mut accum = [0.0_f64; 2];
    let mut ivs = [0.0_f64; 2];
    rough_bergomi_smile_into(params, cfg, &strikes, ws, &mut accum, &mut ivs)?;
    Ok(((ivs[1] - ivs[0]) / (2.0 * dk)).abs())
}

#[cfg(test)]
#[path = "rough_vol_tests.rs"]
mod tests;
