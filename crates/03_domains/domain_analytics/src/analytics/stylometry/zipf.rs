//! Zipf-Mandelbrot rank-frequency nonlinear regression backed by `engine_opt::fit::levenberg_marquardt`.

use crate::error::StylometryError;
use engine_opt::fit::levenberg_marquardt;
use math_scalars::series::PointSeries;

/// Fitted Zipf-Mandelbrot rank-frequency law $f(r) = \frac{C}{(r + q)^s}$.
///
/// Reference: Mandelbrot, B. (1953), *An Informational Theory of the Statistical Structure of
/// Language*; Baayen, R. H. (2001), *Word Frequency Distributions*, DOI: `10.1007/978-94-010-0844-0`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Fits $\ln f(r) = \ln C - s \ln(r + q)$ via zero-allocation damped Levenberg-Marquardt
/// (`engine_opt::fit::levenberg_marquardt`) with analytic Jacobian and lower-bounded shift $q > -1$.
///
/// # Domain of Validity
/// Requires at least 4 positive rank-frequency observations with $r_i \ge 1$ and $f_i > 0$.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::stylometry::fit_zipf_mandelbrot;
///
/// let ranks = [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 50.0];
/// let freqs: [f64; 8] = ranks.map(|r| 1000.0 / (r + 2.7_f64).powf(1.15));
/// let fit = fit_zipf_mandelbrot(&ranks, &freqs).unwrap();
/// assert!((fit.exponent_s - 1.15).abs() < 1e-4);
/// assert!((fit.shift_q - 2.7).abs() < 1e-3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZipfMandelbrotFit {
    /// Scale amplitude $C > 0$.
    pub scale_c: f64,
    /// Power-law exponent $s$.
    pub exponent_s: f64,
    /// Mandelbrot rank shift $q > -1$ (`0.0` for pure Zipf).
    pub shift_q: f64,
    /// Root mean squared error in log-frequency space.
    pub log_rmse: f64,
}

impl ZipfMandelbrotFit {
    /// Predicts frequency $\hat{f}(r) = C / (r + q)^s$ at positive rank $r$.
    #[inline]
    #[verified_engine::verified]
    pub fn predict(&self, rank: f64) -> f64 {
        self.scale_c / (rank + self.shift_q).max(1e-12).powf(self.exponent_s)
    }
}

struct LogRankSeries<'a> {
    ranks: &'a [f64],
    freqs: &'a [f64],
}

impl PointSeries for LogRankSeries<'_> {
    #[verified_engine::verified]
    fn len(&self) -> usize {
        self.ranks.len()
    }

    #[verified_engine::verified]
    fn x_at(&self, idx: usize) -> f64 {
        self.ranks[idx]
    }

    #[verified_engine::verified]
    fn y_at(&self, idx: usize) -> f64 {
        self.freqs[idx].ln()
    }
}

#[verified_engine::verified]
fn validate_ranks_and_freqs(ranks: &[f64], freqs: &[f64]) -> Result<(), StylometryError> {
    if ranks.len() < 4 {
        return Err(StylometryError::EmptyInput {
            reason: "Zipf-Mandelbrot fitting requires at least 4 rank-frequency points",
        });
    }
    if ranks.len() != freqs.len() {
        return Err(StylometryError::DimensionMismatch {
            expected: ranks.len(),
            actual: freqs.len(),
        });
    }
    for (&r, &f) in ranks.iter().zip(freqs.iter()) {
        if !r.is_finite() || r <= 0.0 {
            return Err(StylometryError::InvalidValue {
                name: "rank",
                value: r,
            });
        }
        if !f.is_finite() || f <= 0.0 {
            return Err(StylometryError::InvalidValue {
                name: "frequency",
                value: f,
            });
        }
    }
    Ok(())
}

/// Fits a pure Zipf baseline $f(r) = C / r^s$ ($q = 0$) via exact OLS in log-log space.
///
/// Reference: Baayen (2001), DOI: `10.1007/978-94-010-0844-0`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Closed-form two-parameter log-log linear regression with zero heap allocations.
///
/// # Domain of Validity
/// Requires at least 4 positive finite `(rank, frequency)` pairs with non-constant ranks.
#[verified_engine::verified]
pub fn fit_pure_zipf(ranks: &[f64], freqs: &[f64]) -> Result<ZipfMandelbrotFit, StylometryError> {
    validate_ranks_and_freqs(ranks, freqs)?;
    let n = ranks.len() as f64;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for (&r, &f) in ranks.iter().zip(freqs.iter()) {
        sx += r.ln();
        sy += f.ln();
    }
    let mx = sx / n;
    let my = sy / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&r, &f) in ranks.iter().zip(freqs.iter()) {
        let dx = r.ln() - mx;
        let dy = f.ln() - my;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    if sxx <= 1e-15 {
        return Err(StylometryError::InvalidValue {
            name: "rank_variance",
            value: sxx,
        });
    }
    let s = -sxy / sxx;
    let ln_c = my + s * mx;
    let mut sse = 0.0;
    for (&r, &f) in ranks.iter().zip(freqs.iter()) {
        let err = f.ln() - (ln_c - s * r.ln());
        sse += err * err;
    }
    Ok(ZipfMandelbrotFit {
        scale_c: ln_c.exp(),
        exponent_s: s,
        shift_q: 0.0,
        log_rmse: (sse / n).sqrt(),
    })
}

/// Fits the 3-parameter Zipf-Mandelbrot law $f(r) = C / (r + q)^s$ via `engine_opt::fit::levenberg_marquardt`.
///
/// Reference: Baayen (2001), DOI: `10.1007/978-94-010-0844-0`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Parameterizes $q = e^{\theta_2} - 0.99$ to enforce $r + q > 0$ across all ranks $r \ge 1$
/// with zero heap allocations inside `engine_opt::fit::levenberg_marquardt`.
///
/// # Domain of Validity
/// Requires at least 4 positive finite `(rank, frequency)` pairs with $r_i \ge 1$.
#[verified_engine::verified]
pub fn fit_zipf_mandelbrot(
    ranks: &[f64],
    freqs: &[f64],
) -> Result<ZipfMandelbrotFit, StylometryError> {
    validate_ranks_and_freqs(ranks, freqs)?;
    let pure = fit_pure_zipf(ranks, freqs)?;
    let series = LogRankSeries { ranks, freqs };
    let initial = [pure.scale_c.ln(), pure.exponent_s.max(0.1), 0.5_f64];

    let fitted = levenberg_marquardt(&series, &initial, |r, p| {
        let ln_c = p[0];
        let s = p[1];
        let u = p[2].clamp(-12.0, 12.0);
        let q = u.exp() - 0.99;
        let shifted = (r + q).max(1e-9);
        let pred = ln_c - s * shifted.ln();
        let d_q = -s / shifted;
        let d_u = d_q * u.exp();
        (pred, [1.0, -shifted.ln(), d_u, 0.0])
    })?;

    let scale_c = fitted[0].exp();
    let exponent_s = fitted[1];
    let shift_q = fitted[2].clamp(-12.0, 12.0).exp() - 0.99;
    let mut sse = 0.0;
    for (&r, &f) in ranks.iter().zip(freqs.iter()) {
        let pred = fitted[0] - exponent_s * (r + shift_q).max(1e-9).ln();
        let err = f.ln() - pred;
        sse += err * err;
    }
    Ok(ZipfMandelbrotFit {
        scale_c,
        exponent_s,
        shift_q,
        log_rmse: (sse / (ranks.len() as f64)).sqrt(),
    })
}
