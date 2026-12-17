//! Zero-allocation closed-form parameter seed estimators for nonlinear curve models.
// [cite:engine_opt]

#[path = "seeds_sinusoidal.rs"]
mod seeds_sinusoidal;

use crate::error::FitError;
use math_scalars::series::PointSeries;
use math_scalars::{ComplexField, RealField, WeightedMoments};

/// Streaming accumulator for weighted linear regression $v = \alpha + \beta u$ on the stack.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WeightedOlsAccum {
    moments: WeightedMoments<f64>,
}

impl WeightedOlsAccum {
    /// Number of valid weighted observations accumulated so far.
    #[inline]
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.moments.count()
    }

    /// Adds a weighted `(u, v)` sample with positive finite weight `w`.
    #[inline]
    pub fn push(&mut self, u: f64, v: f64, w: f64) {
        self.moments.push(u, v, w);
    }

    /// Solves for `(intercept, slope)` or returns [`FitError::SingularMatrix`].
    #[verified_engine::verified]
    pub fn solve(&self) -> Result<(f64, f64), FitError> {
        let count = self.moments.count();
        if count < 2 {
            return Err(FitError::InsufficientPoints {
                required: 2,
                actual: count,
            });
        }
        self.moments
            .ols_slope_intercept()
            .ok_or(FitError::SingularMatrix)
    }
}

#[inline]
pub(super) fn unshift_intercept(alpha: f64, slope: f64, offset: f64) -> f64 {
    let (prod, prod_err) = slope.two_prod(offset);
    let (s, s_err) = alpha.two_sum(-prod);
    s + (s_err - prod_err)
}

/// Solves weighted linear regression $v = \alpha + \beta u$ over `[u, v, w]` triples.
#[verified_engine::verified]
pub fn weighted_ols_line(samples: &[[f64; 3]]) -> Result<(f64, f64), FitError> {
    weighted_ols_line_inner(samples)
}

fn weighted_ols_line_inner(samples: &[[f64; 3]]) -> Result<(f64, f64), FitError> {
    let mut acc = WeightedOlsAccum::default();
    for &[u, v, w] in samples {
        acc.push(u, v, w);
    }
    acc.solve()
}

/// Estimates closed-form initial parameters `[a, b]` for $y = a e^{b x}$ via $y^2$-weighted log-OLS.
#[verified_engine::verified]
pub fn seed_exponential<P: PointSeries + ?Sized>(points: &P) -> Result<[f64; 2], FitError> {
    let [a_u, b, x0] = seed_exponential_shifted(points)?;
    let a = a_u * ComplexField::exp((-b * x0).clamp(-700.0, 700.0));
    if a.is_finite() && b.is_finite() {
        Ok([a, b])
    } else {
        Err(FitError::InvalidDomain {
            reason: "non-finite exponential seed parameters",
        })
    }
}

pub(super) fn seed_exponential_shifted<P: PointSeries + ?Sized>(
    points: &P,
) -> Result<[f64; 3], FitError> {
    let (finite_n, x_min, y_min, y_max) = scan_positive_y_bounds(points);
    if finite_n < 2 {
        return Err(FitError::InsufficientPoints {
            required: 2,
            actual: finite_n,
        });
    }
    if !y_min.is_finite() || !y_max.is_finite() || y_max <= 0.0 {
        return Err(FitError::InvalidDomain {
            reason: "exponential fit requires at least 2 points with y > 0",
        });
    }
    let x0 = if x_min.is_finite() { x_min } else { 0.0 };
    let mut acc = WeightedOlsAccum::default();
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() && p[1] > 0.0 {
            let v = RealField::ln_1p((p[1] - y_min) / y_min);
            let r = p[1] / y_max;
            acc.push(p[0] - x0, v, r * r);
        }
    }
    if acc.sample_count() < 2 {
        return Err(FitError::InvalidDomain {
            reason: "exponential fit requires at least 2 points with y > 0",
        });
    }
    let (alpha, b) = acc.solve()?;
    let a_u = y_min * ComplexField::exp(alpha);
    if a_u.is_finite() && a_u > 0.0 && b.is_finite() {
        Ok([a_u, b, x0])
    } else {
        Err(FitError::InvalidDomain {
            reason: "non-finite exponential seed parameters",
        })
    }
}

fn scan_positive_y_bounds<P: PointSeries + ?Sized>(points: &P) -> (usize, f64, f64, f64) {
    let mut finite_n = 0usize;
    let mut x_min = f64::INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = 0.0_f64;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() {
            finite_n += 1;
            x_min = x_min.min(p[0]);
            if p[1] > 0.0 {
                y_min = y_min.min(p[1]);
                y_max = y_max.max(p[1]);
            }
        }
    }
    (finite_n, x_min, y_min, y_max)
}

/// Estimates closed-form initial parameters `[a, b]` for $y = a x^b$ ($x > 0, y > 0$).
#[verified_engine::verified]
pub fn seed_power_law<P: PointSeries + ?Sized>(points: &P) -> Result<[f64; 2], FitError> {
    seed_power_law_inner(points)
}

fn seed_power_law_inner<P: PointSeries + ?Sized>(points: &P) -> Result<[f64; 2], FitError> {
    let (finite_n, pos_n, x_min, y_min, y_max) = scan_positive_xy_bounds(points);
    if finite_n < 2 {
        return Err(FitError::InsufficientPoints {
            required: 2,
            actual: finite_n,
        });
    }
    if pos_n < 2 || !x_min.is_finite() || !y_min.is_finite() || y_max <= 0.0 {
        return Err(FitError::InvalidDomain {
            reason: "power-law fit requires at least 2 points with x > 0 and y > 0",
        });
    }
    let mut acc = WeightedOlsAccum::default();
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() && p[0] > 0.0 && p[1] > 0.0 {
            let u = RealField::ln_1p((p[0] - x_min) / x_min);
            let v = RealField::ln_1p((p[1] - y_min) / y_min);
            let r = p[1] / y_max;
            acc.push(u, v, r * r);
        }
    }
    if acc.sample_count() < 2 {
        return Err(FitError::InvalidDomain {
            reason: "power-law fit requires at least 2 points with x > 0 and y > 0",
        });
    }
    let (alpha, b) = acc.solve()?;
    let (s0, e0) = alpha.two_sum(ComplexField::ln(y_min));
    let (prod, prod_err) = b.two_prod(ComplexField::ln(x_min));
    let (s1, e1) = s0.two_sum(-prod);
    let ln_a = s1 + (e0 + e1 - prod_err);
    let a = ComplexField::exp(ln_a);
    if a.is_finite() && b.is_finite() {
        Ok([a, b])
    } else {
        Err(FitError::InvalidDomain {
            reason: "non-finite power-law seed parameters",
        })
    }
}

pub(super) fn scan_positive_xy_bounds<P: PointSeries + ?Sized>(
    points: &P,
) -> (usize, usize, f64, f64, f64) {
    let mut finite_n = 0usize;
    let mut pos_n = 0usize;
    let mut x_min = f64::INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = 0.0_f64;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() {
            finite_n += 1;
            if p[0] > 0.0 && p[1] > 0.0 {
                pos_n += 1;
                x_min = x_min.min(p[0]);
                y_min = y_min.min(p[1]);
                y_max = y_max.max(p[1]);
            }
        }
    }
    (finite_n, pos_n, x_min, y_min, y_max)
}

/// Estimates exact closed-form parameters `[a, b]` for $y = a + b \ln(x)$ ($x > 0$).
#[verified_engine::verified]
pub fn seed_logarithmic<P: PointSeries + ?Sized>(points: &P) -> Result<[f64; 2], FitError> {
    seed_logarithmic_inner(points)
}

fn seed_logarithmic_inner<P: PointSeries + ?Sized>(points: &P) -> Result<[f64; 2], FitError> {
    let mut finite_n = 0usize;
    let mut x_min = f64::INFINITY;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() {
            finite_n += 1;
            if p[0] > 0.0 {
                x_min = x_min.min(p[0]);
            }
        }
    }
    if finite_n < 2 {
        return Err(FitError::InsufficientPoints {
            required: 2,
            actual: finite_n,
        });
    }
    if !x_min.is_finite() {
        return Err(FitError::InvalidDomain {
            reason: "logarithmic fit requires at least 2 points with x > 0",
        });
    }
    let mut acc = WeightedOlsAccum::default();
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() && p[0] > 0.0 {
            let u = RealField::ln_1p((p[0] - x_min) / x_min);
            acc.push(u, p[1], 1.0);
        }
    }
    if acc.sample_count() < 2 {
        return Err(FitError::InvalidDomain {
            reason: "logarithmic fit requires at least 2 points with x > 0",
        });
    }
    let (alpha, b) = acc.solve()?;
    let a = unshift_intercept(alpha, b, ComplexField::ln(x_min));
    if a.is_finite() && b.is_finite() {
        Ok([a, b])
    } else {
        Err(FitError::SingularMatrix)
    }
}

/// Estimates initial parameters `[L, k, x0]` for $y = L / (1 + e^{-k(x - x_0)})$.
#[verified_engine::verified]
pub fn seed_logistic<P: PointSeries + ?Sized>(points: &P) -> Result<[f64; 3], FitError> {
    seed_logistic_inner(points)
}

fn seed_logistic_inner<P: PointSeries + ?Sized>(points: &P) -> Result<[f64; 3], FitError> {
    let (finite_n, x_min, x_max, y_max) = scan_logistic_bounds(points);
    if finite_n < 3 {
        return Err(FitError::InsufficientPoints {
            required: 3,
            actual: finite_n,
        });
    }
    if !y_max.is_finite() || y_max <= 0.0 {
        return Err(FitError::InvalidDomain {
            reason: "logistic fit requires positive response values",
        });
    }
    let l_est = 1.05 * y_max;
    let mut acc = WeightedOlsAccum::default();
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() && p[1] > 0.0 && p[1] < l_est {
            let ratio = (l_est / p[1]) - 1.0;
            if ratio > 0.0 {
                let yn = p[1] / l_est;
                let w = ComplexField::powi(yn * (1.0 - yn), 2);
                acc.push(p[0] - x_min, ComplexField::ln(ratio), w);
            }
        }
    }
    let x_mid = 0.5 * (x_min + x_max);
    let span = (x_max - x_min).abs();
    let x_mag = x_min.abs().max(x_max.abs());
    if span <= 0.0 || span <= 0.5 * f64::EPSILON * x_mag {
        return Err(FitError::SingularMatrix);
    }
    if let Ok((intercept, slope)) = acc.solve() {
        let k_lo = (1e-4 / span).min(1e-4);
        let k_hi = (1e4 / span).max(1e4);
        let k_raw = -slope;
        let k_sign = if k_raw < 0.0 { -1.0 } else { 1.0 };
        let k = k_sign * k_raw.abs().clamp(k_lo, k_hi);
        let x0 = if k_raw.abs() * span > 1e-9 {
            let cand = x_min + intercept / k;
            let lo = x_min - 10.0 * span;
            let hi = x_max + 10.0 * span;
            if cand.is_finite() && (lo..=hi).contains(&cand) {
                cand
            } else {
                x_mid
            }
        } else {
            x_mid
        };
        Ok([l_est, k, x0])
    } else {
        Ok([l_est, 4.0 / span, x_mid])
    }
}

fn scan_logistic_bounds<P: PointSeries + ?Sized>(points: &P) -> (usize, f64, f64, f64) {
    let mut finite_n = 0usize;
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() {
            finite_n += 1;
            x_min = x_min.min(p[0]);
            x_max = x_max.max(p[0]);
            y_max = y_max.max(p[1]);
        }
    }
    (finite_n, x_min, x_max, y_max)
}

/// Estimates initial parameters `[A, B, C, D]` for $y = A \sin(B x + C) + D$ on the stack.
#[verified_engine::verified]
pub fn seed_sinusoidal<P: PointSeries + ?Sized>(points: &P) -> Result<[f64; 4], FitError> {
    seeds_sinusoidal::seed_sinusoidal_inner(points)
}
