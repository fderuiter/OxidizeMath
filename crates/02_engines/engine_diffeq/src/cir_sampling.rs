// [cite:engine_diffeq]
//! Private `#![no_std]` zero-allocation stochastic sampling helpers for exact CIR and QE transitions.

use math_commons::special_functions::ln_gamma;
use math_rng::RngScalar;
use math_scalars::{ComplexField, RealField};
use rand_core::RngCore;

/// Upper threshold for exact Knuth Poisson sampling before switching to Hörmann PTRS.
const POISSON_KNUTH_MAX: f64 = 10.0;
/// Upper threshold for exact Hörmann PTRS Poisson sampling before using variance-space fallback.
const POISSON_PTRS_MAX: f64 = 1.0e12;

#[verified_engine::verified]
pub(crate) fn sample_standard_normal<R: RngCore + ?Sized>(rng: &mut R) -> f64 {
    let u1 = f64::sample_open(rng);
    let u2 = f64::sample_closed_open(rng);
    let r = ComplexField::sqrt(-2.0 * ComplexField::ln(u1));
    r * ComplexField::cos(core::f64::consts::TAU * u2)
}

#[verified_engine::verified]
pub(crate) fn sample_gamma<R: RngCore + ?Sized>(shape: f64, rng: &mut R) -> f64 {
    if !shape.is_finite() || shape <= 0.0 {
        return 0.0;
    }
    let (eff_shape, boost) = if shape < 1.0 {
        let u = f64::sample_open(rng);
        let inv_shape = 1.0 / shape;
        let scale = if inv_shape.is_finite() {
            ComplexField::powf(u, inv_shape)
        } else {
            0.0
        };
        (shape + 1.0, scale)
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
fn sample_poisson_knuth<R: RngCore + ?Sized>(lambda: f64, rng: &mut R) -> f64 {
    let limit = ComplexField::exp(-lambda);
    let mut k = 0.0;
    let mut prod = 1.0;
    for _ in 0..256 {
        prod *= f64::sample_open(rng);
        if prod <= limit {
            return k;
        }
        k += 1.0;
    }
    k
}

#[verified_engine::verified]
fn sample_poisson_ptrs<R: RngCore + ?Sized>(lambda: f64, rng: &mut R) -> f64 {
    let slam = ComplexField::sqrt(lambda);
    let loglam = ComplexField::ln(lambda);
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    let ln_inv_alpha = ComplexField::ln(inv_alpha);
    for _ in 0..1024 {
        let u = f64::sample_open(rng) - 0.5;
        let v = f64::sample_open(rng);
        let us = 0.5 - ComplexField::abs(u);
        let k = RealField::floor((2.0 * a / us + b) * u + lambda + 0.43);
        if us >= 0.07 && v <= vr {
            return k;
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        let lhs = ComplexField::ln(v) + ln_inv_alpha - ComplexField::ln(a / (us * us) + b);
        let rhs = -lambda + k * loglam - ln_gamma(k + 1.0);
        if lhs <= rhs {
            return k;
        }
    }
    RealField::floor(lambda + 0.5)
}

#[verified_engine::verified]
pub(crate) fn sample_poisson<R: RngCore + ?Sized>(lambda: f64, rng: &mut R) -> f64 {
    if !lambda.is_finite() || lambda <= 0.0 {
        return 0.0;
    }
    if lambda <= POISSON_KNUTH_MAX {
        return sample_poisson_knuth(lambda, rng);
    }
    if lambda <= POISSON_PTRS_MAX {
        return sample_poisson_ptrs(lambda, rng);
    }
    let z = sample_standard_normal(rng);
    (lambda + ComplexField::sqrt(lambda) * z).max(0.0)
}

#[verified_engine::verified]
fn sample_cir_moment_matched<R: RngCore + ?Sized>(
    df: f64,
    c: f64,
    v_decay: f64,
    rng: &mut R,
) -> f64 {
    let mean = c * df + v_decay;
    let var = 2.0 * c * (c * df + 2.0 * v_decay);
    if !mean.is_finite() || !var.is_finite() || var <= 0.0 {
        return if mean.is_finite() {
            mean.max(0.0)
        } else {
            v_decay.max(0.0)
        };
    }
    let z = sample_standard_normal(rng);
    let out = mean + ComplexField::sqrt(var) * z;
    if out.is_finite() {
        out.max(0.0)
    } else {
        mean.max(0.0)
    }
}

/// Samples an exact CIR transition $v_{t+\Delta t} = c\,\chi'^2(d, v_{\text{decay}} / c)$
/// directly in variance space for $d > 1$ (Glasserman 2004, Section 3.4) and via an exact
/// Poisson-Gamma mixture for $d \le 1$, with an overflow-safe moment-matched fallback when
/// $\lambda > 10^{12}$ or non-finite.
#[verified_engine::verified]
pub(crate) fn sample_cir_transition<R: RngCore + ?Sized>(
    df: f64,
    c: f64,
    v_decay: f64,
    rng: &mut R,
) -> f64 {
    if df > 1.0 {
        let z = sample_standard_normal(rng);
        let root = ComplexField::sqrt(c) * z + ComplexField::sqrt(v_decay);
        let gamma_part = 2.0 * c * sample_gamma(0.5 * (df - 1.0), rng);
        let next = root * root + gamma_part;
        return if next.is_finite() {
            next.max(0.0)
        } else {
            sample_cir_moment_matched(df, c, v_decay, rng)
        };
    }
    if v_decay <= 0.0 {
        let next = 2.0 * c * sample_gamma(0.5 * df, rng);
        return if next.is_finite() { next.max(0.0) } else { 0.0 };
    }
    let lambda = 0.5 * (v_decay / c);
    if !lambda.is_finite() || lambda > POISSON_PTRS_MAX {
        return sample_cir_moment_matched(df, c, v_decay, rng);
    }
    let n = sample_poisson(lambda, rng);
    let total_df = df + 2.0 * n;
    let next = 2.0 * c * sample_gamma(0.5 * total_df, rng);
    if next.is_finite() {
        next.max(0.0)
    } else {
        sample_cir_moment_matched(df, c, v_decay, rng)
    }
}
