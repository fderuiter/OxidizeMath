// [cite:press2007numerical]
//! Asymptotic, log-series, subnormal-exponentiation, and negative-order reflection helpers
//! for Bessel functions $J_\nu(x)$ and $Y_\nu(x)$.

use super::super::{MAX_EXP_F64, exp_subnormal_signed};
use statrs::function::gamma::ln_gamma;
use std::f64::consts::{EULER_GAMMA, LN_2, PI};

const ASYMP_EPS: f64 = 1e-16;

/// Evaluates Hankel's asymptotic expansion (DLMF 10.17.3–10.17.4) for $J_\nu(x)$ and $Y_\nu(x)$
/// when $x \ge 25$ and $x > 0.65\nu^2 + 22$.
#[verified_engine::verified]
pub(super) fn bessel_hankel_asymptotic(nu: f64, x: f64) -> (f64, f64) {
    let mu = 4.0 * nu * nu;
    let mut p_sum = 1.0;
    let mut q_sum = 0.0;
    let mut term = 1.0;

    for k in 1..=48_usize {
        let odd = (2 * k - 1) as f64;
        let denom = (k as f64) * 8.0 * x;
        if !denom.is_finite() {
            break;
        }
        let next_term = term * ((mu - odd * odd) / denom);
        if !next_term.is_finite() || (next_term.abs() > term.abs() && k > 4) {
            break;
        }
        term = next_term;
        let sign = if (k / 2) % 2 == 1 { -1.0 } else { 1.0 };
        if k % 2 == 0 {
            p_sum += sign * term;
        } else {
            q_sum += sign * term;
        }
        if term.abs() < 1e-17 {
            break;
        }
    }

    let phase_turns = (0.5 * nu + 0.25).rem_euclid(2.0);
    let chi = x - phase_turns * PI;
    let (sin_chi, cos_chi) = chi.sin_cos();
    let amp = ((2.0 / PI) / x).sqrt();
    let j_val = amp * (p_sum * cos_chi - q_sum * sin_chi);
    let y_val = amp * (p_sum * sin_chi + q_sum * cos_chi);
    (j_val, y_val)
}

/// Evaluates Temme's `1/x`-free small-$x$ series for $Y_\mu(x)$ when $0 < \mu \le 0.5$ and $x < 10^{-8}$.
#[verified_engine::verified]
fn bessel_y_tiny_x_unit_strip(mu: f64, x: f64) -> f64 {
    let pimu = PI * mu;
    let fact = if pimu.abs() < ASYMP_EPS {
        1.0
    } else {
        pimu / pimu.sin()
    };
    let d_log = LN_2 - x.ln();
    let e_val = mu * d_log;
    let fact2 = if e_val.abs() < ASYMP_EPS {
        1.0
    } else {
        e_val.sinh() / e_val
    };
    let gam_pl = (-ln_gamma(1.0 + mu)).exp();
    let gam_mi = (-ln_gamma(1.0 - mu)).exp();
    let gam1 = if mu.abs() > 1e-6 {
        (gam_mi - gam_pl) / (2.0 * mu)
    } else {
        -EULER_GAMMA
    };
    let gam2 = 0.5 * (gam_mi + gam_pl);
    let ff = (2.0 / PI) * fact * (gam1 * e_val.cosh() + gam2 * fact2 * d_log);
    let e_exp = e_val.exp();
    let q = 1.0 / (e_exp * PI * gam_mi);
    let pimu2 = 0.5 * pimu;
    let fact3 = if pimu2.abs() < ASYMP_EPS {
        1.0
    } else {
        pimu2.sin() / pimu2
    };
    let r = PI * pimu2 * fact3 * fact3;
    let sum0 = ff + r * q;
    let x_half = 0.5 * x;
    let d_sq = -(x_half * x_half);
    if d_sq == 0.0 {
        return -sum0;
    }
    let p = e_exp / (PI * gam_pl);
    let ff1 = (ff + p + q) / (1.0 - mu * mu);
    let q1 = q / (1.0 + mu);
    -(sum0 + d_sq * (ff1 + r * q1))
}

/// Evaluates DLMF 10.7 / 10.19 log-series for $Y_\nu(x)$ when $\nu > 0.5$ and ($x < 10^{-8}$ or $x^2 \le \nu + 1$).
#[verified_engine::verified]
fn bessel_y_log_series_gt_half(nu: f64, x: f64, ln_half_x: f64, j_val: f64) -> f64 {
    let q = 0.25 * x * x;
    let mut s_y = 1.0;
    if q > 0.0 {
        if nu < 1.0 {
            if 1.0 - nu > 1e-4 {
                s_y += q / (nu - 1.0);
            }
        } else {
            let mut term = 1.0;
            for k in 1..=48_usize {
                let k_f = k as f64;
                let denom_nu = nu - k_f;
                if denom_nu <= 0.25 {
                    break;
                }
                let next_term = term * (q / (k_f * denom_nu));
                if next_term > term && k > 1 {
                    break;
                }
                term = next_term;
                s_y += term;
                if term.abs() < ASYMP_EPS * s_y.abs() {
                    break;
                }
            }
        }
    }
    let log_mag = ln_gamma(nu) - PI.ln() - nu * ln_half_x + s_y.ln();
    if log_mag > MAX_EXP_F64 {
        return f64::NEG_INFINITY;
    }
    let mut y_val = exp_subnormal_signed(-1.0, log_mag);
    let rem = nu.rem_euclid(2.0);
    if (rem - rem.round()).abs() > 1e-4 && j_val != 0.0 && j_val.is_finite() {
        let (sin_p, cos_p) = (rem * PI).sin_cos();
        if sin_p.abs() > 1e-12 && cos_p != 0.0 {
            y_val += j_val * (cos_p / sin_p);
        }
    }
    y_val
}

/// Evaluates $(J_\nu(x), Y_\nu(x))$ without `2/x` division when $x < 10^{-8}$ or ($\nu \ge 25$ and $x^2 \le \nu + 1$).
#[verified_engine::verified]
pub(super) fn bessel_jy_small_x_or_large_nu(nu: f64, x: f64) -> (f64, f64) {
    let ln_half_x = x.ln() - LN_2;
    let q = 0.25 * x * x;
    let mut s_j = 1.0;
    if q > 0.0 {
        let mut term = 1.0;
        for k in 1..=48_usize {
            let k_f = k as f64;
            term *= -q / (k_f * (nu + k_f));
            s_j += term;
            if term.abs() < ASYMP_EPS * s_j.abs() {
                break;
            }
        }
    }
    let j_val = if nu == 0.0 {
        s_j
    } else {
        let log_j = nu * ln_half_x - ln_gamma(nu + 1.0) + s_j.ln();
        exp_subnormal_signed(1.0, log_j)
    };

    let y_val = if nu == 0.0 {
        (2.0 / PI) * (ln_half_x + EULER_GAMMA)
    } else if nu <= 0.5 {
        bessel_y_tiny_x_unit_strip(nu, x)
    } else {
        bessel_y_log_series_gt_half(nu, x, ln_half_x, j_val)
    };
    (j_val, y_val)
}

/// Reflects $J_{-\alpha}(|x|)$ for $\alpha = |\nu| > 0$, guarding exact integers and negative half-integers.
#[verified_engine::verified]
pub(super) fn reflect_bessel_j_negative(abs_nu: f64, is_int: bool, j_pos: f64, y_pos: f64) -> f64 {
    if is_int {
        let odd = (abs_nu.round().rem_euclid(2.0) - 1.0).abs() < 0.5;
        return if odd { -j_pos } else { j_pos };
    }
    let rem = abs_nu.rem_euclid(2.0);
    if rem == 0.5 {
        return -y_pos;
    }
    if rem == 1.5 {
        return y_pos;
    }
    let (sin_p, cos_p) = (rem * PI).sin_cos();
    let j_part = if cos_p == 0.0 || j_pos == 0.0 {
        0.0
    } else {
        j_pos * cos_p
    };
    let y_part = if sin_p == 0.0 || y_pos == 0.0 {
        0.0
    } else {
        y_pos * sin_p
    };
    j_part - y_part
}

/// Reflects $Y_{-\alpha}(x)$ for $\alpha = |\nu| > 0$, guarding exact integers and negative half-integers.
#[verified_engine::verified]
pub(super) fn reflect_bessel_y_negative(abs_nu: f64, is_int: bool, j_pos: f64, y_pos: f64) -> f64 {
    if is_int {
        let odd = (abs_nu.round().rem_euclid(2.0) - 1.0).abs() < 0.5;
        return if odd { -y_pos } else { y_pos };
    }
    let rem = abs_nu.rem_euclid(2.0);
    if rem == 0.5 {
        return j_pos;
    }
    if rem == 1.5 {
        return -j_pos;
    }
    let (sin_p, cos_p) = (rem * PI).sin_cos();
    let j_part = if sin_p == 0.0 || j_pos == 0.0 {
        0.0
    } else {
        j_pos * sin_p
    };
    let y_part = if cos_p == 0.0 || y_pos == 0.0 {
        0.0
    } else {
        y_pos * cos_p
    };
    j_part + y_part
}
