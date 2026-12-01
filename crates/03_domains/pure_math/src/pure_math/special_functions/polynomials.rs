// [cite:press2007numerical]
use super::MAX_EXP_F64;
use statrs::function::gamma::ln_gamma;

const HERMITE_RESCALE_THRESHOLD: f64 = 1e250;
const HERMITE_RESCALE_DOWN: f64 = 1e-250;
const HERMITE_RESCALE_UP: f64 = 1e250;

#[verified_engine::verified]
fn hermite_at_zero(n: u64) -> f64 {
    if n % 2 == 1 {
        return 0.0;
    }
    let half = n / 2;
    let sign = if half % 2 == 1 { -1.0 } else { 1.0 };
    let log_mag = ln_gamma(n as f64 + 1.0) - ln_gamma(half as f64 + 1.0);
    if log_mag > MAX_EXP_F64 {
        return sign * f64::INFINITY;
    }
    let mag = log_mag.exp();
    let val = if n <= 24 { mag.round() } else { mag };
    sign * val
}

/// Hermite Polynomial $H_n(x)$ (Physicists' convention).
///
/// Recurrence: $H_{n+1}(x) = 2xH_n(x) - 2nH_{n-1}(x)$
/// $H_0(x) = 1$, $H_1(x) = 2x$.
#[verified_engine::verified]
pub fn hermite(n: u64, x: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if n == 1 {
        return 2.0 * x;
    }
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return hermite_at_zero(n);
    }
    if x.is_infinite() {
        return if x.is_sign_negative() && n % 2 == 1 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }

    let abs_x = x.abs();
    let mut h_prev = 1.0_f64;
    let mut h_curr = 2.0 * x;
    let mut rescale_count = 0_u32;

    for k in 1..n {
        if h_curr.abs() > HERMITE_RESCALE_THRESHOLD
            || h_prev.abs() > HERMITE_RESCALE_THRESHOLD
            || (abs_x > 1.0 && h_curr.abs() > HERMITE_RESCALE_THRESHOLD / abs_x)
        {
            h_prev *= HERMITE_RESCALE_DOWN;
            h_curr *= HERMITE_RESCALE_DOWN;
            rescale_count += 1;
        }
        let k_f = k as f64;
        let h_next = 2.0 * x * h_curr - 2.0 * k_f * h_prev;
        if !h_next.is_finite() {
            return if x < 0.0 && n % 2 == 1 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        h_prev = h_curr;
        h_curr = h_next;
    }

    for _ in 0..rescale_count {
        h_curr *= HERMITE_RESCALE_UP;
        if !h_curr.is_finite() {
            break;
        }
    }
    h_curr
}

/// Laguerre Polynomial $L_n(x)$.
///
/// Recurrence: $(n+1)L_{n+1}(x) = (2n+1-x)L_n(x) - nL_{n-1}(x)$
/// $L_0(x) = 1$, $L_1(x) = 1 - x$.
#[verified_engine::verified]
pub fn laguerre(n: u64, x: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if n == 1 {
        return 1.0 - x;
    }

    let mut l_prev = 1.0;
    let mut l_curr = 1.0 - x;

    for k in 1..n {
        let k_f = k as f64;
        let l_next = ((2.0 * k_f + 1.0 - x) * l_curr - k_f * l_prev) / (k_f + 1.0);
        l_prev = l_curr;
        l_curr = l_next;
    }
    l_curr
}

/// Generalized (Associated) Laguerre Polynomial $L_n^{(\alpha)}(x)$ for radial hydrogenic eigenstates.
///
/// Satisfies the upward three-term recurrence:
/// $(k+1)L_{k+1}^{(\alpha)}(x) = (2k + 1 + \alpha - x)L_k^{(\alpha)}(x) - (k + \alpha)L_{k-1}^{(\alpha)}(x)$
/// with $L_0^{(\alpha)}(x) = 1$ and $L_1^{(\alpha)}(x) = 1 + \alpha - x$.
#[verified_engine::verified]
pub fn associated_laguerre(n: u64, alpha: f64, x: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if n == 1 {
        return 1.0 + alpha - x;
    }

    let mut l_prev = 1.0;
    let mut l_curr = 1.0 + alpha - x;

    for k in 1..n {
        let k_f = k as f64;
        let l_next =
            ((2.0 * k_f + 1.0 + alpha - x) * l_curr - (k_f + alpha) * l_prev) / (k_f + 1.0);
        l_prev = l_curr;
        l_curr = l_next;
    }
    l_curr
}
