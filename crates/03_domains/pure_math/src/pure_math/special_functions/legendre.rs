// [cite:press2007numerical]
use super::exp_subnormal_signed;
use statrs::function::gamma::ln_gamma;
use std::f64::consts::{LN_10, PI, SQRT_2};

const DIAG_UNDERFLOW_THRESHOLD: f64 = 1e-250;
const DIAG_RESCALE_BOOST: f64 = 1e250;
const DIAG_RESCALE_UNDO: f64 = 1e-250;

/// Legendre Polynomial $P_\ell(x)$ computed via recurrence relation.
///
/// $(n+1)P_{n+1}(x) = (2n+1)x P_n(x) - n P_{n-1}(x)$
#[verified_engine::verified]
pub fn legendre_p(l: u64, x: f64) -> f64 {
    if l == 0 {
        return 1.0;
    }
    if l == 1 {
        return x;
    }

    let mut p_prev = 1.0; // P_0
    let mut p_curr = x; // P_1

    for n in 1..l {
        let n_f = n as f64;
        let p_next = ((2.0 * n_f + 1.0) * x * p_curr - n_f * p_prev) / (n_f + 1.0);
        p_prev = p_curr;
        p_curr = p_next;
    }
    p_curr
}

/// Evaluates orthonormalized $\bar{P}_\ell^{|m|}(x)$ as `(scaled_val, rescale_exp)` where
/// $\bar{P}_\ell^{|m|}(x) = \text{scaled\_val} \cdot (10^{-250})^{\text{rescale\_exp}}$.
#[verified_engine::verified]
fn normalized_associated_legendre_scaled(l: u64, abs_m: u64, x: f64) -> (f64, i32) {
    let sin_theta = ((1.0 - x) * (1.0 + x)).max(0.0).sqrt();
    if abs_m > 0 && sin_theta == 0.0 {
        return (0.0, 0);
    }
    let mut p_mm = (1.0 / (4.0 * PI)).sqrt();
    let mut rescale_exp = 0_i32;
    for k in 1..=abs_m {
        let k_f = k as f64;
        p_mm *= ((2.0 * k_f - 1.0) / (2.0 * k_f)).sqrt() * sin_theta;
        if p_mm.abs() < DIAG_UNDERFLOW_THRESHOLD {
            p_mm *= DIAG_RESCALE_BOOST;
            rescale_exp += 1;
        }
    }
    let m_f = abs_m as f64;
    p_mm *= (2.0 * m_f + 1.0).sqrt();
    if l == abs_m {
        return (p_mm, rescale_exp);
    }
    let mut p_prev = p_mm;
    let mut p_curr = x * (2.0 * m_f + 3.0).sqrt() * p_mm;
    if rescale_exp > 0 && p_curr.abs() > DIAG_RESCALE_BOOST {
        p_prev *= DIAG_RESCALE_UNDO;
        p_curr *= DIAG_RESCALE_UNDO;
        rescale_exp -= 1;
    }
    for ll in (abs_m + 2)..=l {
        let ll_f = ll as f64;
        let denom = (ll_f - m_f) * (ll_f + m_f);
        let a_lm = (((2.0 * ll_f - 1.0) * (2.0 * ll_f + 1.0)) / denom).sqrt();
        let b_num = (2.0 * ll_f + 1.0) * (ll_f - 1.0 - m_f) * (ll_f - 1.0 + m_f);
        let b_lm = (b_num / ((2.0 * ll_f - 3.0) * denom)).sqrt();
        let p_next = a_lm * x * p_curr - b_lm * p_prev;
        p_prev = p_curr;
        p_curr = p_next;
        if rescale_exp > 0 && p_curr.abs() > DIAG_RESCALE_BOOST {
            p_prev *= DIAG_RESCALE_UNDO;
            p_curr *= DIAG_RESCALE_UNDO;
            rescale_exp -= 1;
        }
    }
    (p_curr, rescale_exp)
}

#[verified_engine::verified]
fn legendre_p_associated_nonneg_low(l: u64, m: u64, x: f64) -> f64 {
    let mut p_mm = 1.0;
    if m > 0 {
        let somx2 = ((1.0 - x) * (1.0 + x)).max(0.0).sqrt();
        let mut fact = 1.0;
        for _ in 1..=m {
            p_mm *= -fact * somx2;
            fact += 2.0;
        }
    }
    if l == m {
        return p_mm;
    }
    let p_m1m = x * (2.0 * m as f64 + 1.0) * p_mm;
    if l == m + 1 {
        return p_m1m;
    }
    let mut p_prev = p_mm;
    let mut p_curr = p_m1m;
    let m_f = m as f64;
    for ll in (m + 2)..=l {
        let ll_f = ll as f64;
        let p_next = (x * (2.0 * ll_f - 1.0) * p_curr - (ll_f + m_f - 1.0) * p_prev) / (ll_f - m_f);
        p_prev = p_curr;
        p_curr = p_next;
    }
    p_curr
}

/// Associated Legendre Polynomial $P_\ell^m(x)$ for $-\ell \le m \le \ell$.
///
/// Uses normalized $\bar{P}_\ell^{|m|}(x)$ upward recurrence with `ln_gamma` scale factors
/// and two-step subnormal exponentiation for negative $m$ and high orders ($\ell > 140$).
#[verified_engine::verified]
pub fn legendre_p_associated(l: u64, m: i64, x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let abs_m = m.unsigned_abs();
    if abs_m > l {
        return 0.0;
    }
    let xc = x.clamp(-1.0, 1.0);
    if m >= 0 && l <= 140 {
        return legendre_p_associated_nonneg_low(l, abs_m, xc);
    }
    let (scaled_p_bar, rescale_exp) = normalized_associated_legendre_scaled(l, abs_m, xc);
    if scaled_p_bar == 0.0 {
        return 0.0;
    }
    let ln_fact_diff = ln_gamma((l + abs_m + 1) as f64) - ln_gamma((l - abs_m + 1) as f64);
    let ln_norm = (4.0 * PI / (2.0 * l as f64 + 1.0)).ln();
    let ln_scale = if m >= 0 {
        0.5 * (ln_norm + ln_fact_diff)
    } else {
        0.5 * (ln_norm - ln_fact_diff)
    };
    let cs_phase = if m >= 0 && abs_m % 2 == 1 { -1.0 } else { 1.0 };
    let sign = if scaled_p_bar < 0.0 {
        -cs_phase
    } else {
        cs_phase
    };
    let total_log = scaled_p_bar.abs().ln() - (rescale_exp as f64) * 250.0 * LN_10 + ln_scale;
    exp_subnormal_signed(sign, total_log)
}

/// Real orthonormal tesseral spherical harmonic $Y_{\ell m}(\theta, \phi)$ evaluated at `cos_theta` and `phi`.
///
/// Orthonormal on $S^2$: $\int_0^{2\pi}\int_{-1}^1 Y_{\ell m} Y_{\ell' m'} \, d(\cos\theta)\, d\phi = \delta_{\ell\ell'}\delta_{mm'}$.
#[verified_engine::verified]
pub fn real_spherical_harmonic(l: u64, m: i64, cos_theta: f64, phi: f64) -> f64 {
    let abs_m = m.unsigned_abs();
    if abs_m > l || !cos_theta.is_finite() || !phi.is_finite() {
        return 0.0;
    }
    let xc = cos_theta.clamp(-1.0, 1.0);
    let (p_bar, rescale_exp) = normalized_associated_legendre_scaled(l, abs_m, xc);
    if p_bar == 0.0 || rescale_exp >= 3 {
        return 0.0;
    }
    let mut val = if m == 0 {
        p_bar
    } else {
        let angular = if m > 0 {
            (abs_m as f64 * phi).cos()
        } else {
            (abs_m as f64 * phi).sin()
        };
        SQRT_2 * p_bar * angular
    };
    for _ in 0..rescale_exp {
        val *= DIAG_RESCALE_UNDO;
    }
    val
}

/// Checks orthogonality of Legendre polynomials on [-1, 1].
/// $\int_{-1}^1 P_\ell(x) P_k(x) dx = \frac{2}{2\ell+1} \delta_{\ell k}$
#[verified_engine::verified]
pub fn check_orthogonality_legendre(l: u64, k: u64) -> f64 {
    let steps = 1000;
    let h = 2.0 / steps as f64; // Range is 2 (-1 to 1)
    let mut sum = 0.0;

    let integrand = |x: f64| legendre_p(l, x) * legendre_p(k, x);

    for i in 0..steps {
        let x = -1.0 + i as f64 * h;
        let x_next = -1.0 + (i + 1) as f64 * h;
        sum += 0.5 * (integrand(x) + integrand(x_next)) * h;
    }
    sum
}
