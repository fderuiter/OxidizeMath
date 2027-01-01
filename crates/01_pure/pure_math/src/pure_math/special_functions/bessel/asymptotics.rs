// [cite:attention_is_all_you_need_rust]
//! Large-order Debye and uniform Airy asymptotic expansions for $J_\nu(x)$ and $Y_\nu(x)$
//! when $\nu > x > 0$ and the recurrence step count exceeds the $O(1)$ cap.

use std::f64::consts::PI;

const AIRY_C1: f64 = 0.355_028_053_887_817_2;
const AIRY_C2: f64 = 0.258_819_403_792_806_8;
const SQRT_3: f64 = 1.732_050_807_568_877_2;
const DEBYE_UNDERFLOW_EXPONENT: f64 = -746.0;
const DEBYE_AIRY_SWITCH_EXPONENT: f64 = -50.0;

/// Computes $(\alpha, \tanh\alpha, \alpha - \tanh\alpha)$ for $\nu > x > 0$ without cancellation.
/// Returns `None` if $\nu / x$ overflows `f64`, implying exponent $-\infty$.
#[verified_engine::verified]
fn debye_angle_and_diff(nu: f64, x: f64) -> Option<(f64, f64, f64)> {
    let half_ratio = (nu - x) / (2.0 * x);
    if !half_ratio.is_finite() {
        return None;
    }
    let alpha = 2.0 * half_ratio.sqrt().asinh();
    let delta = (nu - x) / nu;
    let tanh_a = (delta * (2.0 - delta)).sqrt();
    let diff = if alpha < 0.15 {
        let a2 = alpha * alpha;
        alpha
            * a2
            * (1.0 / 3.0
                - a2 * (2.0 / 15.0
                    - a2 * (17.0 / 315.0
                        - a2 * (62.0 / 2835.0
                            - a2 * (1382.0 / 155_925.0 - a2 * (21_844.0 / 6_081_075.0))))))
    } else {
        alpha - tanh_a
    };
    Some((alpha, tanh_a, diff))
}

/// Evaluates Airy $(\operatorname{Ai}(t), \operatorname{Ai}'(t), \operatorname{Bi}(t), \operatorname{Bi}'(t))$
/// via Maclaurin series (DLMF 9.4.1–9.4.4) for $t \ge 0$.
#[verified_engine::verified]
fn airy_maclaurin(t: f64) -> (f64, f64, f64, f64) {
    let t3 = t * t * t;
    let mut f = 1.0;
    let mut fp = 0.0;
    let mut g = t;
    let mut gp = 1.0;
    let mut f_term = 1.0;
    let mut g_term = t;
    for k in 1..=100_usize {
        let k3 = (3 * k) as f64;
        f_term *= t3 / ((k3 - 1.0) * k3);
        let fp_term = if t > 0.0 { f_term * k3 / t } else { 0.0 };
        g_term *= t3 / (k3 * (k3 + 1.0));
        let gp_term = if t > 0.0 {
            g_term * (k3 + 1.0) / t
        } else {
            0.0
        };
        f += f_term;
        fp += fp_term;
        g += g_term;
        gp += gp_term;
        if f_term.abs() + g_term.abs() < 1e-17 * (f.abs() + g.abs()) {
            break;
        }
    }
    let ai = AIRY_C1 * f - AIRY_C2 * g;
    let aip = AIRY_C1 * fp - AIRY_C2 * gp;
    let bi = SQRT_3 * (AIRY_C1 * f + AIRY_C2 * g);
    let bip = SQRT_3 * (AIRY_C1 * fp + AIRY_C2 * gp);
    (ai, aip, bi, bip)
}

/// Evaluates $(\operatorname{Ai}(t), \operatorname{Ai}'(t))$ for $t \ge 1.5$ via the
/// double-exponentially decaying Laplace integral (zero cancellation).
#[verified_engine::verified]
fn airy_laplace_ai(t: f64) -> (f64, f64) {
    let xi = (2.0 / 3.0) * t * t.sqrt();
    let h = 0.2 / xi.sqrt().max(1.0);
    let mut s1 = 0.5;
    let mut s2 = 0.5;
    for k in 1..=80_usize {
        let u = (k as f64) * h;
        let sh = (0.5 * u).sinh();
        let arg = -2.0 * xi * sh * sh;
        if arg < -42.0 {
            break;
        }
        let w = arg.exp();
        s1 += w * (u / 3.0).cosh();
        s2 += w * (2.0 * u / 3.0).cosh();
    }
    let pref = h * (-xi).exp() / (PI * SQRT_3);
    (pref * t.sqrt() * s1, -pref * t * s2)
}

/// Evaluates Olver's uniform Airy transition expansion (DLMF 10.20.4–10.20.5) for $\nu > x > 0$.
#[verified_engine::verified]
fn uniform_airy_jy(nu: f64, alpha: f64, tanh_a: f64, diff: f64) -> (f64, f64) {
    let abs_e = nu * diff;
    let t = (1.5 * abs_e).powf(2.0 / 3.0);
    let zeta = (1.5 * diff).powf(2.0 / 3.0);
    let (ai_m, aip_m, bi, bip) = airy_maclaurin(t);
    let (ai, aip) = if t < 1.5 {
        (ai_m, aip_m)
    } else {
        airy_laplace_ai(t)
    };
    let pref = (4.0 * zeta / (tanh_a * tanh_a)).powf(0.25);
    let b0 = if alpha < 0.05 {
        2.0_f64.cbrt() / 70.0
    } else {
        let p = 1.0 / tanh_a;
        -5.0 / (48.0 * zeta * zeta) + (5.0 * p * p * p - 3.0 * p) / (24.0 * zeta.sqrt())
    };
    let nu_m13 = nu.cbrt().recip();
    let nu_m53 = nu_m13 / (nu * nu.cbrt());
    let j_val = pref * (ai * nu_m13 + aip * b0 * nu_m53);
    let y_val = -pref * (bi * nu_m13 + bip * b0 * nu_m53);
    (j_val, y_val)
}

/// Evaluates Debye's asymptotic expansion (DLMF 10.19.3–10.19.4) using $U_0 \dots U_4$,
/// factored in $s = p / \nu$ and $r = p^3 / \nu$ to prevent intermediate overflow.
#[verified_engine::verified]
fn debye_asymptotic_jy(nu: f64, tanh_a: f64, exponent: f64) -> (f64, f64) {
    let p = 1.0 / tanh_a;
    let s = p / nu;
    let r = (s * p) * p;
    let s2 = s * s;
    let r2 = r * r;

    let t1 = (1.0 / 8.0) * s - (5.0 / 24.0) * r;
    let t2 = (9.0 / 128.0) * s2 - (77.0 / 192.0) * s * r + (385.0 / 1152.0) * r2;
    let t3 = (75.0 / 1024.0) * s2 * s - (4563.0 / 5120.0) * s2 * r + (17_017.0 / 9216.0) * s * r2
        - (85_085.0 / 82_944.0) * r2 * r;
    let t4 = (3675.0 / 32_768.0) * s2 * s2 - (96_833.0 / 40_960.0) * s2 * s * r
        + (144_001.0 / 16_384.0) * s2 * r2
        - (7_436_429.0 / 663_552.0) * s * r2 * r
        + (37_182_145.0 / 7_962_624.0) * r2 * r2;

    let sum_j = 1.0 + t1 + t2 + t3 + t4;
    let sum_y = 1.0 - t1 + t2 - t3 + t4;
    let root_nu_t = nu.sqrt() * tanh_a.sqrt();
    let j_val = (exponent.exp() / ((2.0 * PI).sqrt() * root_nu_t)) * sum_j;
    let y_val = -((2.0 / PI).sqrt() / root_nu_t) * (-exponent).exp() * sum_y;
    (j_val, y_val)
}

/// Evaluates $(J_\nu(x), Y_\nu(x))$ in $O(1)$ time for large-order $\nu > x > 0$
/// when `nl` exceeds the recurrence step cap.
#[verified_engine::verified]
pub(super) fn bessel_jy_large_order(nu: f64, x: f64) -> (f64, f64) {
    let Some((alpha, tanh_a, diff)) = debye_angle_and_diff(nu, x) else {
        return (0.0, f64::NEG_INFINITY);
    };
    let exponent = -nu * diff;
    if !exponent.is_finite() || exponent < DEBYE_UNDERFLOW_EXPONENT {
        return (0.0, f64::NEG_INFINITY);
    }
    if exponent <= DEBYE_AIRY_SWITCH_EXPONENT {
        debye_asymptotic_jy(nu, tanh_a, exponent)
    } else {
        uniform_airy_jy(nu, alpha, tanh_a, diff)
    }
}
