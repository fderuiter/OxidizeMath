//! Stack-resident adaptive composite Gauss-Kronrod (G7-K15) quadrature for
//! Gaussian wavepacket transmission expectations.

// [cite:quantum_mechanics]

use std::f64::consts::FRAC_2_SQRT_PI;

pub(super) const INV_SQRT_PI: f64 = 0.5 * FRAC_2_SQRT_PI;
const GAUSS_INTEGRATION_HALF_WIDTH: f64 = 6.0;
const GK_STACK_CAP: usize = 64;
const GK_MAX_DEPTH: u8 = 18;
const GK_ABS_TOL: f64 = 1.0e-8;

/// Positive half-nodes and weights `(x_i, w_k, w_g)` for 15-point Gauss-Kronrod (G7-K15) on `[-1, 1]`.
const GK15_CENTER_WK: f64 = 0.209_482_141_084_727_82;
const GK15_CENTER_WG: f64 = 0.417_959_183_673_469_4;
const GK15_PAIRS: [(f64, f64, f64); 7] = [
    (0.207_784_955_007_898_47, 0.204_432_940_075_298_9, 0.0),
    (
        0.405_845_151_377_397_2,
        0.190_350_578_064_785_4,
        0.381_830_050_505_118_9,
    ),
    (0.586_087_235_467_691_1, 0.169_004_726_639_267_9, 0.0),
    (
        0.741_531_185_599_394_4,
        0.140_653_259_715_525_92,
        0.279_705_391_489_276_67,
    ),
    (0.864_864_423_359_769_1, 0.104_790_010_322_250_18, 0.0),
    (
        0.949_107_912_342_758_5,
        0.063_092_092_629_978_55,
        0.129_484_966_168_869_7,
    ),
    (0.991_455_371_120_812_6, 0.022_935_322_010_529_224, 0.0),
];

#[inline]
#[verified_engine::verified]
fn eval_gaussian_weighted_t<F: Fn(f64) -> f64>(
    u: f64,
    k0: f64,
    inv_sigma: f64,
    stationary_t: &F,
) -> f64 {
    let k_sample = k0 + u * inv_sigma;
    if k_sample <= 0.0 {
        return 0.0;
    }
    let tk = stationary_t(k_sample);
    if tk.is_finite() {
        (-u * u).exp() * tk.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[verified_engine::verified]
fn gk15_panel<F: Fn(f64) -> f64>(
    a: f64,
    b: f64,
    k0: f64,
    inv_sigma: f64,
    stationary_t: &F,
) -> (f64, f64) {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let f_mid = eval_gaussian_weighted_t(mid, k0, inv_sigma, stationary_t);
    let mut sum_k = GK15_CENTER_WK * f_mid;
    let mut sum_g = GK15_CENTER_WG * f_mid;
    for &(xi, wk, wg) in &GK15_PAIRS {
        let offset = half * xi;
        let f_sum = eval_gaussian_weighted_t(mid - offset, k0, inv_sigma, stationary_t)
            + eval_gaussian_weighted_t(mid + offset, k0, inv_sigma, stationary_t);
        sum_k += wk * f_sum;
        if wg != 0.0 {
            sum_g += wg * f_sum;
        }
    }
    let est_k = half * sum_k;
    let est_g = half * sum_g;
    (est_k, (est_k - est_g).abs())
}

#[must_use]
#[verified_engine::verified]
pub(super) fn wavepacket_transmission_gk15<F>(k0: f64, sigma: f64, stationary_t: F) -> f64
where
    F: Fn(f64) -> f64,
{
    if !k0.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return 0.0;
    }
    let u_max = GAUSS_INTEGRATION_HALF_WIDTH;
    let u_min = (-GAUSS_INTEGRATION_HALF_WIDTH).max(-k0 * sigma);
    if u_min >= u_max {
        return 0.0;
    }
    let inv_sigma = 1.0 / sigma;
    let mut stack = [(0.0_f64, 0.0_f64, 0_u8); GK_STACK_CAP];
    let mut sp = 0_usize;
    if u_min < 0.0 && 0.0 < u_max {
        stack[sp] = (u_min, 0.0, 0);
        sp += 1;
        stack[sp] = (0.0, u_max, 0);
        sp += 1;
    } else {
        stack[sp] = (u_min, u_max, 0);
        sp += 1;
    }
    let mut accum = 0.0;
    while sp > 0 {
        sp -= 1;
        let (a, b, depth) = stack[sp];
        let (val, err) = gk15_panel(a, b, k0, inv_sigma, &stationary_t);
        let panel_tol = GK_ABS_TOL * ((b - a) / (u_max - u_min)).max(1.0e-3);
        if err <= panel_tol || depth >= GK_MAX_DEPTH || sp + 2 > GK_STACK_CAP {
            accum += val;
        } else {
            let mid = 0.5 * (a + b);
            stack[sp] = (a, mid, depth + 1);
            sp += 1;
            stack[sp] = (mid, b, depth + 1);
            sp += 1;
        }
    }
    (accum * INV_SQRT_PI).clamp(0.0, 1.0)
}
