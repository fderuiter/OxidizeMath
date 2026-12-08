//! Stack-only cylindrical Bessel $J_m(z)$ evaluators, zero tables, and drumhead antinode snapping.

// [cite:advanced_linear_algebra]

use std::f64::consts::PI;

use super::{Eigenmode2D, PinConstraint2D};

/// Maximum Bessel order $m$ in [`BESSEL_JN_ZEROS`].
pub(super) const MAX_BESSEL_ORDER: usize = 5;
/// Number of radial zeros $n$ tabulated per Bessel order in [`BESSEL_JN_ZEROS`].
pub(super) const MAX_BESSEL_RADIAL: usize = 4;

/// Tabulated roots $\alpha_{m, n}$ of $J_m(\alpha_{m, n}) = 0$ for $m \in 0..=5$, $n \in 1..=4$.
pub const BESSEL_JN_ZEROS: [[f64; MAX_BESSEL_RADIAL]; MAX_BESSEL_ORDER + 1] = [
    [
        2.404_825_557_695_773,
        5.520_078_110_286_311,
        8.653_727_912_911_012,
        11.791_534_439_014_282,
    ],
    [
        3.831_705_970_207_512_5,
        7.015_586_669_815_619,
        10.173_468_135_062_722,
        13.323_691_936_314_223,
    ],
    [
        5.135_622_301_840_683,
        8.417_244_140_399_864,
        11.619_841_172_149_059,
        14.795_951_782_351_262,
    ],
    [
        6.380_161_895_923_983,
        9.761_023_129_981_67,
        13.015_200_721_698_434,
        16.223_466_160_318_77,
    ],
    [
        7.588_342_434_503_804,
        11.064_709_488_501_185,
        14.372_536_671_617_59,
        17.615_966_049_804_832,
    ],
    [
        8.771_483_815_959_954,
        12.338_604_197_466_944,
        15.700_174_079_711_67,
        18.980_133_875_179_92,
    ],
];

/// First positive peak argument $j'_{m, 1}$ maximizing $|J_m(z)|$ for $m \in 0..=5$.
pub(super) const BESSEL_FIRST_PEAK: [f64; MAX_BESSEL_ORDER + 1] = [
    0.0,
    1.841_183_781_340_659_3,
    3.054_236_928_227_140_4,
    4.201_188_941_210_528,
    5.317_553_126_083_994,
    6.415_616_375_700_241,
];

/// Extended tabulated roots $\alpha_{m, n}$ of $J_m(\alpha_{m, n}) = 0$ for $m \in 0..=5$, $n \in 5..=6$.
const BESSEL_JN_ZEROS_EXTENDED: [[f64; 2]; MAX_BESSEL_ORDER + 1] = [
    [14.930_917_708_487_787, 18.071_063_967_910_924],
    [16.470_630_050_877_634, 19.615_858_510_468_243],
    [17.959_819_494_987_826, 21.116_997_053_021_845],
    [19.409_415_226_435_014, 22.582_729_593_104_445],
    [20.826_932_956_962_39, 24.019_019_524_771_11],
    [22.217_799_896_561_275, 25.430_340_702_234_64],
];

/// Returns the $n$-th positive root $\alpha_{m, n}$ ($n \ge 1$) of $J_m(z) = 0$.
#[must_use]
#[verified_engine::verified]
pub fn bessel_jn_zero(order_m: usize, radial_n: usize) -> f64 {
    let n_idx = radial_n.max(1);
    if order_m <= MAX_BESSEL_ORDER && n_idx <= MAX_BESSEL_RADIAL {
        return BESSEL_JN_ZEROS[order_m][n_idx - 1];
    }
    if order_m <= MAX_BESSEL_ORDER && n_idx <= MAX_BESSEL_RADIAL + 2 {
        return BESSEL_JN_ZEROS_EXTENDED[order_m][n_idx - MAX_BESSEL_RADIAL - 1];
    }
    let m_f = order_m as f64;
    let beta = ((n_idx as f64) + 0.5 * m_f - 0.25) * PI;
    let mu = 4.0 * m_f * m_f;
    beta - (mu - 1.0) / (8.0 * beta)
}

/// Evaluates the cylindrical Bessel function $J_m(z)$ ($m \ge 0$) on the stack with zero allocations.
#[must_use]
#[verified_engine::verified]
pub fn bessel_jn(order_m: usize, z: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    let x = z.abs();
    let sign = if z < 0.0 && !order_m.is_multiple_of(2) {
        -1.0
    } else {
        1.0
    };
    if x == 0.0 {
        return if order_m == 0 { 1.0 } else { 0.0 };
    }
    let nu = order_m as f64;
    if x >= 25.0 && x > 0.65 * nu * nu + 22.0 {
        let (j_val, _) =
            crate::pure_math::special_functions::bessel::bessel_hankel_asymptotic(nu, x);
        return sign * j_val;
    }
    let half = 0.5 * x;
    if x <= 2.0 || half * half <= 0.25 * nu {
        return sign * bessel_jn_series(order_m, half);
    }
    sign * bessel_jn_miller(order_m, x)
}

#[verified_engine::verified]
fn bessel_jn_series(order_m: usize, half: f64) -> f64 {
    use math_scalars::{CompensatedSum, RealField};
    let mut mant = 1.0_f64;
    let mut exp2 = 0_i32;
    for idx in 1..=order_m {
        mant *= half / (idx as f64);
        if mant == 0.0 {
            return 0.0;
        }
        let e = mant.ilogb_exp();
        if e.abs() > 256 {
            mant = mant.ldexp(-e);
            exp2 += e;
        }
    }
    let lead = mant.ldexp(exp2);
    if lead == 0.0 {
        return 0.0;
    }
    let mut term = lead;
    let mut sum = CompensatedSum::with_initial(term);
    let neg_half_sq = -(half * half);
    for k in 1..=64_usize {
        term *= neg_half_sq / ((k as f64) * ((order_m + k) as f64));
        sum.push(term);
        if term.abs() <= 0.5 * f64::EPSILON * sum.total().abs() {
            break;
        }
    }
    sum.total()
}

#[verified_engine::verified]
fn bessel_jn_miller(order_m: usize, x: f64) -> f64 {
    use math_scalars::{CompensatedSum, RealField};
    let base = order_m.max(x as usize);
    let pad = ((48.0 * (base.max(1) as f64)).sqrt() as usize) + 32;
    let start = (base + pad) & !1;
    let two_over_x = 2.0 / x;
    let rescale = 1.0_f64.ldexp(-256);
    let limit = 1.0_f64.ldexp(256);

    let mut j_next = 0.0_f64;
    let mut j_curr = 1.0_f64;
    let mut target = 0.0_f64;
    let mut even_sum = CompensatedSum::<f64>::new();

    for k in (1..=start).rev() {
        if k == order_m {
            target = j_curr;
        }
        if k.is_multiple_of(2) {
            even_sum.push(2.0 * j_curr);
        }
        let j_prev = (k as f64) * two_over_x * j_curr - j_next;
        j_next = j_curr;
        j_curr = j_prev;
        if j_curr.abs() > limit {
            j_curr *= rescale;
            j_next *= rescale;
            target *= rescale;
            even_sum.scale(rescale);
        }
    }
    if order_m == 0 {
        target = j_curr;
    }
    even_sum.push(j_curr);
    let norm = even_sum.total();
    if norm == 0.0 || !norm.is_finite() {
        0.0
    } else {
        target / norm
    }
}

#[verified_engine::verified]
pub(super) fn snap_bessel_antinode(
    mode: &Eigenmode2D,
    x_norm: f64,
    y_norm: f64,
    pins: PinConstraint2D,
    drumhead_radius: f64,
) -> (f64, f64) {
    let r_lim = drumhead_radius.clamp(0.05, 0.49);
    let alpha = bessel_jn_zero(mode.m, mode.n.max(1));
    let r_peak = if mode.m == 0 && pins != PinConstraint2D::CenterPin {
        if mode.n <= 1 {
            0.0
        } else {
            r_lim * (3.831_705_970_207_512_5 / alpha)
        }
    } else {
        let z_peak = BESSEL_FIRST_PEAK[mode.m.clamp(1, MAX_BESSEL_ORDER)];
        (r_lim * (z_peak / alpha)).min(0.88 * r_lim)
    };
    if r_peak <= 1.0e-6 {
        return (0.5, 0.5);
    }
    if mode.m == 0 {
        let dx = x_norm - 0.5;
        let dy = y_norm - 0.5;
        let theta = if dx * dx + dy * dy > 1.0e-8 {
            dy.atan2(dx)
        } else {
            0.0
        };
        return (0.5 + r_peak * theta.cos(), 0.5 + r_peak * theta.sin());
    }
    let lobes = 2 * mode.m;
    let mut best_pt = (0.5 + r_peak, 0.5);
    let mut best_dist = f64::INFINITY;
    for lobe in 0..lobes {
        let theta = (lobe as f64) * PI / (mode.m as f64);
        let cx = 0.5 + r_peak * theta.cos();
        let cy = 0.5 + r_peak * theta.sin();
        let dist = (cx - x_norm) * (cx - x_norm) + (cy - y_norm) * (cy - y_norm);
        if dist < best_dist {
            best_dist = dist;
            best_pt = (cx, cy);
        }
    }
    best_pt
}

#[verified_engine::verified]
pub(super) fn insert_sorted_mode(
    out: &mut [Eigenmode2D],
    count: &mut usize,
    candidate: Eigenmode2D,
) {
    if !candidate.frequency_hz.is_finite() || candidate.frequency_hz <= 1.0e-5 || out.is_empty() {
        return;
    }
    for existing in out.iter().take(*count) {
        if (existing.frequency_hz - candidate.frequency_hz).abs() < 1.0e-5
            && existing.kind == candidate.kind
        {
            return;
        }
    }
    let cap = out.len();
    let mut pos = *count;
    while pos > 0 && out[pos - 1].frequency_hz > candidate.frequency_hz {
        pos -= 1;
    }
    if *count < cap {
        let mut idx = *count;
        while idx > pos {
            out[idx] = out[idx - 1];
            idx -= 1;
        }
        out[pos] = candidate;
        *count += 1;
    } else if pos < cap {
        let mut idx = cap - 1;
        while idx > pos {
            out[idx] = out[idx - 1];
            idx -= 1;
        }
        out[pos] = candidate;
    }
}

#[verified_engine::verified]
pub(super) fn mode_survives_pins(
    mode: &Eigenmode2D,
    pins: PinConstraint2D,
    drumhead_radius: f64,
    tol: f64,
) -> bool {
    match pins {
        PinConstraint2D::None => true,
        PinConstraint2D::CenterPin => match mode.kind {
            super::PlateEigenmodeKind::SquareNeumannCosine
            | super::PlateEigenmodeKind::SquareChladniSymmetric => {
                !mode.m.is_multiple_of(2) && !mode.n.is_multiple_of(2)
            }
            super::PlateEigenmodeKind::SquareChladniAntisymmetric => {
                (!mode.m.is_multiple_of(2) && !mode.n.is_multiple_of(2))
                    || (mode.m.is_multiple_of(2) && mode.n.is_multiple_of(2))
            }
            super::PlateEigenmodeKind::SquareDirichletSine
            | super::PlateEigenmodeKind::SquareClampedBeam => {
                mode.m.is_multiple_of(2) && mode.n.is_multiple_of(2)
            }
            super::PlateEigenmodeKind::CircularBesselDrumhead => mode.m >= 1,
        },
        PinConstraint2D::QuadSymmetry => {
            super::evaluate_eigenmode_amplitude(mode, 0.25, 0.25, drumhead_radius).abs() <= tol
        }
        PinConstraint2D::EdgeMidpoints => {
            let ex = super::evaluate_eigenmode_amplitude(mode, 0.5, 0.04, drumhead_radius).abs();
            let ey = super::evaluate_eigenmode_amplitude(mode, 0.04, 0.5, drumhead_radius).abs();
            ex.max(ey) <= tol
        }
    }
}

#[verified_engine::verified]
pub(super) fn distance_to_nearest_pin(x: f64, y: f64, pins: PinConstraint2D) -> f64 {
    match pins {
        PinConstraint2D::None => 1.0,
        PinConstraint2D::CenterPin => ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5)).sqrt(),
        PinConstraint2D::QuadSymmetry => {
            let mut best = 1.0_f64;
            for &(px, py) in &[(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                best = best.min(((x - px) * (x - px) + (y - py) * (y - py)).sqrt());
            }
            best
        }
        PinConstraint2D::EdgeMidpoints => {
            let mut best = 1.0_f64;
            for &(px, py) in &[(0.5, 0.04), (0.5, 0.96), (0.04, 0.5), (0.96, 0.5)] {
                best = best.min(((x - px) * (x - px) + (y - py) * (y - py)).sqrt());
            }
            best
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_jn_zero_5_5_matches_dlmf_reference() {
        let z55 = bessel_jn_zero(5, 5);
        assert!(
            (z55 - 22.217_799_896_6).abs() < 1.0e-9,
            "expected j_{{5,5}} ≈ 22.2177998966, got {z55}"
        );
        assert!(bessel_jn(5, z55).abs() < 1.0e-9);
    }
}
