// [cite:math_commons]
//! Precomputed high-precision abscissae and quadrature weights on $[-1, 1]$ for
//! Gauss-Kronrod $G_7\text{-}K_{15}$ and nested Clenshaw-Curtis $N = 8 / N = 16$ rules.
#![allow(clippy::excessive_precision)]

use math_scalars::RealField;

/// Non-negative abscissae $0 = x_0 < x_1 < \dots < x_7 < 1$ of the 15-point Gauss-Kronrod rule.
///
/// Even indices ($j \in \{0, 2, 4, 6\}$) coincide with the 7-point Gauss-Legendre nodes.
pub(super) const GK15_NODES: [f64; 8] = [
    0.0000000000000000000000,
    0.2077849550078984676007,
    0.4058451513773971669066,
    0.5860872354676911302941,
    0.7415311855993944398639,
    0.8648644233597690727897,
    0.9491079123427585245262,
    0.9914553711208126392069,
];

/// Weights $w^K_0, \dots, w^K_7$ of the 15-point Kronrod rule corresponding to [`GK15_NODES`].
pub(super) const GK15_KRONROD_WEIGHTS: [f64; 8] = [
    0.2094821410847278280130,
    0.2044329400752988924142,
    0.1903505780647854099133,
    0.1690047266392679028266,
    0.1406532597155259187452,
    0.1047900103222501838399,
    0.0630920926299785532907,
    0.0229353220105292249637,
];

/// Embedded 7-point Gauss-Legendre weights at even node indices $j \in \{0, 2, 4, 6\}$.
pub(super) const GK15_GAUSS_WEIGHTS: [f64; 4] = [
    0.4179591836734693877551,
    0.3818300505051189449504,
    0.2797053914892766679015,
    0.1294849661688696932706,
];

/// Non-negative Chebyshev extrema $x_j = \cos(j \pi / 16)$ for $j = 0, \dots, 8$ ($x_0 = 1, x_8 = 0$).
///
/// Even indices $x_{2m} = \cos(m \pi / 8)$ coincide with the 9-point ($N = 8$) Clenshaw-Curtis grid.
pub(super) const CC16_NODES: [f64; 9] = [
    1.0000000000000000000000,
    0.9807852804032304491262,
    0.9238795325112867561282,
    0.8314696123025452370788,
    core::f64::consts::FRAC_1_SQRT_2,
    0.5555702330196022247428,
    0.3826834323650897717285,
    0.1950903220161282678483,
    0.0000000000000000000000,
];

/// Symmetric weights $w^{(16)}_0, \dots, w^{(16)}_8$ for the 17-point ($N = 16$) Clenshaw-Curtis rule.
pub(super) const CC16_WEIGHTS: [f64; 9] = [
    0.0039215686274509803922,
    0.0373687028372056103209,
    0.0754823315431518344134,
    0.1089055525818909304437,
    0.1389564683682330741154,
    0.1631726642817033025619,
    0.1814737842364933569965,
    0.1925138646129256468696,
    0.1964101258218905277729,
];

/// Symmetric weights $w^{(8)}_0, \dots, w^{(8)}_4$ for the embedded 9-point ($N = 8$) Clenshaw-Curtis rule.
pub(super) const CC8_WEIGHTS: [f64; 5] = [
    0.0158730158730158730159,
    0.1462186492160181550119,
    0.2793650793650793650794,
    0.3617178587204897814960,
    0.3936507936507936507937,
];

/// Evaluates a single $G_7\text{-}K_{15}$ panel on $[a, b]$ ($a \le b$), returning `(integral, error_estimate)`.
#[verified_engine::verified]
pub(super) fn eval_gk15_panel<T: RealField, F: FnMut(T) -> T>(a: T, b: T, f: &mut F) -> (T, T) {
    debug_assert!(a <= b);
    let mid = T::HALF * (a + b);
    let half = T::HALF * (b - a);
    let f0 = f(mid);
    let mut kronrod_sum = T::from_f64(GK15_KRONROD_WEIGHTS[0]) * f0;
    let mut gauss_sum = T::from_f64(GK15_GAUSS_WEIGHTS[0]) * f0;
    let mut l1_sum = T::from_f64(GK15_KRONROD_WEIGHTS[0]) * f0.abs();

    for j in 1..8 {
        let dx = half * T::from_f64(GK15_NODES[j]);
        let fm = f(mid - dx);
        let fp = f(mid + dx);
        let pair = fm + fp;
        let wk = T::from_f64(GK15_KRONROD_WEIGHTS[j]);
        kronrod_sum += wk * pair;
        l1_sum += wk * (fm.abs() + fp.abs());
        if j % 2 == 0 {
            gauss_sum += T::from_f64(GK15_GAUSS_WEIGHTS[j / 2]) * pair;
        }
    }

    let i_k = half * kronrod_sum;
    let i_g = half * gauss_sum;
    let raw_diff = (i_k - i_g).abs();
    // QUADPACK rescaled error bound with direct raw_diff floor for smooth panels.
    let l1_area = half.abs() * l1_sum;
    let err = raw_diff.max(T::EPSILON * l1_area);
    (i_k, err)
}

/// Evaluates a single nested $N = 8 / N = 16$ Clenshaw-Curtis panel on $[a, b]$ ($a \le b$).
#[verified_engine::verified]
pub(super) fn eval_cc16_panel<T: RealField, F: FnMut(T) -> T>(a: T, b: T, f: &mut F) -> (T, T) {
    debug_assert!(a <= b);
    let mid = T::HALF * (a + b);
    let half = T::HALF * (b - a);
    let f_center = f(mid);
    let mut sum16 = T::from_f64(CC16_WEIGHTS[8]) * f_center;
    let mut sum8 = T::from_f64(CC8_WEIGHTS[4]) * f_center;
    let mut l1_sum = T::from_f64(CC16_WEIGHTS[8]) * f_center.abs();

    for j in 0..8 {
        let dx = half * T::from_f64(CC16_NODES[j]);
        let (x_lo, x_hi) = if j == 0 { (a, b) } else { (mid - dx, mid + dx) };
        let fm = f(x_lo);
        let fp = f(x_hi);
        let pair = fm + fp;
        let w16 = T::from_f64(CC16_WEIGHTS[j]);
        sum16 += w16 * pair;
        l1_sum += w16 * (fm.abs() + fp.abs());
        if j % 2 == 0 {
            sum8 += T::from_f64(CC8_WEIGHTS[j / 2]) * pair;
        }
    }

    let i16 = half * sum16;
    let i8 = half * sum8;
    let raw_diff = (i16 - i8).abs();
    let l1_area = half.abs() * l1_sum;
    let err = raw_diff.max(T::EPSILON * l1_area);
    (i16, err)
}
