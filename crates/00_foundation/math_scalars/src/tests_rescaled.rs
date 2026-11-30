// [cite:math_scalars]
//! Zero-allocation parity tests for rescaled real, complex, and dual scalar kernels.

use crate::tests::splitmix64_next;
use crate::{Complex32, Complex64, ComplexField, Dual, Field, RealField, hypot_f32, hypot_f64};
use verified_engine::engine::VerifiedEngine;

#[test]
fn hypot_f64_achieves_zero_ulp_parity_across_50k_subnormal_pairs() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        assert_eq!(hypot_f64(f64::INFINITY, f64::NAN), f64::INFINITY);
        assert_eq!(hypot_f64(f64::NAN, f64::NEG_INFINITY), f64::INFINITY);
        assert_eq!(hypot_f32(f32::INFINITY, f32::NAN), f32::INFINITY);
        assert_eq!(hypot_f32(f32::NAN, f32::NEG_INFINITY), f32::INFINITY);

        // Subnormal-to-normal carry into biased exponent 1 (`>= f64::MIN_POSITIVE`).
        let max_sub = f64::from_bits((1_u64 << 52) - 1);
        let carried = hypot_f64(max_sub, max_sub);
        assert!(carried.is_normal() && carried >= f64::MIN_POSITIVE);
        let s3 = f64::from_bits(3_u64 << 50);
        let s4 = f64::from_bits(4_u64 << 50);
        assert_eq!(
            hypot_f64(s3, s4).to_bits(),
            (1.25 * f64::MIN_POSITIVE).to_bits()
        );

        let mut seed = 0x243F_6A88_85A3_08D3_u64;
        for _ in 0..50_000 {
            let mx = splitmix64_next(&mut seed) & ((1_u64 << 52) - 1);
            let my = splitmix64_next(&mut seed) & ((1_u64 << 52) - 1);
            let x = if (mx & 1) == 0 {
                f64::from_bits(mx)
            } else {
                -f64::from_bits(mx)
            };
            let y = if (my & 2) == 0 {
                f64::from_bits(my)
            } else {
                -f64::from_bits(my)
            };
            let got = hypot_f64(x, y);
            // Reference via exact normal rescaling by 2^1074 (`hypot` in [0, 2^53) has 1 ULP = 1.0).
            let sum_sq = u128::from(mx) * u128::from(mx) + u128::from(my) * u128::from(my);
            let q = sum_sq.isqrt();
            let expected_bits = if sum_sq - q * q > q { q + 1 } else { q } as u64;
            assert_eq!(got.to_bits(), expected_bits);
        }
    });
}

#[test]
fn diff_of_products_rem_euclid_and_powi_preserve_ieee_invariants() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // Unordered |ab| < |cd| cancellation and > 1e145 rescaling in f64
        let c_hi = 1.0e16_f64;
        let d_hi = 1.0_f64 + 1.0e-16_f64;
        let dop_small_first = <f64 as RealField>::diff_of_products(1.0, 1.0, c_hi, d_hi);
        assert_eq!(dop_small_first, -c_hi);

        let scale = 2.0_f64.powi(600);
        let eps_step = 2.0_f64.powi(-50);
        let dop_huge =
            <f64 as RealField>::diff_of_products(scale * (1.0 + eps_step), scale, scale, scale);
        assert_eq!(dop_huge, 2.0_f64.powi(1150) * 2.0_f64.powi(-100));

        // Product overflow (> f64::MAX) whose difference is finite
        let a_ov = 2.0_f64.powi(700) * (1.0 + 2.0_f64.powi(-50));
        let b_ov = 2.0_f64.powi(350);
        let dop_ov = <f64 as RealField>::diff_of_products(a_ov, b_ov, 2.0_f64.powi(700), b_ov);
        assert_eq!(dop_ov, 2.0_f64.powi(1000));

        // f32 diff_of_products exactness near extreme scales
        let s32 = 2.0_f32.powi(100);
        let e32 = 2.0_f32.powi(-20);
        let dop32 = <f32 as RealField>::diff_of_products(s32 * (1.0 + e32), s32, s32, s32);
        assert_eq!(
            dop32,
            2.0_f32.powi(180) * 2.0_f32.powi(-100) * 2.0_f32.powi(100)
        );

        // Negative tiny rem_euclid strictly below |rhs|
        for &tiny64 in &[-1.0e-30_f64, -f64::MIN_POSITIVE, -f64::from_bits(1)] {
            let r = <f64 as RealField>::rem_euclid(tiny64, core::f64::consts::TAU);
            assert!((0.0..core::f64::consts::TAU).contains(&r));
        }
        assert_eq!(<f64 as RealField>::rem_euclid(-2.0, 1.0).to_bits(), 0);
        for &tiny32 in &[-1.0e-20_f32, -f32::MIN_POSITIVE, -f32::from_bits(1)] {
            let r = <f32 as RealField>::rem_euclid(tiny32, core::f32::consts::TAU);
            assert!((0.0..core::f32::consts::TAU).contains(&r));
        }

        // High-exponent powi accuracy via libm::pow
        let p64 = <f64 as ComplexField>::powi(1.0 + 1.0e-7_f64, 1_000_000);
        let ref64 = libm::pow(1.0 + 1.0e-7_f64, 1_000_000.0);
        assert_eq!(p64.to_bits(), ref64.to_bits());
        let p32 = <f32 as ComplexField>::powi(1.000_001_f32, 1_000_000);
        let ref32 = libm::pow(f64::from(1.000_001_f32), 1_000_000.0) as f32;
        assert_eq!(p32.to_bits(), ref32.to_bits());
    });
}

#[test]
fn complex_rescaled_div_sqrt_exp_and_unit_circle_ln() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // Extreme try_inv at MAX_VALUE and subnormals
        let max_c = Complex64::new(f64::MAX, f64::MAX);
        let inv_max = Field::try_inv(&max_c).expect("invertible");
        assert!(inv_max.re > 0.0 && inv_max.im < 0.0 && inv_max.is_finite());

        let sub_c = Complex64::new(3.0e-308, 4.0e-308);
        let inv_sub = Field::try_inv(&sub_c).expect("invertible");
        assert!((inv_sub.re - 1.2e307).abs() / 1.2e307 < 1.0e-14);
        assert!((inv_sub.im + 1.6e307).abs() / 1.6e307 < 1.0e-14);
        let min_c = Complex64::new(3.0 * f64::MIN_POSITIVE, 4.0 * f64::MIN_POSITIVE);
        let inv_min = Field::try_inv(&min_c).expect("invertible");
        assert!(inv_min.is_finite() && inv_min.re > 0.0 && inv_min.im < 0.0);

        // Baudin-Smith underflow ratio fallback (d / c underflows to 0 while b * d / c^2 is normal)
        let lhs_bs = Complex64::new(0.0, 2.0_f64.powi(1023));
        let rhs_bs = Complex64::new(2.0_f64.powi(600), 2.0_f64.powi(-480));
        let q_bs = Field::ref_div(&lhs_bs, &rhs_bs);
        assert_eq!(q_bs.re, 2.0_f64.powi(-657));

        // Pre-scaled sqrt and negative zero preservation
        let s_neg_zero = ComplexField::sqrt(Complex64::new(4.0, -0.0));
        assert_eq!(s_neg_zero.re, 2.0);
        assert!(s_neg_zero.im == 0.0 && s_neg_zero.im.is_sign_negative());
        let s_neg_zero32 = ComplexField::sqrt(Complex32::new(4.0, -0.0));
        assert!(s_neg_zero32.im == 0.0 && s_neg_zero32.im.is_sign_negative());

        let s_max = ComplexField::sqrt(max_c);
        assert!(s_max.is_finite() && s_max.re > 1.0e154 && s_max.im > 6.0e153);
        let s_tiny = ComplexField::sqrt(Complex64::new(0.0, f64::from_bits(1)));
        assert!(s_tiny.is_finite() && s_tiny.re > 1.0e-162 && s_tiny.im > 1.0e-162);

        // Split complex_exp above ln(MAX) where cos(im) keeps Re finite
        let im64 = core::f64::consts::FRAC_PI_2 - 1.0e-8;
        let e_split = ComplexField::exp(Complex64::new(710.0, im64));
        assert!(e_split.re.is_finite() && e_split.re > 0.0 && e_split.im.is_infinite());
        let im32 = core::f32::consts::FRAC_PI_2 - 1.0e-3;
        let e_split32 = ComplexField::exp(Complex32::new(89.5, im32));
        assert!(e_split32.re.is_finite() && e_split32.im.is_infinite());

        // Unit-circle complex_ln without catastrophic cancellation
        let z_uc = Complex64::new(1.0, 1.0e-10);
        let ln_uc = ComplexField::ln(z_uc);
        assert!((ln_uc.re - 0.5e-20).abs() / 0.5e-20 < 1.0e-12);
        let z_rot = Complex64::new(0.6, 0.8 + 1.0e-14);
        let ln_rot = ComplexField::ln(z_rot);
        let mx = i128::from((z_rot.re.to_bits() & ((1_u64 << 52) - 1)) | (1_u64 << 52));
        let my = i128::from((z_rot.im.to_bits() & ((1_u64 << 52) - 1)) | (1_u64 << 52));
        let exact_u = ((mx * mx + my * my - (1_i128 << 106)) as f64) * 2.0_f64.powi(-106);
        let expected_rot = 0.5 * libm::log1p(exact_u);
        assert!((ln_rot.re - expected_rot).abs() / expected_rot < 1.0e-14);
    });
}

#[test]
fn complex_trig_and_hft_inverse_trig_handle_singular_and_extreme_inputs() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // Pure-axis large hyperbolic components must not produce 0 * inf = NaN
        let sin_imag = ComplexField::sin(Complex64::new(0.0, 1000.0));
        assert_eq!(sin_imag.re, 0.0);
        assert_eq!(sin_imag.im, f64::INFINITY);
        let cos_imag = ComplexField::cos(Complex64::new(0.0, 1000.0));
        assert_eq!(cos_imag.re, f64::INFINITY);
        assert_eq!(cos_imag.im, 0.0);
        let sinh_real = ComplexField::sinh(Complex64::new(1000.0, 0.0));
        assert_eq!(sinh_real.re, f64::INFINITY);
        assert_eq!(sinh_real.im, 0.0);
        let cosh_real = ComplexField::cosh(Complex64::new(1000.0, 0.0));
        assert_eq!(cosh_real.re, f64::INFINITY);
        assert_eq!(cosh_real.im, 0.0);

        // Asymptotic tanh -> ±1 and tan -> ±i without NaN
        let th_pos = ComplexField::tanh(Complex64::new(1000.0, 0.7));
        let th_neg = ComplexField::tanh(Complex64::new(-1000.0, 0.7));
        assert_eq!((th_pos.re, th_pos.im), (1.0, 0.0));
        assert_eq!((th_neg.re, th_neg.im), (-1.0, 0.0));
        let tan_pos = ComplexField::tan(Complex64::new(0.7, 1000.0));
        let tan_neg = ComplexField::tan(Complex64::new(0.7, -1000.0));
        assert_eq!((tan_pos.re, tan_pos.im), (0.0, 1.0));
        assert_eq!((tan_neg.re, tan_neg.im), (0.0, -1.0));

        // Hull-Fairgrieve-Tang asin, acos, and rescaled atan at extremes and branch points
        let z_branch = Complex64::new(1.0, 1.0e-200);
        let ac_branch = ComplexField::acos(z_branch);
        assert!((ac_branch.re - 1.0e-100).abs() / 1.0e-100 < 1.0e-12);
        assert!((ac_branch.im + 1.0e-100).abs() / 1.0e-100 < 1.0e-12);

        let z_huge = Complex64::new(f64::MAX, f64::MAX);
        let as_huge = ComplexField::asin(z_huge);
        let ac_huge = ComplexField::acos(z_huge);
        let at_huge = ComplexField::atan(z_huge);
        assert!(as_huge.is_finite() && (as_huge.re - core::f64::consts::FRAC_PI_4).abs() < 1e-14);
        assert!(ac_huge.is_finite() && (ac_huge.re - core::f64::consts::FRAC_PI_4).abs() < 1e-14);
        assert!(at_huge.is_finite() && (at_huge.re - core::f64::consts::FRAC_PI_2).abs() < 1e-14);

        let z_mid = Complex32::new(0.4, -0.65);
        let rt_sin = ComplexField::sin(ComplexField::asin(z_mid));
        let rt_cos = ComplexField::cos(ComplexField::acos(z_mid));
        let rt_tan = ComplexField::tan(ComplexField::atan(z_mid));
        assert!((rt_sin - z_mid).norm() < 1.0e-6);
        assert!((rt_cos - z_mid).norm() < 1.0e-6);
        assert!((rt_tan - z_mid).norm() < 1.0e-6);
    });
}

#[test]
fn dual_singular_sqrt_and_inverse_trig_tangents_avoid_nan() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // sqrt(0): variable keeps +inf tangent, constant keeps 0.0 tangent
        let sq_var = Dual::variable(0.0_f64).sqrt();
        assert_eq!((sq_var.re, sq_var.eps), (0.0, f64::INFINITY));
        let sq_const = Dual::constant(0.0_f64).sqrt();
        assert_eq!((sq_const.re, sq_const.eps), (0.0, 0.0));
        let sq_neg = Dual::constant(-1.0_f64).sqrt();
        assert!(sq_neg.re.is_nan() && sq_neg.eps.is_nan());

        // asin/acos at ±1 and out of domain |re| > 1
        assert_eq!(Dual::constant(1.0_f64).asin().eps, 0.0);
        assert_eq!(Dual::constant(-1.0_f64).acos().eps, 0.0);
        assert_eq!(Dual::variable(1.0_f64).asin().eps, f64::INFINITY);
        assert_eq!(Dual::variable(1.0_f64).acos().eps, f64::NEG_INFINITY);
        for bad in [Dual::constant(1.5_f64), Dual::variable(-1.5_f64)] {
            let a1 = bad.asin();
            let a2 = bad.acos();
            assert!(a1.re.is_nan() && a1.eps.is_nan());
            assert!(a2.re.is_nan() && a2.eps.is_nan());
        }
        assert_eq!(Dual::constant(1.5_f32).tan().eps, 0.0);
    });
}

#[test]
fn dual_zero_base_powers_and_extreme_scales_avoid_nan_and_underflow() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // powf, powc, powi zero-tangent & zero-base guards
        assert_eq!(Dual::constant(0.0_f64).powf(0.5), Dual::new(0.0, 0.0));
        assert_eq!(Dual::variable(0.0_f64).powf(0.5).eps, f64::INFINITY);
        assert_eq!(Dual::variable(0.0_f64).powf(1.0), Dual::new(0.0, 1.0));
        assert_eq!(Dual::variable(0.0_f64).powf(2.0), Dual::new(0.0, 0.0));
        assert_eq!(
            Dual::constant(0.0_f64).powc(Dual::variable(2.0)),
            Dual::new(0.0, 0.0)
        );
        assert_eq!(
            Dual::variable(0.0_f64).powc(Dual::variable(1.0)),
            Dual::new(0.0, 1.0)
        );
        let neg_powc = Dual::constant(-2.0_f64).powc(Dual::variable(3.0));
        assert!(neg_powc.re.is_nan() && neg_powc.eps.is_nan());
        assert_eq!(
            Dual::constant(0.0_f64).powi(-2),
            Dual::new(f64::INFINITY, 0.0)
        );
        assert_eq!(Dual::variable(0.0_f64).powi(1), Dual::new(0.0, 1.0));
        assert_eq!(Dual::variable(0.0_f64).powi(2), Dual::new(0.0, 0.0));
        assert_eq!(Dual::constant(1.0_f64).powi(i32::MIN), Dual::new(1.0, 0.0));

        // Extreme-scale div, try_inv, and subnormal tanh derivative
        let q_ext = Dual::variable(1.0_f64) / Dual::constant(1.0e200);
        assert_eq!(q_ext, Dual::new(1.0e-200, 1.0e-200));
        let inv_ext = Field::try_inv(&Dual::new(1.0e200_f64, 1.0e200)).expect("invertible");
        assert!((inv_ext.eps + 1.0e-200).abs() < 1.0e-215);
        let th_sub = Dual::variable(360.0_f64).tanh();
        assert!(th_sub.eps > 0.0 && th_sub.eps < f64::MIN_POSITIVE);
    });
}
