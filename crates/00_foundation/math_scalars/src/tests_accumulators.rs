// [cite:math_scalars]
//! Zero-allocation parity tests for error-free transforms, relative tolerances,
//! `CompensatedSum`, `CompensatedDot`, and `WeightedMoments`.

use crate::{CompensatedDot, CompensatedSum, RealField, WeightedMoments};
use verified_engine::engine::VerifiedEngine;

#[test]
fn error_free_transforms_and_relative_tolerances_hold_across_scales() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        let a = 1.0_f64;
        let b = 2.0_f64.powi(-53);
        let (s, err) = a.two_sum(b);
        assert_eq!(s, 1.0);
        assert_eq!(err, b);
        let (s_rev, err_rev) = b.two_sum(a);
        assert_eq!((s_rev, err_rev), (1.0, b));
        assert_eq!(a.fast_two_sum(b), (1.0, b));

        let x = 1.0_f64 + 2.0_f64.powi(-27);
        let y = 1.0_f64 - 2.0_f64.powi(-27);
        let (p, p_err) = x.two_prod(y);
        assert_eq!(p, 1.0);
        assert_eq!(p_err, -2.0_f64.powi(-54));

        let (sq, sq_err) = x.two_sq();
        assert_eq!((sq - 1.0) + sq_err, 2.0_f64.powi(-26) + 2.0_f64.powi(-54));

        // High-exponent two_prod above Veltkamp split limit (2^996) without NaN
        let huge = 1.0e300_f64;
        let (ph, eh) = huge.two_prod(1.0 + 2.0_f64.powi(-52));
        assert!(ph.is_finite() && eh.is_finite());

        // f32 error-free product: (1 + 2^-12)^2 = (1 + 2^-11) + 2^-24
        let x32 = 1.0_f32 + 2.0_f32.powi(-12);
        let (p32, e32) = x32.two_prod(x32);
        assert_eq!(p32, 1.0_f32 + 2.0_f32.powi(-11));
        assert_eq!(e32, 2.0_f32.powi(-24));

        // Relative tolerances across scales
        assert_eq!(0.0_f64.rel_tol(), f64::MIN_POSITIVE);
        assert!((1.0e16_f64).approx_eq_rel(1.0e16_f64 + 2.0));
        assert!(!(1.0e-16_f64).approx_eq_rel(2.0e-16_f64));
        assert!((1.0e-31_f64).is_negligible_rel(1.0e-16_f64));
        assert!(!(1.0e-16_f64).is_negligible_rel(1.0e-16_f64));
        assert!(!f64::NAN.approx_eq_rel(f64::NAN));
        assert!(!f64::NAN.is_negligible_rel(1.0));
    });
}

#[test]
fn compensated_sum_and_dot_resist_cancellation_and_overflow() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // Neumaier classic Kahan-defeating sequence: 1 + 1e100 + 1 - 1e100 == 2
        let mut sum = CompensatedSum::<f64>::new();
        for &v in &[1.0, 1.0e100, 1.0, -1.0e100] {
            sum.push(v);
        }
        assert_eq!(sum.total(), 2.0);

        // 1e16 + 10_000 ones
        let mut l1 = CompensatedSum::<f64>::with_initial(1.0e16);
        for _ in 0..10_000 {
            l1.push(1.0);
        }
        assert_eq!(l1.total(), 1.0e16 + 10_000.0);

        // Dot2 cancellation (1e20 + 1 - 1e20 + 2 == 3) + overflow/underflow rescaling
        let a = [1.0e10_f64, 1.0, -1.0e10, 2.0];
        let b = [1.0e10_f64, 1.0, 1.0e10, 1.0];
        let dot = CompensatedDot::from_slices(&a, &b);
        assert_eq!(dot.total(), 3.0);

        let a_ovf = [1.0e200_f64, -1.0e200, 1.0, 2.0];
        let b_ovf = [1.0e200_f64, 1.0e200, 1.0, 1.0];
        let dot_ovf = CompensatedDot::from_slices(&a_ovf, &b_ovf);
        assert_eq!(dot_ovf.total(), 3.0);

        let v_hi = [3.0e160_f64, 4.0e160_f64];
        let d_hi = CompensatedDot::from_slices(&v_hi, &v_hi);
        assert!(d_hi.is_positive());
        assert!((d_hi.sqrt_nonneg() - 5.0e160).abs() / 5.0e160 < 1e-15);
        assert!((CompensatedDot::ratio(d_hi, d_hi) - 1.0).abs() < 1e-15);

        let v_lo = [3.0e-200_f64, 4.0e-200_f64];
        let d_lo = CompensatedDot::from_slices(&v_lo, &v_lo);
        assert!(d_lo.is_positive());
        assert!((d_lo.sqrt_nonneg() - 5.0e-200).abs() / 5.0e-200 < 1e-15);
    });
}

#[test]
fn compensated_dot_f32_dynamic_rescaling_and_f64_parity() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // Mixed small/normal f32 inputs trigger push_rescaled overflow guard (sum_exp > 47)
        let a = [1.0e-8_f32, 0.0625, 0.0625];
        let b = [1.0e-8_f32, 0.125, 0.125];
        let d32 = CompensatedDot::from_slices(&a, &b);
        let a64 = [f64::from(a[0]), f64::from(a[1]), f64::from(a[2])];
        let b64 = [f64::from(b[0]), f64::from(b[1]), f64::from(b[2])];
        let d64 = CompensatedDot::from_slices(&a64, &b64);

        let expected = d64.total() as f32;
        assert!(d32.is_positive());
        assert_eq!(d32.total(), expected);
        assert!((d32.sqrt_nonneg() - d64.sqrt_nonneg() as f32).abs() <= 1.0e-6);
        assert!((CompensatedDot::ratio(d32, d32) - 1.0_f32).abs() <= 1.0e-6);
        let (_, scale_exp) = d32.scaled_parts();
        assert_eq!(scale_exp & 1, 0);

        // Negative sum rescaling preserves sign and magnitude without zeroing
        let neg_a = [-1.0e-8_f32, -0.0625, -0.0625];
        let d_neg = CompensatedDot::from_slices(&neg_a, &b);
        let neg_a64 = [
            f64::from(neg_a[0]),
            f64::from(neg_a[1]),
            f64::from(neg_a[2]),
        ];
        let d_neg64 = CompensatedDot::from_slices(&neg_a64, &b64);
        assert!(!d_neg.is_positive());
        assert_eq!(d_neg.total(), d_neg64.total() as f32);
        assert_eq!(d_neg.sqrt_nonneg(), 0.0_f32);
        assert!((CompensatedDot::ratio(d_neg, d32) + 1.0_f32).abs() <= 1.0e-6);
    });
}

#[test]
fn compensated_dot_f32_near_overflow_and_near_underflow() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // Near-overflow (1e25^2 = 1e50 > f32::MAX)
        let v_hi = [3.0e25_f32, 4.0e25_f32];
        let d_hi = CompensatedDot::from_slices(&v_hi, &v_hi);
        let v_hi64 = [f64::from(v_hi[0]), f64::from(v_hi[1])];
        let d_hi64 = CompensatedDot::from_slices(&v_hi64, &v_hi64);
        assert!(d_hi.is_positive());
        assert!((d_hi.sqrt_nonneg() - d_hi64.sqrt_nonneg() as f32).abs() / 5.0e25_f32 < 1.0e-6);
        assert!((CompensatedDot::ratio(d_hi, d_hi) - 1.0_f32).abs() < 1.0e-6);

        let a_ovf = [1.0e25_f32, -1.0e25_f32, 1.0, 2.0];
        let b_ovf = [1.0e25_f32, 1.0e25_f32, 1.0, 1.0];
        let d_ovf = CompensatedDot::from_slices(&a_ovf, &b_ovf);
        assert_eq!(d_ovf.total(), 3.0_f32);

        // Near-underflow (1e-25^2 = 1e-50 < f32::MIN_POSITIVE)
        let v_lo = [3.0e-25_f32, 4.0e-25_f32];
        let d_lo = CompensatedDot::from_slices(&v_lo, &v_lo);
        let v_lo64 = [f64::from(v_lo[0]), f64::from(v_lo[1])];
        let d_lo64 = CompensatedDot::from_slices(&v_lo64, &v_lo64);
        assert!(d_lo.is_positive());
        assert!((d_lo.sqrt_nonneg() - d_lo64.sqrt_nonneg() as f32).abs() / 5.0e-25_f32 < 1.0e-6);
        assert!((CompensatedDot::ratio(d_lo, d_lo) - 1.0_f32).abs() < 1.0e-6);
    });
}

#[test]
fn weighted_moments_west_and_chan_preserve_precision_on_shifted_series() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        let mut full = WeightedMoments::<f64>::new();
        let mut left = WeightedMoments::<f64>::new();
        let mut right = WeightedMoments::<f64>::new();

        let shift = 1.0e9_f64;
        for i in 0..20 {
            let u = shift + (i as f64) * 0.5;
            let v = -3.25 + 2.5 * u;
            let w = 1.0 + 0.1 * (i as f64);
            full.push(u, v, w);
            if i < 10 {
                left.push(u, v, w);
            } else {
                right.push(u, v, w);
            }
        }
        left.merge(right);
        assert_eq!(full.count(), 20);
        assert_eq!(left.count(), 20);
        assert!((full.sum_sq_x() - left.sum_sq_x()).abs() <= 1e-11 * full.sum_sq_x());
        assert!((full.co_moment_xy() - left.co_moment_xy()).abs() <= 1e-11 * full.co_moment_xy());

        let (intercept, slope) = full.ols_slope_intercept().expect("nonsingular shifted OLS");
        assert!((slope - 2.5).abs() < 1e-12);
        assert!((intercept - (-3.25)).abs() < 1e-4);
    });

    #[cfg(feature = "serde")]
    {
        let mut s = CompensatedSum::<f64>::new();
        s.push(3.5);
        let sj = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<CompensatedSum<f64>>(&sj).unwrap(), s);

        let d = CompensatedDot::from_slices(&[1.0_f64, 2.0], &[3.0, 4.0]);
        let dj = serde_json::to_string(&d).unwrap();
        assert_eq!(serde_json::from_str::<CompensatedDot<f64>>(&dj).unwrap(), d);

        let mut m = WeightedMoments::<f64>::new();
        m.push_unweighted(1.0, 2.0);
        let mj = serde_json::to_string(&m).unwrap();
        assert_eq!(
            serde_json::from_str::<WeightedMoments<f64>>(&mj).unwrap(),
            m
        );
    }
}
