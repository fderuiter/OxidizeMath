//! Integration tests for IEEE-754 outward-rounded interval enclosures in `math_commons`.

use math_commons::primitives::{Interval, NonNegativeFloat, PositiveFloat, UnitInterval};
use std::f64::consts::PI;

#[test]
#[verified_engine::verified]
fn test_outward_rounding_encloses_non_representable_tenths() {
    let one = Interval::point(1.0).unwrap();
    let ten = Interval::point(10.0).unwrap();
    let tenth = one.checked_div(ten).unwrap();
    assert!(tenth.lo() < 0.1_f64 || tenth.hi() > 0.1_f64);
    assert!(tenth.width() > 0.0);
    assert!((tenth * ten).contains(1.0));
}

#[test]
#[verified_engine::verified]
fn test_transcendental_and_domain_wrappers_preserve_soundness() {
    let cos_iv = Interval::new(2.5, 4.0).unwrap().cos();
    assert_eq!(cos_iv.lo(), -1.0);
    assert!(cos_iv.contains(PI.cos()));
    let comp = UnitInterval::new(0.25).unwrap().to_interval().complement();
    assert!(comp.interval().contains(0.75));
    let sq = PositiveFloat::new(2.0)
        .unwrap()
        .to_interval()
        .interval()
        .sqrt()
        .unwrap()
        .sqr();
    assert!(sq.contains(2.0));
    assert!(
        NonNegativeFloat::new(0.0)
            .unwrap()
            .to_interval()
            .interval()
            .contains(0.0)
    );
}

#[test]
#[verified_engine::verified]
fn test_large_argument_cos_and_sin_enclose_extrema() {
    let cos_min_iv = Interval::new(-6_283_185_297.754_809, -6_283_185_297.754_808).unwrap();
    let cos_out = cos_min_iv.cos();
    assert_eq!(cos_out.lo(), -1.0);
    assert!(cos_out.contains(cos_min_iv.lo().cos()));
    assert!(cos_out.contains(cos_min_iv.hi().cos()));

    let sin_out = cos_min_iv.sin();
    assert!(sin_out.contains(cos_min_iv.lo().sin()));
    assert!(sin_out.contains(cos_min_iv.hi().sin()));

    let huge_lo = -1_768_559_438_007_082.0_f64;
    let huge_hi = huge_lo.next_up();
    let huge_iv = Interval::new(huge_lo, huge_hi).unwrap();
    let huge_cos = huge_iv.cos();
    assert!(huge_cos.lo() >= -1.0 && huge_cos.hi() <= 1.0);
    assert!(huge_cos.contains(huge_iv.lo().cos()));
    assert!(huge_cos.contains(huge_iv.hi().cos()));
    assert!(huge_cos.contains(huge_iv.midpoint().cos()));

    let huge_sin = huge_iv.sin();
    assert!(huge_sin.lo() >= -1.0 && huge_sin.hi() <= 1.0);
    assert!(huge_sin.contains(huge_iv.lo().sin()));
    assert!(huge_sin.contains(huge_iv.hi().sin()));
    assert!(huge_sin.contains(huge_iv.midpoint().sin()));
}

#[test]
#[verified_engine::verified]
fn test_overflow_chains_fall_back_to_entire_without_panicking() {
    let max_pt = Interval::point(f64::MAX).unwrap();
    let pos_inf_iv = max_pt + max_pt;
    assert_eq!(pos_inf_iv.hi(), f64::INFINITY);

    // 0 * Inf and mixed-NaN product [0, 1] * [1, +inf] must return [-inf, +inf]
    let zero_pt = Interval::point(0.0).unwrap();
    let zero_times_inf = zero_pt * pos_inf_iv;
    assert_eq!(zero_times_inf.bounds(), [f64::NEG_INFINITY, f64::INFINITY]);

    let unit = Interval::new(0.0, 1.0).unwrap();
    let mixed_mul = unit * (Interval::point(1.0).unwrap() + pos_inf_iv);
    assert_eq!(mixed_mul.bounds(), [f64::NEG_INFINITY, f64::INFINITY]);
    assert!(mixed_mul.contains(0.0));

    // Inf - Inf must return [-inf, +inf]
    let inf_minus_inf = pos_inf_iv - pos_inf_iv;
    assert_eq!(inf_minus_inf.bounds(), [f64::NEG_INFINITY, f64::INFINITY]);

    // Inf / Inf must return Ok([-inf, +inf])
    let inf_div_inf = pos_inf_iv.checked_div(pos_inf_iv).unwrap();
    assert_eq!(inf_div_inf.bounds(), [f64::NEG_INFINITY, f64::INFINITY]);

    // midpoint of [-inf, +inf] must be 0.0 (not NaN)
    assert_eq!(inf_minus_inf.midpoint(), 0.0);

    // Infinite inputs to cos/sin must return [-1.0, 1.0]
    assert_eq!(inf_minus_inf.cos().bounds(), [-1.0, 1.0]);
    assert_eq!(inf_minus_inf.sin().bounds(), [-1.0, 1.0]);
    assert_eq!(pos_inf_iv.cos().bounds(), [-1.0, 1.0]);
    assert_eq!(pos_inf_iv.sin().bounds(), [-1.0, 1.0]);
}

#[test]
#[verified_engine::verified]
fn test_clamp_domain_rejects_nan_and_inverted_bounds() {
    let iv = Interval::new(-2.0, 5.0).unwrap();
    assert_eq!(iv.clamp_domain(f64::NAN, 1.0), None);
    assert_eq!(iv.clamp_domain(0.0, f64::NAN), None);
    assert_eq!(iv.clamp_domain(f64::NAN, f64::NAN), None);
    assert_eq!(iv.clamp_domain(3.0, 1.0), None);

    // Valid half-infinite bounds must still succeed
    let non_neg = iv.clamp_domain(0.0, f64::INFINITY).unwrap();
    assert_eq!(non_neg.bounds(), [0.0, 5.0]);
    let upper_capped = iv.clamp_domain(f64::NEG_INFINITY, 1.0).unwrap();
    assert_eq!(upper_capped.bounds(), [-2.0, 1.0]);
}
