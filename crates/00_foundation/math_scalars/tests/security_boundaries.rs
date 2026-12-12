//! Tier 5 IEEE-754 scalar, accumulator, and grid boundary security suite for `math_scalars`.

use math_scalars::{
    CompensatedDot, CompensatedSum, Dual, StepSize, hypot_f64, sqrt_f64, validate_grid_spacing_2d,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_grid_spacing_and_nan_inf_guards() {
    assert!(validate_grid_spacing_2d(StepSize(0.0), StepSize(1.0)).is_err());
    assert!(validate_grid_spacing_2d(StepSize(-1.0), StepSize(1.0)).is_err());
    assert!(validate_grid_spacing_2d(StepSize(f64::NAN), StepSize(1.0)).is_err());
    assert!(validate_grid_spacing_2d(StepSize(1.0), StepSize(f64::INFINITY)).is_err());
    assert!(validate_grid_spacing_2d(StepSize(0.25), StepSize(0.5)).is_ok());

    assert!(sqrt_f64(-1.0).is_nan());
    assert!(sqrt_f64(f64::NAN).is_nan());
    assert!(hypot_f64(f64::INFINITY, 1.0).is_infinite());
}

#[test]
#[verified_engine::verified]
fn security_subnormal_and_dual_zero_alloc_stability() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let ((sum, dot, hyp, dual_val), _) = VerifiedEngine::run_verified(|| {
        let mut s = CompensatedSum::new();
        s.push(1.0);
        s.push(sub);
        s.push(-1.0);

        let mut d = CompensatedDot::new();
        d.push(sub, 2.0);
        d.push(1.0, 3.0);

        let h = hypot_f64(sub, sub);
        let x = Dual::new(sub, 1.0);
        let y = x * x + Dual::constant(1.0);
        (s.total(), d.total(), h, y)
    });

    assert!(sum.is_finite());
    assert!(dot.is_finite() && (dot - 3.0).abs() < 1e-12);
    assert!(hyp.is_finite() && hyp > 0.0);
    assert!(dual_val.re.is_finite() && dual_val.eps.is_finite());
}
