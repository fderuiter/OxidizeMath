//! Tier 5 numerical boundary and zero-allocation security suite for `engine_pde`.

use engine_pde::{StencilOperators, try_fft_1d_inplace};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_stencil_and_fft_reject_nan_inf_and_invalid_dims_zero_alloc() {
    let mut bad_fft_len = [0.0_f64; 6];
    let mut empty_fft: [f64; 0] = [];

    let (all_rejected, _) = VerifiedEngine::run_verified(|| {
        let r1 = StencilOperators::try_new_1d_f64(0.0).is_none();
        let r2 = StencilOperators::try_new_1d_f64(-0.5).is_none();
        let r3 = StencilOperators::try_new_1d_f64(f64::NAN).is_none();
        let r4 = StencilOperators::try_new_1d_f64(f64::INFINITY).is_none();
        let r5 = try_fft_1d_inplace(&mut bad_fft_len, 3, false).is_err();
        let r6 = try_fft_1d_inplace(&mut empty_fft, 0, false).is_err();
        r1 && r2 && r3 && r4 && r5 && r6
    });

    assert!(all_rejected);
}

#[test]
#[verified_engine::verified]
fn security_stencil_and_fft_subnormal_stability_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let mut buf = [sub, 0.0, -sub, 0.0, sub, 0.0, 0.0, 0.0];

    let ((d2, fft_ok), _) = VerifiedEngine::run_verified(|| {
        let ops = StencilOperators::try_new_1d_f64(0.5).expect("valid dx");
        let d2 = ops.central_diff_2nd(sub, 2.0 * sub, sub);
        let fwd = try_fft_1d_inplace(&mut buf, 4, false).is_ok();
        let inv = try_fft_1d_inplace(&mut buf, 4, true).is_ok();
        (d2, fwd && inv)
    });

    assert!(fft_ok);
    assert!(d2.is_finite());
    assert!(buf.iter().all(|v| v.is_finite()));
}
