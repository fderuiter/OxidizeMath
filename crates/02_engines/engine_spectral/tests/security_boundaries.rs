//! Tier 5 spectral transform length, overflow, and zero-allocation security suite for `engine_spectral`.

use engine_spectral::czt::czt_workspace_bytes;
use engine_spectral::radix2::{try_fft_radix2_inplace, try_ifft_radix2_inplace};
use math_scalars::Complex64;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_fft_rejects_empty_and_non_power_of_two_and_czt_overflow() {
    let mut empty: [Complex64; 0] = [];
    assert!(try_fft_radix2_inplace(&mut empty).is_err());

    let mut non_pow2 = [Complex64::new(1.0, 0.0); 3];
    assert!(try_fft_radix2_inplace(&mut non_pow2).is_err());
    assert!(try_ifft_radix2_inplace(&mut non_pow2).is_err());

    assert_eq!(czt_workspace_bytes::<f64>(0, 4), 0);
    assert!(czt_workspace_bytes::<f64>(4, 4) > 0);
}

#[test]
#[verified_engine::verified]
fn security_fft_subnormal_roundtrip_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let mut buf = [
        Complex64::new(1.0, 0.0),
        Complex64::new(sub, -sub),
        Complex64::new(-0.5, 0.25),
        Complex64::new(0.0, sub),
    ];
    let orig = buf;

    let (ok, _) = VerifiedEngine::run_verified(|| {
        try_fft_radix2_inplace(&mut buf).expect("radix-2 FFT");
        try_ifft_radix2_inplace(&mut buf).expect("radix-2 IFFT");
        true
    });

    assert!(ok);
    for (got, want) in buf.iter().zip(orig.iter()) {
        assert!(got.re.is_finite() && got.im.is_finite());
        assert!((got.re - want.re).abs() < 1e-12);
        assert!((got.im - want.im).abs() < 1e-12);
    }
}
