//! Tier 5 deterministic RNG, QMC bounds, and zero-allocation security suite for `math_rng`.

use math_rng::{
    BASE_SEED, HaltonSequence, OxidizeRng, RngCore, SeedableRng, SobolSequence,
    dyadic_53_to_shifted_open, owen_scramble_53, torus_shift_open,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_rng_and_qmc_zero_alloc_and_unit_interval_bounds() {
    let mut rng = OxidizeRng::seed_from_u64(BASE_SEED);
    let mut sobol = SobolSequence::new(4).expect("4D Sobol");
    let mut halton = HaltonSequence::new(4).expect("4D Halton");
    let mut s_buf = [0.0_f64; 4];
    let mut h_buf = [0.0_f64; 4];

    let ((word, scrambled), _) = VerifiedEngine::run_verified(|| {
        let w = rng.next_u64();
        let _ = sobol.next_point(&mut s_buf);
        let _ = halton.next_point(&mut h_buf);
        let sc = owen_scramble_53(w & ((1_u64 << 53) - 1), BASE_SEED, 0);
        let u: f64 = dyadic_53_to_shifted_open(sc, 0, Some(BASE_SEED), 0.25);
        let shifted: f64 = torus_shift_open(u, 0.5);
        (w, shifted)
    });

    assert_ne!(word, 0);
    assert!(scrambled.is_finite() && scrambled > 0.0 && scrambled < 1.0);
    assert!(
        s_buf
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    assert!(
        h_buf
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
}

#[test]
#[verified_engine::verified]
fn security_qmc_dimension_guards_reject_zero_and_excess() {
    assert!(SobolSequence::new(0).is_err());
    assert!(SobolSequence::new(usize::MAX).is_err());
    assert!(HaltonSequence::new(0).is_err());
    assert!(HaltonSequence::new(usize::MAX).is_err());
}
