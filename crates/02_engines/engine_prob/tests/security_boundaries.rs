//! Tier 5 numerical boundary and zero-allocation security suite for `engine_prob`.

use engine_prob::{Beta, BetaBinomial, ContinuousDistribution, Normal, Poisson, Quantile};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_distributions_reject_nan_inf_and_invalid_params_zero_alloc() {
    let std_norm = Normal::standard();

    let (all_rejected, _) = VerifiedEngine::run_verified(|| {
        let r1 = Normal::new(f64::NAN, 1.0).is_err();
        let r2 = Normal::new(0.0, 0.0).is_err();
        let r3 = Normal::new(0.0, -1.0).is_err();
        let r4 = Normal::new(0.0, f64::INFINITY).is_err();
        let r5 = Poisson::new(-1.0).is_err();
        let r6 = Poisson::new(f64::NAN).is_err();
        let r7 = Beta::new(0.0, 1.0).is_err();
        let r8 = std_norm.quantile(f64::NAN).is_err();
        let r9 = std_norm.quantile(1.5).is_err();
        r1 && r2 && r3 && r4 && r5 && r6 && r7 && r8 && r9
    });

    assert!(all_rejected);
}

#[test]
#[verified_engine::verified]
fn security_normal_and_beta_binomial_subnormal_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let std_norm = Normal::standard();

    let ((pdf_val, cdf_val, post_mean), _) = VerifiedEngine::run_verified(|| {
        let pdf_val = std_norm.pdf(sub);
        let cdf_val = std_norm.cdf(sub);
        let prior = BetaBinomial::new(1.0, 1.0).expect("valid prior");
        let post = prior.update(3, 5).expect("valid update");
        (pdf_val, cdf_val, post.posterior_mean())
    });

    assert!(pdf_val.is_finite() && pdf_val > 0.0);
    assert!(cdf_val.is_finite() && (cdf_val - 0.5).abs() < 1e-12);
    assert!(post_mean.is_finite() && post_mean > 0.0 && post_mean < 1.0);
}
