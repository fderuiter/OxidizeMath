//! Tier 5 numerical security boundary suite for `domain_medicine`: rejects `NaN`, `±Inf`,
//! invalid clinical trial design parameters, and degenerate pharmacokinetic parameters.

use domain_medicine::medicine::clinical_trials::sample_size::calculate_sample_size_means;
use domain_medicine::medicine::pharmacokinetics::PKParameters;
use verified_engine::allocator::VerifiedAllocator;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_clinical_trials_rejects_invalid_alpha_power_and_effect() {
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.1,
        0.0,
        1.0,
        1.1,
    ] {
        assert!(calculate_sample_size_means(bad, 0.80, 5.0, 10.0).is_err());
        assert!(calculate_sample_size_means(0.05, bad, 5.0, 10.0).is_err());
    }
    assert!(calculate_sample_size_means(0.05, 0.80, 0.0, 10.0).is_err());
    assert!(calculate_sample_size_means(0.05, 0.80, 5.0, -1.0).is_err());
}

#[test]
#[verified_engine::verified]
fn security_pharmacokinetics_rejects_non_finite_or_non_positive_params() {
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(PKParameters::new(1.0, bad, 2.5, 0.15, 50.0).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
        assert!(PKParameters::new(1.0, 100.0, bad, 0.15, 50.0).is_err());
        assert!(PKParameters::new(1.0, 100.0, 2.5, bad, 50.0).is_err());
        assert!(PKParameters::new(1.0, 100.0, 2.5, 0.15, bad).is_err());
    }
    assert!(PKParameters::new(1.5, 100.0, 2.5, 0.15, 50.0).is_err());
}
