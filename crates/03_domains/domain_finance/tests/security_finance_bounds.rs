//! Tier 5 numerical security boundary suite for `domain_finance`: rejects `NaN`, `±Inf`,
//! negative prices/volatilities, and invalid probability/odds/portfolio inputs without panicking.

use domain_finance::finance::black_scholes::BlackScholesParams;
use domain_finance::finance::kelly::{Odds, UnitInterval};
use domain_finance::finance::portfolio::PortfolioSpec;
use verified_engine::allocator::VerifiedAllocator;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_black_scholes_rejects_non_finite_and_negative_inputs() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
        assert!(BlackScholesParams::new(bad, 100.0, 0.05, 0.2, 1.0).is_err());
        assert!(BlackScholesParams::new(100.0, bad, 0.05, 0.2, 1.0).is_err());
        assert!(BlackScholesParams::new(100.0, 100.0, 0.05, bad, 1.0).is_err());
        assert!(BlackScholesParams::new(100.0, 100.0, 0.05, 0.2, bad).is_err());
    }
    assert!(BlackScholesParams::new(100.0, 100.0, f64::NAN, 0.2, 1.0).is_err());
}

#[test]
#[verified_engine::verified]
fn security_kelly_and_portfolio_reject_malformed_bounds() {
    for bad in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
        assert!(UnitInterval::new(bad).is_err());
    }
    for bad_odds in [f64::NAN, f64::INFINITY, 0.0, 1.0, -2.5] {
        assert!(Odds::new(bad_odds).is_err());
    }
    assert!(PortfolioSpec::from_upper_correlations(&[], &[], &[]).is_err());
    assert!(PortfolioSpec::from_upper_correlations(&[f64::NAN, 0.1], &[0.2, 0.2], &[0.0]).is_err());
}
