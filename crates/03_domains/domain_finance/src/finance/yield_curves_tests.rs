// [cite:quantitative_finance]
use super::*;

#[test]
fn test_vasicek_affine_bond_price_and_exact_ou_simulation() {
    let model = VasicekModel::try_new(0.5, 0.045, 0.02).expect("valid Vasicek");
    let pt = model.curve_point(0.03, 5.0).expect("5y point");
    let (ln_a, b) = model.affine_coeffs(5.0).expect("coeffs");
    let expected_p = (ln_a - b * 0.03).exp();
    assert!((pt.bond_price - expected_p).abs() < 1e-12);
    assert!(pt.bond_price > 0.0 && pt.bond_price < 1.0);
    assert!((pt.spot_yield - (-expected_p.ln() / 5.0)).abs() < 1e-12);

    let mut rng = OxidizeRng::new(42);
    let mut path = [0.0_f64; 64];
    let ((), metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        model
            .simulate_path_into(0.03, 1.0 / 52.0, &mut rng, &mut path)
            .expect("Vasicek path");
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(path.iter().all(|r| r.is_finite()));
}

#[test]
fn test_cir_affine_bond_price_and_positivity_preserving_simulation() {
    let model = CirModel::try_new(0.8, 0.04, 0.35).expect("valid Feller-violating CIR");
    assert!(model.feller_ratio() < 1.0);
    let pt = model.curve_point(0.035, 10.0).expect("10y CIR");
    assert!(pt.bond_price > 0.0 && pt.bond_price < 1.0);
    assert!(pt.spot_yield > 0.0 && pt.forward_rate > 0.0);

    let mut rng = OxidizeRng::new(108);
    let mut path = [0.0_f64; 128];
    let ((), metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        model
            .simulate_path_into(0.035, 1.0 / 52.0, &mut rng, &mut path)
            .expect("CIR path");
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(path.iter().all(|&r| r.is_finite() && r >= 0.0));
}

#[test]
fn test_hull_white_matches_initial_term_structure_exactly() {
    let hw = HullWhiteModel::try_new(0.4, 0.015, 0.03, 0.05, 0.5).expect("valid HW");
    for &tau in &[0.25, 1.0, 2.0, 5.0, 10.0] {
        let p_hw = hw
            .bond_price(0.0, tau, hw.initial_short_rate)
            .expect("HW bond");
        let p_mkt = hw.market_discount(tau);
        assert!(
            (p_hw - p_mkt).abs() < 1e-12,
            "Hull-White must match initial curve at tau={tau}: hw={p_hw}, mkt={p_mkt}"
        );
    }
    let pt = hw.curve_point(0.5, 3.0, 0.04).expect("forward curve point");
    assert!(pt.bond_price > 0.0 && pt.bond_price < 1.0);
    assert!(pt.spot_yield > 0.0 && pt.forward_rate.is_finite());
}
