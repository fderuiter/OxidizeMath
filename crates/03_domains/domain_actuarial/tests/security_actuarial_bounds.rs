//! Tier 5 numerical security boundary suite for `domain_actuarial`: rejects `NaN`, `±Inf`,
//! negative parameters, invalid probabilities, and undersized scratch slices without panicking.
#![cfg(feature = "alloc")]

use domain_actuarial::actuarial::evt::{
    ClaytonCopula, GevDistribution, GpdDistribution, GumbelCopula, StudentTCopula, fit_gev_pwm,
    pot_var_tvar,
};
use domain_actuarial::actuarial::mortality::{
    ConstantHazard, GompertzMakeham, LifeTable, ThieleConfig, WeibullMortality, fit_lee_carter,
    greenwood_survival, solve_thiele_reserve_into,
};
use domain_actuarial::actuarial::reserving::{
    LossTriangle, bornhuetter_ferguson, buhlmann_rate, buhlmann_straub_credibility,
};
use domain_actuarial::actuarial::risk::{
    FrequencyLaw, ParetoSeverity, exponential_ruin_exact, panjer_recursion,
    pollaczek_khinchine_pareto_ruin, stop_loss_net_premium, xl_layer_expected_loss,
};

#[test]
fn rejects_non_finite_and_out_of_domain_mortality_inputs() {
    assert!(GompertzMakeham::new(f64::NAN, 1e-6, 1.1).is_err());
    assert!(GompertzMakeham::new(-0.01, 1e-6, 1.1).is_err());
    assert!(GompertzMakeham::new(0.0, 0.0, 1.1).is_err());
    assert!(GompertzMakeham::new(0.0, 1e-6, 1.0).is_err());
    assert!(WeibullMortality::new(0.0, 80.0).is_err());
    assert!(WeibullMortality::new(2.0, f64::INFINITY).is_err());
    assert!(ConstantHazard::new(-1.0).is_err());

    let law = GompertzMakeham::soa_sult();
    assert!(LifeTable::from_law(&law, 50, 50, 1000.0).is_err());
    assert!(LifeTable::from_law(&law, 0, 100, f64::NAN).is_err());

    let cfg = ThieleConfig {
        issue_age: 35.0,
        face_benefit: 1_000_000.0,
        interest_rate: -1.5,
        dt: 0.01,
        horizon: 10.0,
    };
    let mut tiny = [];
    assert!(solve_thiele_reserve_into(&law, &cfg, &mut tiny).is_err());
    assert!(fit_lee_carter(&[0.01, -0.02, 0.03, 0.04], 2, 2).is_err());
    assert!(greenwood_survival(&[]).is_err());
}

#[test]
fn rejects_invalid_risk_reserving_and_evt_inputs() {
    assert!(panjer_recursion(FrequencyLaw::Poisson { lambda: -1.0 }, &[0.5, 0.5], 10).is_err());
    assert!(panjer_recursion(FrequencyLaw::Poisson { lambda: 1.0 }, &[0.8, 0.8], 10).is_err());
    assert!(ParetoSeverity::new(1.0, 2.0).is_err());
    assert!(exponential_ruin_exact(-1.0, 0.2, 1.0).is_err());
    assert!(
        pollaczek_khinchine_pareto_ruin(ParetoSeverity::new(3.0, 2.0).unwrap(), 10.0, 0.0, 50)
            .is_err()
    );
    assert!(xl_layer_expected_loss(&[], 1.0, 1.0, 5.0).is_err());
    assert!(stop_loss_net_premium(&[0.5, 0.5], 1.0, f64::NAN, 1.0).is_err());

    assert!(LossTriangle::new(vec![vec![100.0]]).is_err());
    assert!(LossTriangle::new(vec![vec![100.0, -5.0], vec![50.0]]).is_err());
    let tri = LossTriangle::benchmark_4x4();
    assert!(bornhuetter_ferguson(&tri, &[1000.0]).is_err());
    assert!(buhlmann_rate(f64::NAN, 500.0, 10.0, 100.0).is_err());
    assert!(buhlmann_straub_credibility(&[]).is_err());

    assert!(GevDistribution::new(0.0, 0.0, 0.1).is_err());
    assert!(fit_gev_pwm(&[1.0, 2.0]).is_err());
    assert!(GpdDistribution::new(-1.0, 0.2).is_err());
    assert!(pot_var_tvar(&[1.0, 2.0, 3.0], 10.0, 0.995).is_err());
    assert!(ClaytonCopula::new(0.0).is_err());
    assert!(GumbelCopula::new(0.5).is_err());
    assert!(StudentTCopula::new(0.0, 0.5).is_err());
    assert!(StudentTCopula::new(4.0, 1.0).is_err());
}
