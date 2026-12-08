//! Integration tests for `domain_finance` modules.

#[cfg(test)]
mod kelly_tests {
    use domain_finance::finance::kelly::{Odds, UnitInterval, expected_value, kelly_fraction};

    #[test]
    #[verified_engine::verified]
    fn test_kelly_positive_edge() {
        let p = UnitInterval::new(0.55).unwrap();
        let odds = Odds::new(2.0).unwrap();

        let ev = expected_value(&p, &odds);
        assert!(ev > 0.0);

        let kelly = kelly_fraction(&p, &odds).unwrap();
        assert!(kelly.value() > 0.0);
        assert!(kelly.value() < 1.0);
        println!("Kelly: Optimal fraction = {:.3}", kelly.value());
    }
}
