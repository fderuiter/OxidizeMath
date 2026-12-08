// [cite:quantitative_finance]
use super::*;
use crate::finance::black_scholes::black_scholes_merton;

#[test]
fn test_implied_vol_recovers_deep_otm_and_itm_strikes_without_errors() {
    let cfg = ImpliedVolConfig::default();
    let spot = 100.0;
    let rate = 0.04;
    let q = 0.01;
    let t = 0.25;

    for &true_vol in &[0.08, 0.20, 0.45, 0.90] {
        for &strike in &[60.0, 80.0, 100.0, 125.0, 150.0, 180.0] {
            let params =
                BlackScholesParams::with_dividend_yield(spot, strike, rate, q, true_vol, t)
                    .expect("valid BSM params");
            let pair = black_scholes_merton(&params);

            for (option_type, price) in [
                (OptionType::Call, pair.call.price),
                (OptionType::Put, pair.put.price),
            ] {
                if price < 1e-11 {
                    continue;
                }
                let contract = OptionContract {
                    spot,
                    strike,
                    rate,
                    dividend_yield: q,
                    time_to_expiry: t,
                    option_type,
                };
                let res = implied_volatility_halley_brent(price, &contract, &cfg).unwrap_or_else(
                    |e| {
                        panic!(
                            "IV failed for K={strike}, vol={true_vol}, type={option_type:?}, price={price}: {e}"
                        )
                    },
                );
                assert!(res.volatility > 0.0 && res.volatility.is_finite());
                assert!(
                    (res.volatility - true_vol).abs() < 1e-5 || res.price_error < 1e-9,
                    "K={strike}, true={true_vol}, got={}, err={}",
                    res.volatility,
                    res.price_error
                );
            }
        }
    }
}

#[test]
fn test_implied_vol_rejects_arbitrage_and_bad_brackets() {
    let cfg = ImpliedVolConfig::default();
    let contract = OptionContract {
        spot: 100.0,
        strike: 100.0,
        rate: 0.05,
        dividend_yield: 0.0,
        time_to_expiry: 1.0,
        option_type: OptionType::Call,
    };
    assert!(implied_volatility_halley_brent(-1.0, &contract, &cfg).is_err());
    assert!(implied_volatility_halley_brent(120.0, &contract, &cfg).is_err());
    let bad_cfg = ImpliedVolConfig {
        min_vol: -0.1,
        max_vol: 2.0,
        ..cfg
    };
    assert!(implied_volatility_halley_brent(10.0, &contract, &bad_cfg).is_err());
}

#[test]
fn test_implied_vol_zero_allocation_verified() {
    let cfg = ImpliedVolConfig::default();
    let params = BlackScholesParams::new(100.0, 130.0, 0.05, 0.30, 0.5).expect("valid");
    let price = black_scholes_merton(&params).call.price;
    let contract = OptionContract {
        spot: 100.0,
        strike: 130.0,
        rate: 0.05,
        dividend_yield: 0.0,
        time_to_expiry: 0.5,
        option_type: OptionType::Call,
    };

    let (res, metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        implied_volatility_halley_brent(price, &contract, &cfg).expect("converged IV")
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!((res.volatility - 0.30).abs() < 1e-8);
}
