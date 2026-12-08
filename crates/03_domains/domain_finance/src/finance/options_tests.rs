// [cite:quantitative_finance]
use super::*;
use crate::finance::black_scholes::black_scholes_merton;

#[test]
fn test_crr_american_early_exercise_bounds_and_european_convergence() {
    let params = BlackScholesParams::new(100.0, 105.0, 0.05, 0.25, 1.0).expect("valid BSM");
    let bsm = black_scholes_merton(&params);
    let mut scratch = [0.0_f64; 257];

    let euro_put = crr_binomial_price_into(
        &params,
        OptionType::Put,
        ExerciseStyle::European,
        256,
        &mut scratch,
    )
    .expect("euro put");
    let amer_put = crr_binomial_price_into(
        &params,
        OptionType::Put,
        ExerciseStyle::American,
        256,
        &mut scratch,
    )
    .expect("amer put");

    assert!((euro_put - bsm.put.price).abs() < 0.05);
    assert!(amer_put > euro_put);
    assert!(amer_put >= bsm.put.price);
    assert!(amer_put >= (params.strike() - params.spot()).max(0.0));

    let amer_call = crr_binomial_price_into(
        &params,
        OptionType::Call,
        ExerciseStyle::American,
        256,
        &mut scratch,
    )
    .expect("amer call");
    assert!((amer_call - bsm.call.price).abs() < 0.05);
}

#[test]
fn test_barrier_in_out_parity_all_regimes() {
    let params = BlackScholesParams::with_dividend_yield(100.0, 100.0, 0.05, 0.02, 0.25, 1.0)
        .expect("valid BSM");
    let bsm = black_scholes_merton(&params);

    for (opt_type, vanilla) in [
        (OptionType::Call, bsm.call.price),
        (OptionType::Put, bsm.put.price),
    ] {
        let d_out = barrier_option_price(&params, opt_type, 85.0, BarrierType::DownAndOut).unwrap();
        let d_in = barrier_option_price(&params, opt_type, 85.0, BarrierType::DownAndIn).unwrap();
        assert!((d_out + d_in - vanilla).abs() < 1e-10);
        assert!(d_out >= 0.0 && d_in >= 0.0);

        let u_out = barrier_option_price(&params, opt_type, 120.0, BarrierType::UpAndOut).unwrap();
        let u_in = barrier_option_price(&params, opt_type, 120.0, BarrierType::UpAndIn).unwrap();
        assert!((u_out + u_in - vanilla).abs() < 1e-10);
        assert!(u_out >= 0.0 && u_in >= 0.0);
    }
}

#[test]
fn test_geometric_asian_below_vanilla_and_put_call_parity() {
    let params = BlackScholesParams::new(100.0, 100.0, 0.05, 0.20, 1.0).expect("valid");
    let bsm = black_scholes_merton(&params);
    let call_g = geometric_asian_price(&params, OptionType::Call);
    let put_g = geometric_asian_price(&params, OptionType::Put);
    assert!(call_g > 0.0 && call_g < bsm.call.price);
    assert!(put_g > 0.0 && put_g < bsm.put.price);

    let b_g: f64 = 0.5 * (0.05 - 0.20 * 0.20 / 6.0);
    let lhs = call_g - put_g;
    let rhs = 100.0 * ((b_g - 0.05) * 1.0).exp() - 100.0 * (-0.05_f64).exp();
    assert!((lhs - rhs).abs() < 1e-10);
}

#[test]
fn test_options_zero_allocation_verified() {
    let params = BlackScholesParams::new(100.0, 100.0, 0.05, 0.20, 1.0).expect("valid");
    let mut scratch = [0.0_f64; 65];
    let (price, metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        let p1 = crr_binomial_price_into(
            &params,
            OptionType::Put,
            ExerciseStyle::American,
            64,
            &mut scratch,
        )
        .expect("CRR");
        let p2 = barrier_option_price(&params, OptionType::Call, 85.0, BarrierType::DownAndOut)
            .expect("barrier");
        let p3 = geometric_asian_price(&params, OptionType::Call);
        p1 + p2 + p3
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(price > 0.0 && price.is_finite());
}
