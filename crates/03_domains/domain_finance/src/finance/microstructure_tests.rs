// [cite:quantitative_finance]
use super::*;

#[test]
fn test_limit_order_book_price_time_matching_zero_alloc() {
    let mut lob = LimitOrderBook::try_new(0.05).expect("valid tick");
    let ((filled, vwap), metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        lob.insert_limit(BookSide::Bid, 99.95, 100.0).unwrap();
        lob.insert_limit(BookSide::Bid, 99.90, 200.0).unwrap();
        lob.insert_limit(BookSide::Ask, 100.05, 80.0).unwrap();
        lob.insert_limit(BookSide::Ask, 100.10, 150.0).unwrap();
        assert!((lob.best_bid().unwrap() - 99.95).abs() < 1e-9);
        assert!((lob.best_ask().unwrap() - 100.05).abs() < 1e-9);
        assert!((lob.mid_price().unwrap() - 100.00).abs() < 1e-9);
        lob.execute_market(BookSide::Bid, 100.0).unwrap()
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!((filled - 100.0).abs() < 1e-9);
    let expected_vwap = (80.0 * 100.05 + 20.0 * 100.10) / 100.0;
    assert!((vwap - expected_vwap).abs() < 1e-9);
    assert!((lob.best_ask().unwrap() - 100.10).abs() < 1e-9);
}

#[test]
fn test_avellaneda_stoikov_quotes_skew_against_inventory() {
    let params = AvellanedaStoikovParams {
        risk_aversion: 0.1,
        volatility: 0.25,
        order_arrival_kappa: 1.5,
        horizon: 1.0,
    };
    let flat = avellaneda_stoikov_quotes(&params, 100.0, 0.0, 0.0).unwrap();
    let long = avellaneda_stoikov_quotes(&params, 100.0, 5.0, 0.0).unwrap();
    let short = avellaneda_stoikov_quotes(&params, 100.0, -5.0, 0.0).unwrap();

    assert!((flat.reservation_price - 100.0).abs() < 1e-12);
    assert!(long.reservation_price < flat.reservation_price);
    assert!(short.reservation_price > flat.reservation_price);
    assert!(flat.ask_price > flat.bid_price);
}

#[test]
fn test_hawkes_market_making_and_almgren_chriss_zero_alloc() {
    let as_params = AvellanedaStoikovParams {
        risk_aversion: 0.1,
        volatility: 0.30,
        order_arrival_kappa: 1.5,
        horizon: 10.0,
    };
    let hawkes = HawkesParams::try_new(&[1.2, 1.2], &[0.5, 0.15, 0.15, 0.5], &[2.0; 4])
        .expect("valid 2D Hawkes");
    let mut events = [HawkesEvent {
        time: 0.0,
        dimension: 0,
    }; 256];
    let mut pnl = [0.0_f64; 256];
    let mut inv = [0.0_f64; 256];

    let sim_cfg = MarketMakingSimConfig {
        initial_mid: 100.0,
        price_impact: 0.01,
        seed: 42,
    };
    let (summary, metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        simulate_hawkes_market_making_into(
            &as_params,
            &hawkes,
            &sim_cfg,
            &mut events,
            &mut pnl,
            &mut inv,
        )
        .expect("MM sim")
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(summary.total_arrivals > 5);
    assert!(summary.final_pnl.is_finite());

    let ac_cfg = AlmgrenChrissConfig {
        initial_inventory: 10_000.0,
        horizon_time: 10.0,
        volatility: 0.25,
        risk_aversion: 1e-5,
        temporary_impact: 2e-4,
        max_trade_per_period: f64::INFINITY,
    };
    let mut ac_sched = [0.0_f64; 21];
    let mut h_scratch = [0.0_f64; 4];
    let n_ev = simulate_hawkes_almgren_chriss_into(
        &ac_cfg,
        &hawkes,
        20,
        77,
        &mut events,
        &mut h_scratch,
        &mut ac_sched,
    )
    .expect("AC Hawkes");
    assert!(n_ev > 0);
    assert!((ac_sched[0] - 10_000.0).abs() < 1e-6);
    assert!(ac_sched[20].abs() < 1e-6);
}
