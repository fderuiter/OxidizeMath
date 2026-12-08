// [cite:quantitative_finance]
use super::*;

#[test]
fn test_heston_carr_madan_fft_matches_direct_quadrature_benchmark() {
    let params = HestonParams::try_new(0.04, 2.0, 0.04, 0.5, -0.7).expect("valid Heston");
    let mkt = MarketContext {
        spot: 100.0,
        rate: 0.05,
        dividend_yield: 0.0,
        expiry: 0.5,
    };
    let cfg = CarrMadanConfig {
        fft_size: 2048,
        eta: 0.25,
        alpha: 1.5,
    };
    let strikes = [80.0, 90.0, 100.0, 110.0, 120.0];
    let mut fft_buf = vec![0.0_f64; 2 * cfg.fft_size];
    let mut prices = [0.0_f64; 5];

    let ((), metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        heston_carr_madan_fft_into(&params, &mkt, &strikes, &cfg, &mut fft_buf, &mut prices)
            .expect("Carr-Madan FFT");
    });
    assert_eq!(metrics.heap_allocations, 0);

    for (idx, &k) in strikes.iter().enumerate() {
        let bench = heston_quadrature_call_price(&params, &mkt, k, 1.5, 1025, 120.0);
        assert!(
            (prices[idx] - bench).abs() < 0.05,
            "K={k}: FFT={}, quad={bench}",
            prices[idx]
        );
    }

    let mut ivs = [0.0_f64; 5];
    heston_smile_iv_into(&mkt, &strikes, &prices, &mut ivs);
    assert!(
        ivs[0] > ivs[2],
        "negative rho should produce downward equity skew"
    );
    for &iv in &ivs {
        assert!(iv.is_finite() && iv > 0.05 && iv < 0.80);
    }
}

#[test]
fn test_sabr_atm_and_skew_behavior() {
    let params = SabrParams::try_new(0.20, 1.0, -0.60, 0.50).expect("valid SABR");
    let atm = sabr_implied_volatility(&params, 100.0, 100.0, 0.5).expect("ATM");
    let low_k = sabr_implied_volatility(&params, 100.0, 85.0, 0.5).expect("low strike");
    let high_k = sabr_implied_volatility(&params, 100.0, 115.0, 0.5).expect("high strike");
    assert!((atm - 0.20).abs() < 0.02);
    assert!(low_k > atm);
    assert!(high_k.is_finite() && high_k > 0.0);
}
