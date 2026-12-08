// [cite:quantitative_finance]
use super::*;

#[test]
fn test_hybrid_volterra_convolution_zero_allocation_and_matches_direct_sum() {
    let hurst = 0.10;
    let steps = 32;
    let dt = 0.25 / (steps as f64);
    let mut dw = [0.0_f64; 32];
    let mut dw_sing = [0.0_f64; 32];
    for i in 0..steps {
        dw[i] = ((i as f64) * 0.37).sin() * dt.sqrt();
        dw_sing[i] = ((i as f64) * 0.21).cos() * dt.powf(hurst);
    }
    let mut fft_a = vec![0.0_f64; volterra_fft_buf_len(steps)];
    let mut fft_b = vec![0.0_f64; volterra_fft_buf_len(steps)];
    let mut out = [0.0_f64; 32];

    let ((), metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        hybrid_volterra_convolve_into(hurst, dt, &dw, &dw_sing, &mut fft_a, &mut fft_b, &mut out)
            .expect("hybrid volterra FFT");
    });
    assert_eq!(metrics.heap_allocations, 0);

    let two_h = 2.0 * hurst;
    let scale = two_h.sqrt();
    let dt_pow = dt.powf(hurst - 0.5);
    for i in 0..steps {
        let mut direct = dw_sing[i];
        for k in 1..=i {
            let kf = k as f64;
            let bk = (((kf + 1.0).powf(two_h) - kf.powf(two_h)) / two_h).sqrt() * dt_pow;
            direct += bk * dw[i - k];
        }
        let expected = scale * direct;
        assert!(
            (out[i] - expected).abs() < 1e-11,
            "mismatch at step {i}: got {}, expected {expected}",
            out[i]
        );
    }
}

#[test]
fn test_rough_bergomi_reproduces_power_law_short_expiry_skew() {
    let params = RoughBergomiParams::try_new(0.04, 1.4, -0.75, 0.10).expect("valid rBergomi");
    let steps = 32;
    let mut dw = [0.0_f64; 32];
    let mut dw_sing = [0.0_f64; 32];
    let mut volterra = [0.0_f64; 32];
    let mut fft_a = vec![0.0_f64; volterra_fft_buf_len(steps)];
    let mut fft_b = vec![0.0_f64; volterra_fft_buf_len(steps)];
    let mut ws = RoughVolWorkspace {
        dw: &mut dw,
        dw_sing: &mut dw_sing,
        volterra: &mut volterra,
        fft_a: &mut fft_a,
        fft_b: &mut fft_b,
    };

    let cfg_short = RoughSmileConfig {
        spot: 100.0,
        rate: 0.02,
        expiry: 0.05,
        steps,
        paths: 128,
        seed: 101,
    };
    let cfg_long = RoughSmileConfig {
        expiry: 1.00,
        ..cfg_short
    };
    let skew_short = rough_bergomi_atm_skew(&params, &cfg_short, &mut ws).expect("short skew");
    let skew_long = rough_bergomi_atm_skew(&params, &cfg_long, &mut ws).expect("long skew");

    assert!(skew_short.is_finite() && skew_long.is_finite());
    assert!(
        skew_short > skew_long * 2.0,
        "rough H=0.10 must steepen short-expiry skew: short={skew_short}, long={skew_long}"
    );
}
