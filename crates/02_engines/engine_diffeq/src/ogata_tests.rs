// [cite:engine_diffeq]
use super::*;
use crate::OxidizeRng;

#[test]
fn test_ogata_thinning_matches_stationary_hawkes_rate_within_1_percent() {
    let mu = [0.5_f64];
    let alpha = [0.8_f64];
    let beta = [1.6_f64];
    let params = HawkesParams::try_new(&mu, &alpha, &beta).expect("valid 1D Hawkes");
    let expected_rate = params.univariate_stationary_rate().expect("subcritical");
    assert!((expected_rate - 1.0).abs() < 1e-12);
    assert!((params.max_branching_row_sum() - 0.5).abs() < 1e-12);

    let horizon = 500.0;
    let burn_in = 40.0;
    let window = horizon - burn_in;
    let mut rng = OxidizeRng::new(202_607);
    let mut scratch = [0.0_f64; 1];
    let mut events = [HawkesEvent {
        time: 0.0,
        dimension: 0,
    }; 2048];

    let runs = 300usize;
    let mut total_events = 0usize;
    for _ in 0..runs {
        let n = OgataThinningSolver::try_simulate_into(
            &params,
            horizon,
            &mut rng,
            &mut scratch,
            &mut events,
        )
        .expect("ogata sim");
        for w in events[..n].windows(2) {
            assert!(w[1].time >= w[0].time);
        }
        total_events += events[..n].iter().filter(|e| e.time > burn_in).count();
    }
    let empirical_rate = (total_events as f64) / ((runs as f64) * window);
    let rel_err = (empirical_rate - expected_rate).abs() / expected_rate;
    assert!(
        rel_err < 0.01,
        "expected stationary rate {expected_rate}, got {empirical_rate} (rel_err={rel_err:.4})"
    );
}

#[test]
fn test_ogata_multivariate_bivariate_hawkes() {
    let mu = [0.6_f64, 0.4];
    let alpha = [0.5, 0.2, 0.2, 0.5];
    let beta = [2.0, 2.0, 2.0, 2.0];
    let params = HawkesParams::try_new(&mu, &alpha, &beta).expect("valid 2D Hawkes");
    assert_eq!(params.dim(), 2);
    assert!(params.max_branching_row_sum() < 1.0);

    let mut rng = OxidizeRng::new(12345);
    let mut scratch = [0.0_f64; 4];
    let mut events = [HawkesEvent {
        time: 0.0,
        dimension: 0,
    }; 512];
    let count =
        OgataThinningSolver::try_simulate_into(&params, 50.0, &mut rng, &mut scratch, &mut events)
            .expect("2D Hawkes sim");
    assert!(count > 10);
    let mut seen_0 = false;
    let mut seen_1 = false;
    for ev in &events[..count] {
        assert!(ev.time > 0.0 && ev.time <= 50.0);
        if ev.dimension == 0 {
            seen_0 = true;
        } else if ev.dimension == 1 {
            seen_1 = true;
        }
    }
    assert!(seen_0 && seen_1);
}

#[test]
fn test_ogata_parameter_validation() {
    assert!(HawkesParams::try_new(&[], &[], &[]).is_err());
    assert!(HawkesParams::try_new(&[0.0], &[0.5], &[1.0]).is_err());
    assert!(HawkesParams::try_new(&[0.5], &[-0.1], &[1.0]).is_err());
    assert!(HawkesParams::try_new(&[0.5], &[0.1], &[0.0]).is_err());
    let params = HawkesParams::try_new(&[0.5], &[0.2], &[1.0]).expect("valid");
    let mut rng = OxidizeRng::new(7);
    let mut scratch = [0.0_f64; 1];
    let mut events = [HawkesEvent {
        time: 0.0,
        dimension: 0,
    }; 16];
    assert!(
        OgataThinningSolver::try_simulate_into(&params, -1.0, &mut rng, &mut scratch, &mut events)
            .is_err()
    );
    assert!(
        OgataThinningSolver::try_simulate_into(&params, 10.0, &mut rng, &mut [], &mut events)
            .is_err()
    );
}

#[cfg(feature = "std")]
#[test]
fn test_ogata_zero_allocation_verified() {
    let params = HawkesParams::try_new(&[0.5, 0.5], &[0.4, 0.1, 0.1, 0.4], &[2.0; 4])
        .expect("valid 2D Hawkes");
    let mut rng = OxidizeRng::new(42);
    let mut scratch = [0.0_f64; 4];
    let mut events = [HawkesEvent {
        time: 0.0,
        dimension: 0,
    }; 256];

    let (count, metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        OgataThinningSolver::try_simulate_into(&params, 20.0, &mut rng, &mut scratch, &mut events)
            .expect("zero-alloc Ogata")
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(count > 0);
}
