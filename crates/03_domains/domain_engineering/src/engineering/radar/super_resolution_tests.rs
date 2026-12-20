//! Unit tests for `MusicEstimator` subspace caching, Bluestein/direct parity, and CZT plan reuse.

use super::*;
use std::f64::consts::PI;

#[test]
#[verified_engine::verified]
fn test_music_estimator_caches_and_invalidates_subspace() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MusicEstimator>();

    let (n, m, p) = (16, 6, 2);
    let mut est = MusicEstimator::new(n, m, p).unwrap();
    let factor = (4.0 * PI * 4.0e9) / (3.0e8 * n as f64);
    for snap_idx in 0..m {
        let chirp: Vec<Complex<f64>> = (0..n)
            .map(|k| {
                let ph1 = factor * 0.75 * k as f64 + 0.4 * snap_idx as f64;
                let ph2 = factor * 1.45 * k as f64 + 0.9 * snap_idx as f64;
                Complex::new(ph1.cos() + ph2.cos(), ph1.sin() + ph2.sin())
            })
            .collect();
        est.add_snapshot(&chirp).unwrap();
    }
    assert!(est.cached_subspace.get().is_none());

    let s1 = est.compute_spectrum(0.2, 2.0, 0.05, 4.0e9, 3.0e8).unwrap();
    let ptr1 = est.cached_subspace.get().unwrap() as *const CompactSubspace;
    let s2 = est.compute_spectrum(0.2, 2.0, 0.05, 4.0e9, 3.0e8).unwrap();
    let ptr2 = est.cached_subspace.get().unwrap() as *const CompactSubspace;
    assert_eq!(ptr1, ptr2);
    assert_eq!(s1, s2);

    let new_chirp: Vec<Complex<f64>> = (0..n)
        .map(|k| {
            let ph = factor * 1.10 * k as f64;
            Complex::new(ph.cos(), ph.sin())
        })
        .collect();
    est.add_snapshot(&new_chirp).unwrap();
    assert!(est.cached_subspace.get().is_none());
    let _ = est.compute_spectrum(0.2, 2.0, 0.05, 4.0e9, 3.0e8).unwrap();
    assert!(est.cached_subspace.get().is_some());
}

fn build_estimator(
    n: usize,
    snapshots: usize,
    targets: &[f64],
    num_targets: usize,
    bandwidth: f64,
    c: f64,
) -> MusicEstimator {
    let mut est = MusicEstimator::new(n, snapshots, num_targets).unwrap();
    let factor = (4.0 * PI * bandwidth) / (c * n as f64);
    for m in 0..snapshots {
        let chirp: Vec<Complex<f64>> = (0..n)
            .map(|k| {
                let mut acc = Complex::new(0.0, 0.0);
                for (t_idx, &r_target) in targets.iter().enumerate() {
                    let ph = factor * r_target * k as f64
                        + 0.37 * (m as f64 + 1.0) * (t_idx as f64 + 1.0);
                    acc += Complex::new(ph.cos(), ph.sin());
                }
                let bg = 0.71 * (m as f64 + 1.0) * (k as f64 + 1.0);
                acc + Complex::new(bg.cos(), bg.sin()) * 0.05
            })
            .collect();
        est.add_snapshot(&chirp).unwrap();
    }
    est
}

#[test]
#[verified_engine::verified]
fn test_bluestein_autocorr_matches_direct_across_subspace_regimes() {
    let (bandwidth, c) = (4.0e9, 3.0e8);
    // (n, snapshots, num_targets, targets):
    // 1. Single-target signal-complement (P = 1 < N - P = 15)
    // 2. Multi-target signal-complement (P = 3 < N - P = 29)
    // 3. Noise-subspace (P = 7 > N - P = 5)
    // 4. Balanced tie-breaker (P = 6 == N - P = 6)
    let cases: &[(usize, usize, usize, &[f64])] = &[
        (16, 10, 1, &[1.15]),
        (32, 14, 3, &[0.55, 1.35, 2.25]),
        (12, 14, 7, &[0.4, 0.9, 1.4, 1.9]),
        (12, 14, 6, &[0.6, 1.7, 2.1]),
    ];

    for &(n, m, p, targets) in cases {
        let est = build_estimator(n, m, targets, p, bandwidth, c);
        let subspace = est.extract_compact_subspace().unwrap();
        let params = RangeSweepParams {
            start_range: 0.2,
            end_range: 2.5,
            step_range: 0.02,
            bandwidth,
            c,
        };
        let steps = ((params.end_range - params.start_range) / params.step_range).round() as usize;
        let num_bins = steps + 1;
        let factor = (4.0 * PI * bandwidth) / (c * n as f64);

        let direct = subspace.evaluate_range_sweep_direct(&params, steps, factor);
        let bluestein = subspace
            .evaluate_range_sweep_bluestein(&params, num_bins, factor, &est.cached_czt)
            .expect("Bluestein sweep must succeed");
        assert_eq!(bluestein.len(), direct.len());
        for (&(r_b, p_b), &(r_d, p_d)) in bluestein.iter().zip(direct.iter()) {
            assert_eq!(r_b.to_bits(), r_d.to_bits());
            let rel_err = (p_b - p_d).abs() / p_d.max(1.0);
            assert!(
                rel_err < 1.0e-10,
                "Mismatch for n={n}, p={p} at r={r_b}: bluestein={p_b}, direct={p_d}, rel_err={rel_err}"
            );
        }
    }
}

#[test]
#[verified_engine::verified]
fn test_music_estimator_reuses_and_rebuilds_cached_czt_plan() {
    let est = build_estimator(32, 10, &[0.8, 1.6], 2, 4.0e9, 3.0e8);
    assert!(est.cached_czt.lock().unwrap().is_none());

    let s1 = est.compute_spectrum(0.0, 2.0, 0.05, 4.0e9, 3.0e8).unwrap();
    let ptr1 = est
        .cached_czt
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .czt_out
        .as_ptr();
    let s2 = est.compute_spectrum(0.0, 2.0, 0.05, 4.0e9, 3.0e8).unwrap();
    let ptr2 = est
        .cached_czt
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .czt_out
        .as_ptr();
    assert_eq!(ptr1, ptr2);
    assert_eq!(s1, s2);

    // Changing grid step invalidates and rebuilds the cached CZT plan cleanly
    let s3 = est.compute_spectrum(0.0, 2.0, 0.02, 4.0e9, 3.0e8).unwrap();
    assert_eq!(s3.len(), 101);
    assert_eq!(
        est.cached_czt
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .key
            .num_bins,
        101
    );
}
