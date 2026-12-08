use super::*;
use math_memory::{OwnedByteArena, padded_slice_bytes};
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_burrows_delta_beats_raw_euclidean_under_scale_skew_zero_alloc() {
    // Feature 0 is a noisy high-frequency function word ("the", variance ~ 100);
    // Features 1..4 are subtle lower-frequency authorial markers where Author 0 matches Query.
    let candidates = [
        // Author 0 (true author of query, slightly different "the" frequency)
        0.140, 0.012, 0.008, 0.004, 0.009, //
        // Author 1 (matches "the" closely, diverges on all 4 stylistic markers)
        0.100, 0.002, 0.001, 0.015, 0.001, //
        // Author 2 (outgroup)
        0.060, 0.006, 0.014, 0.009, 0.005, //
    ];
    let query = [0.105, 0.012, 0.008, 0.004, 0.009];
    let mut arena = OwnedByteArena::with_capacity(burrows_delta_workspace_bytes(5));

    let (res, metrics) = VerifiedEngine::run_verified(|| {
        attribute_burrows_delta_into(&candidates, 3, 5, &query, &mut arena).unwrap()
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(res.best_author, 0);
    assert!(res.min_delta < res.runner_up_delta);

    // Raw Euclidean distance is fooled by Feature 0's raw scale and picks Author 1 instead of Author 0
    let euclid_0: f64 = (0..5).map(|j| (candidates[j] - query[j]).powi(2)).sum();
    let euclid_1: f64 = (0..5).map(|j| (candidates[5 + j] - query[j]).powi(2)).sum();
    assert!(euclid_1 < euclid_0);
}

#[test]
#[verified_engine::verified]
fn test_zipf_mandelbrot_beats_pure_zipf_and_yules_k_ngrams_zero_alloc() {
    let ranks = [1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 20.0, 40.0, 80.0];
    let freqs: [f64; 10] = ranks.map(|r| 2500.0 / (r + 3.2_f64).powf(1.25));

    let ((pure, zm, k), metrics) = VerifiedEngine::run_verified(|| {
        let pure = fit_pure_zipf(&ranks, &freqs).unwrap();
        let zm = fit_zipf_mandelbrot(&ranks, &freqs).unwrap();
        let k = yules_k(&[12, 6, 4, 2, 1, 1, 1]).unwrap();
        (pure, zm, k)
    });
    assert_eq!(metrics.heap_allocations, 0);

    assert!(zm.log_rmse < pure.log_rmse * 0.05);
    assert!((zm.exponent_s - 1.25).abs() < 1e-4);
    assert!((zm.shift_q - 3.2).abs() < 1e-3);
    assert!(k > 0.0);

    let mut arena =
        OwnedByteArena::with_capacity(2 * padded_slice_bytes::<f64>(64).unwrap_or(0) + 64);
    let candidates = [
        "the quick brown fox jumps over the lazy dog in winter",
        "quantum mechanics describes wavefunctions and eigenvalues in hilbert space",
    ];
    let query = "the quick brown fox leaps over the lazy hound in winter";
    let mut word_hist = [0.0_f64; 32];
    let ((best, sim, wcount), metrics2) = VerifiedEngine::run_verified(|| {
        let (best, sim) =
            attribute_text_ngrams_into(&candidates, query, 3, 64, &mut arena).unwrap();
        let wcount = count_word_ngrams_into(query, 2, &mut word_hist).unwrap();
        (best, sim, wcount)
    });
    assert_eq!(metrics2.heap_allocations, 0);
    assert_eq!(best, 0);
    assert!(sim > 0.5);
    assert_eq!(wcount, 10);
}
