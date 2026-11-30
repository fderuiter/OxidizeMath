use super::*;
use crate::pure_math::statistics::monte_carlo::MonteCarloError;
use math_rng::sample_closed_open;
use oxidize_core::rng::OxidizeRng;
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_halton_validation_and_radical_inverse() {
    assert_eq!(
        HaltonSequence::new(0).unwrap_err(),
        MonteCarloError::InvalidDimension {
            dimension: 0,
            max_dimension: MAX_HALTON_DIM,
        }
    );
    assert_eq!(
        HaltonSequence::new(MAX_HALTON_DIM + 1).unwrap_err(),
        MonteCarloError::InvalidDimension {
            dimension: MAX_HALTON_DIM + 1,
            max_dimension: MAX_HALTON_DIM,
        }
    );
    assert_eq!(
        HaltonSequence::with_bases(&[2, 4]).unwrap_err(),
        MonteCarloError::InvalidBase { base: 4 }
    );

    assert!((radical_inverse(1, 2) - 0.5).abs() < 1e-15);
    assert!((radical_inverse(2, 2) - 0.25).abs() < 1e-15);
    assert!((radical_inverse(3, 2) - 0.75).abs() < 1e-15);
    assert!((radical_inverse(1, 3) - (1.0 / 3.0)).abs() < 1e-15);
}

#[test]
#[verified_engine::verified]
fn test_sobol_incremental_matches_direct_point_at_across_32d() {
    let mut seq = SobolSequence::new(MAX_SOBOL_DIM).expect("valid 32D Sobol");
    let mut stepped = [0.0; MAX_SOBOL_DIM];
    let mut direct = [0.0; MAX_SOBOL_DIM];

    for idx in 0..256_u32 {
        seq.next_point(&mut stepped).expect("stepped point");
        seq.point_at(idx, &mut direct).expect("direct point");
        for d in 0..MAX_SOBOL_DIM {
            assert!(
                stepped[d] > 0.0 && stepped[d] < 1.0,
                "coordinate out of (0, 1): {}",
                stepped[d]
            );
            assert!(
                (stepped[d] - direct[d]).abs() < 1e-15,
                "mismatch at idx={idx}, dim={d}: {} vs {}",
                stepped[d],
                direct[d]
            );
        }
    }
}

#[test]
#[verified_engine::verified]
fn test_qmc_zero_allocation_hot_loop_under_verified_allocator() {
    let mut halton = HaltonSequence::new(8).expect("8D Halton");
    let mut sobol = SobolSequence::new(8).expect("8D Sobol");
    let mut rng = OxidizeRng::new(12345);
    let mut buf = [0.0_f64; 8];

    let (sum, _) = VerifiedEngine::run_verified(|| {
        halton.apply_cranley_patterson_shift(&mut rng);
        sobol.apply_cranley_patterson_shift(&mut rng);
        let mut acc = 0.0;
        for _ in 0..512 {
            halton.next_point(&mut buf).expect("halton step");
            acc += buf[0] + buf[7];
            sobol.next_point(&mut buf).expect("sobol step");
            acc += buf[0] + buf[7];
        }
        acc
    });
    assert!(sum.is_finite() && sum > 0.0);
}

#[test]
#[verified_engine::verified]
fn test_halton_and_sobol_beat_iid_rmse_on_smooth_5d_integral() {
    // Exact integral of prod_{j=1}^5 (1 + (u_j - 0.5)) over [0, 1]^5 is 1.0;
    // test f(u) = sum_{j=1}^5 exp(u_j) with exact integral 5 * (e - 1).
    let exact = 5.0 * (std::f64::consts::E - 1.0);
    let budget = 256_usize;
    let trials = 32_usize;
    let mut halton = HaltonSequence::new(5).expect("5D Halton");
    let mut sobol = SobolSequence::new(5).expect("5D Sobol");
    let mut pt = [0.0_f64; 5];

    let mut iid_sq = 0.0;
    let mut halton_sq = 0.0;
    let mut sobol_sq = 0.0;

    for t in 0..trials {
        let mut rng = OxidizeRng::new(9000 + t as u64);
        let mut iid_sum = 0.0;
        for _ in 0..budget {
            let mut val = 0.0;
            for _ in 0..5 {
                let u: f64 = sample_closed_open(&mut rng);
                val += u.exp();
            }
            iid_sum += val;
        }
        iid_sq += (iid_sum / (budget as f64) - exact).powi(2);

        halton.apply_cranley_patterson_shift(&mut rng);
        let mut h_sum = 0.0;
        for _ in 0..budget {
            halton.next_point(&mut pt).unwrap();
            h_sum += pt.iter().map(|u| u.exp()).sum::<f64>();
        }
        halton_sq += (h_sum / (budget as f64) - exact).powi(2);

        sobol.apply_cranley_patterson_shift(&mut rng);
        let mut s_sum = 0.0;
        for _ in 0..budget {
            sobol.next_point(&mut pt).unwrap();
            s_sum += pt.iter().map(|u| u.exp()).sum::<f64>();
        }
        sobol_sq += (s_sum / (budget as f64) - exact).powi(2);
    }

    let iid_rmse = (iid_sq / trials as f64).sqrt();
    let halton_rmse = (halton_sq / trials as f64).sqrt();
    let sobol_rmse = (sobol_sq / trials as f64).sqrt();
    assert!(
        halton_rmse < iid_rmse * 0.4,
        "Halton RMSE {halton_rmse} should beat IID RMSE {iid_rmse}"
    );
    assert!(
        sobol_rmse < iid_rmse * 0.3,
        "Sobol RMSE {sobol_rmse} should beat IID RMSE {iid_rmse}"
    );
}

#[test]
#[verified_engine::verified]
fn test_pure_math_sequences_seek_and_reset_index_match_point_at() {
    let mut rng = OxidizeRng::new(0x5EED_CAFE);
    let mut sobol = SobolSequence::new(64)
        .expect("64D Sobol")
        .with_scramble_seed(Some(17));
    let mut nied = NiederreiterSequence::new(64).expect("64D Niederreiter");
    let mut halton = HaltonSequence::new(64).expect("64D Halton");
    sobol.apply_cranley_patterson_shift(&mut rng);
    nied.apply_cranley_patterson_shift(&mut rng);
    halton.apply_cranley_patterson_shift(&mut rng);

    let mut stepped = [0.0_f64; 64];
    let mut direct = [0.0_f64; 64];
    for k in 0..=2048_u32 {
        sobol.reset_index(k);
        sobol.next_point(&mut stepped).expect("sobol step");
        sobol.point_at(k, &mut direct).expect("sobol direct");
        assert_eq!(stepped, direct, "Sobol reset_index({k}) mismatch");

        nied.reset_index(k as u64);
        nied.next_point(&mut stepped).expect("nied step");
        nied.point_at(k as u64, &mut direct).expect("nied direct");
        assert_eq!(stepped, direct, "Niederreiter reset_index({k}) mismatch");

        let hk = (k as u64).max(1);
        halton.reset_index(hk);
        halton.next_point(&mut stepped).expect("halton step");
        halton.point_at(hk, &mut direct).expect("halton direct");
        assert_eq!(stepped, direct, "Halton reset_index({hk}) mismatch");
    }
}

#[test]
#[verified_engine::verified]
fn test_sobol_advances_across_u32_max_and_niederreiter_unscrambled_matches_view() {
    let mut sobol = SobolSequence::new(64)
        .expect("64D Sobol")
        .with_scramble_seed(Some(math_rng::BASE_SEED));
    let start = (u32::MAX as u64) - 1;
    let mut stepped = [0.0_f64; 64];
    let mut direct = [0.0_f64; 64];
    let (_, _) = VerifiedEngine::run_verified(|| {
        sobol.seek(start);
        for offset in 0..4_u64 {
            let expected_idx = start + offset;
            assert_eq!(sobol.index_u64(), expected_idx);
            sobol.next_point(&mut stepped).expect("sobol u64 step");
            sobol
                .point_at_u64(expected_idx, &mut direct)
                .expect("sobol u64 direct");
            assert_eq!(
                stepped, direct,
                "mismatch across u32::MAX at {expected_idx}"
            );
        }
    });
    assert_eq!(sobol.index_u64(), (1_u64 << 32) + 2);

    let mut nied_unscr = NiederreiterSequence::new(64)
        .expect("64D Niederreiter")
        .unscrambled();
    let mut v_st = [0_u64; 64];
    let mut v_sh = [0.0_f64; 64];
    let mut view_unscr = NiederreiterView::new(64, &mut v_st, &mut v_sh).expect("64D view");
    nied_unscr.seek(1_u64 << 32);
    view_unscr.seek(1_u64 << 32);
    for _ in 0..4 {
        nied_unscr.next_point(&mut stepped).expect("seq step");
        view_unscr.next_point(&mut direct).expect("view step");
        assert_eq!(stepped, direct);
    }
}

// [cite:clinical_trials_statistics]
