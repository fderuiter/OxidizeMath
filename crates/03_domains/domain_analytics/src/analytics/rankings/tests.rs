use super::*;
use math_memory::OwnedByteArena;
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_plackett_luce_exact_probability_and_four_way_fisher() {
    let prob = plackett_luce_order_probability(&[4.0, 2.0, 1.2, 0.8], &[0, 1, 2, 3]).unwrap();
    assert!((prob - 0.15).abs() < 1e-12);

    let eq_info = equal_skill_plackett_luce_fisher_diag(4).unwrap();
    assert!((eq_info - 0.4791666666666667).abs() < 1e-12);

    let mut fisher = [0.0_f64; 16];
    let r: [&[usize]; 1] = [&[0, 1, 2, 3]];
    plackett_luce_fisher_into(&[1.0, 1.0, 1.0, 1.0], &r, &mut fisher).unwrap();
    let mean_diag = (fisher[0] + fisher[5] + fisher[10] + fisher[15]) / 4.0;
    assert!((mean_diag - 23.0 / 48.0).abs() < 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_plackett_luce_and_bradley_terry_zero_allocation_mm_and_newton() {
    let r0: &[usize] = &[0, 1, 2, 3];
    let r1: &[usize] = &[0, 2, 1, 3];
    let r2: &[usize] = &[1, 0, 2, 3];
    let r3: &[usize] = &[0, 1, 3, 2];
    let rankings = [r0, r1, r2, r3];
    let cfg = RankingFitConfig {
        max_iterations: 200,
        tolerance: 1e-9,
        ridge: 1e-5,
    };
    let mut arena = OwnedByteArena::with_capacity(plackett_luce_workspace_bytes(4));
    let mut worths_mm = [0.0_f64; 4];
    let mut worths_nt = [0.0_f64; 4];

    let comps = [
        PairwiseComparison::new(0, 1, 3.0).unwrap(),
        PairwiseComparison::new(1, 0, 1.0).unwrap(),
        PairwiseComparison::new(1, 2, 2.0).unwrap(),
        PairwiseComparison::new(2, 1, 1.0).unwrap(),
        PairwiseComparison::new(0, 2, 4.0).unwrap(),
        PairwiseComparison::new(2, 3, 3.0).unwrap(),
        PairwiseComparison::new(3, 2, 1.0).unwrap(),
    ];
    let mut bt_mm = [0.0_f64; 4];
    let mut bt_nt = [0.0_f64; 4];

    let ((rep_mm, rep_nt, bt_rep_mm, bt_rep_nt), metrics) = VerifiedEngine::run_verified(|| {
        let rep_mm =
            fit_plackett_luce_mm_into(4, &rankings, &cfg, &mut arena, &mut worths_mm).unwrap();
        let rep_nt =
            fit_plackett_luce_newton_into(4, &rankings, &cfg, &mut arena, &mut worths_nt).unwrap();
        let bt_rep_mm = fit_bradley_terry_mm_into(4, &comps, &cfg, &mut arena, &mut bt_mm).unwrap();
        let bt_rep_nt =
            fit_bradley_terry_newton_into(4, &comps, &cfg, &mut arena, &mut bt_nt).unwrap();
        (rep_mm, rep_nt, bt_rep_mm, bt_rep_nt)
    });
    assert_eq!(metrics.heap_allocations, 0);

    assert!(rep_mm.converged);
    assert!(rep_nt.converged);
    assert!(bt_rep_mm.converged);
    assert!(bt_rep_nt.converged);
    assert!(worths_mm[0] > worths_mm[1] && worths_mm[1] > worths_mm[3]);
    assert!(worths_nt[0] > worths_nt[1] && worths_nt[1] > worths_nt[3]);
    assert!(bt_mm[0] > bt_mm[1] && bt_mm[1] > bt_mm[2] && bt_mm[2] > bt_mm[3]);
    assert!(bt_nt[0] > bt_nt[1] && bt_nt[1] > bt_nt[2] && bt_nt[2] > bt_nt[3]);
}
