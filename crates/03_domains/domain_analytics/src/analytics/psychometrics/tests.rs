use super::*;
use math_memory::OwnedByteArena;
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_3pl_eap_resolves_raw_score_ability_inversion() {
    // Two examinees with the SAME raw score (2/4), but Examinee A answers the two HARD high-a items
    // and misses two easy items, while Examinee B answers two easy items and misses the hard items.
    let items = [
        IrtItem::three_pl(0.7, -1.5, 0.25).unwrap(),
        IrtItem::three_pl(0.7, -1.0, 0.25).unwrap(),
        IrtItem::three_pl(2.4, 1.2, 0.05).unwrap(),
        IrtItem::three_pl(2.6, 1.6, 0.05).unwrap(),
    ];
    let cfg = EapConfig::default();
    let mut arena = OwnedByteArena::with_capacity(eap_workspace_bytes(cfg.num_points));

    let ((est_a, est_b, map_a, map_b), metrics) = VerifiedEngine::run_verified(|| {
        let est_a = score_eap_into(&items, &[false, false, true, true], &cfg, &mut arena).unwrap();
        let est_b = score_eap_into(&items, &[true, true, false, false], &cfg, &mut arena).unwrap();
        let map_a = score_map(&items, &[false, false, true, true], &MapConfig::default()).unwrap();
        let map_b = score_map(&items, &[true, true, false, false], &MapConfig::default()).unwrap();
        (est_a, est_b, map_a, map_b)
    });
    assert_eq!(metrics.heap_allocations, 0);

    assert!(est_a.theta > est_b.theta + 0.5);
    assert!(map_a.theta > map_b.theta + 0.5);
}

#[test]
#[verified_engine::verified]
fn test_fisher_cat_reaches_se_030_in_fewer_items_than_fixed_form_zero_alloc() {
    let mut bank = Vec::new();
    for i in 0..60 {
        let b = -3.0 + (i as f64) * (6.0 / 59.0);
        bank.push(IrtItem::three_pl(2.2, b, 0.10).unwrap());
    }
    let true_theta = 1.1;
    let cat_cfg = CatConfig {
        target_se: 0.30,
        min_items: 3,
        max_items: 25,
        eap: EapConfig::default(),
    };
    let mut arena =
        OwnedByteArena::with_capacity(cat_workspace_bytes(bank.len(), cat_cfg.eap.num_points));
    let mut selected = [0_usize; 25];
    let mut responses = [false; 25];

    let (report, metrics) = VerifiedEngine::run_verified(|| {
        run_cat_session_into(
            &bank,
            &cat_cfg,
            &mut arena,
            &mut selected,
            &mut responses,
            |idx| bank[idx].probability(true_theta) >= 0.5,
        )
        .unwrap()
    });
    assert_eq!(metrics.heap_allocations, 0);

    assert!(report.reached_target_se);
    assert!(report.estimate.standard_error <= 0.30);
    assert!(report.items_administered < 20);
    assert!((report.estimate.theta - true_theta).abs() < 0.6);

    // Compare against a fixed-form subset of the same length taking the first N easy/spread items
    let fixed_len = report.items_administered;
    let fixed_items = &bank[..fixed_len];
    let fixed_resps: Vec<bool> = fixed_items
        .iter()
        .map(|it| it.probability(true_theta) >= 0.5)
        .collect();
    let fixed_est = score_eap_into(fixed_items, &fixed_resps, &cat_cfg.eap, &mut arena).unwrap();
    assert!(report.estimate.standard_error < fixed_est.standard_error);
}

#[test]
#[verified_engine::verified]
fn test_samejima_grm_and_reliability_indices() {
    let grm = GradedResponseItem::new(1.5, &[-1.2, 0.0, 1.2]).unwrap();
    let mut probs = [0.0_f64; 4];
    let (info, metrics) = VerifiedEngine::run_verified(|| {
        grm.category_probabilities_into(0.3, &mut probs).unwrap();
        grm.fisher_information(0.3)
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(info > 0.5);

    let scores = [
        1.0, 1.0, 1.2, 0.9, //
        2.0, 2.1, 1.9, 2.0, //
        3.0, 2.9, 3.1, 3.0, //
        4.0, 4.1, 3.9, 4.0, //
    ];
    let alpha = cronbach_alpha(&scores, 4, 4).unwrap();
    assert!(alpha > 0.99);
    let omega = mcdonald_omega(&[0.8, 0.8, 0.8, 0.8], &[0.36, 0.36, 0.36, 0.36]).unwrap();
    assert!((omega - 0.8767123287671232).abs() < 1e-12);
}
