use super::*;
use crate::ai::lorahub::strategies::CombinationStrategy;
use approx::assert_relative_eq;
use std::sync::atomic::{AtomicUsize, Ordering};

fn sample_ensemble() -> (LoraEnsemble, LoraStateDict) {
    let mut m0 = LoraStateDict::new();
    m0.insert(
        "q_proj".to_string(),
        DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]),
    );
    let mut m1 = LoraStateDict::new();
    m1.insert(
        "q_proj".to_string(),
        DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]),
    );
    let mut m2 = LoraStateDict::new();
    m2.insert(
        "q_proj".to_string(),
        DMatrix::from_row_slice(2, 2, &[0.5, -0.5, 0.5, -0.5]),
    );

    // Target = 0.6 * m0 - 0.3 * m1 + 0.0 * m2
    let mut target = LoraStateDict::new();
    target.insert(
        "q_proj".to_string(),
        DMatrix::from_row_slice(2, 2, &[0.6, -0.3, -0.3, 0.6]),
    );
    (LoraEnsemble::new(vec![m0, m1, m2]), target)
}

#[test]
fn test_lora_ensemble_nelder_mead_and_fista_recover_sparse_weights() {
    let (ensemble, target) = sample_ensemble();
    let cfg = LoraWeightOptConfig::default();

    let fista_res = ensemble
        .optimize_weights_fista(&target, 0.02, &cfg)
        .expect("FISTA LoRA weights");
    assert!(fista_res.converged);
    assert_relative_eq!(fista_res.weights[2], 0.0, epsilon = 1e-6);
    assert_relative_eq!(fista_res.weights[0], 0.6 - 0.02 / 6.0, epsilon = 1e-4);
    assert_relative_eq!(fista_res.weights[1], -0.3 + 0.02 / 6.0, epsilon = 1e-4);
    let target_mat_fista = target.get("q_proj").unwrap();
    let comb_mat = fista_res.combined.get("q_proj").unwrap();
    let expected_obj = ensemble.evaluate_objective(
        &fista_res.weights,
        0.5 * (comb_mat - target_mat_fista).norm_squared(),
        0.02,
    );
    assert_relative_eq!(fista_res.objective, expected_obj, epsilon = 1e-10);

    let target_mat = target.get("q_proj").unwrap().clone();
    let nm_res = ensemble
        .optimize_weights_nelder_mead(
            |comb| {
                let mat = comb.get("q_proj").unwrap();
                0.5 * (mat - &target_mat).norm_squared()
            },
            0.03,
            &cfg,
        )
        .expect("Nelder-Mead LoRA weights");
    assert!(nm_res.converged);
    assert!(nm_res.weights[2].abs() < 1e-3);
    assert!((nm_res.weights[0] - 0.595).abs() < 0.02);
    assert!((nm_res.weights[1] + 0.295).abs() < 0.02);
}

#[test]
fn test_lora_fista_projects_bounds_in_loop_and_reports_exact_objective() {
    let mut m0 = LoraStateDict::new();
    m0.insert(
        "q_proj".to_string(),
        DMatrix::from_row_slice(2, 1, &[1.0, 1.0]),
    );
    let mut m1 = LoraStateDict::new();
    m1.insert(
        "q_proj".to_string(),
        DMatrix::from_row_slice(2, 1, &[1.0, 0.5]),
    );
    let mut target = LoraStateDict::new();
    target.insert(
        "q_proj".to_string(),
        DMatrix::from_row_slice(2, 1, &[1.0, 0.9]),
    );
    let ensemble = LoraEnsemble::new(vec![m0, m1]);
    let cfg = LoraWeightOptConfig {
        weight_bounds: [-0.2, 0.4],
        ..LoraWeightOptConfig::default()
    };
    let res = ensemble
        .optimize_weights_fista(&target, 0.0, &cfg)
        .expect("bounded FISTA");
    assert!(res.converged);
    assert!(res.weights.iter().all(|&w| (-0.2..=0.4).contains(&w)));
    assert_relative_eq!(res.weights[0], 0.4, epsilon = 1e-5);
    assert_relative_eq!(res.weights[1], 0.4, epsilon = 1e-5);
    let diff = res.combined.get("q_proj").unwrap() - target.get("q_proj").unwrap();
    let expected_obj = ensemble.evaluate_objective(&res.weights, 0.5 * diff.norm_squared(), 0.0);
    assert_relative_eq!(res.objective, expected_obj, epsilon = 1e-10);
}

struct CountingScaledStrategy {
    scale: f64,
    calls: AtomicUsize,
}

impl CombinationStrategy for CountingScaledStrategy {
    fn combine(
        &self,
        modules: &[LoraStateDict],
        weights: &[f64],
    ) -> Result<LoraStateDict, LoraError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let mut out = LoraStateDict::new();
        for (key, t0) in &modules[0] {
            let mut acc = DMatrix::zeros(t0.nrows(), t0.ncols());
            for (m, &w) in modules.iter().zip(weights.iter()) {
                let t = m.get(key).ok_or(LoraError::KeyMismatch)?;
                acc += t * (w * self.scale);
            }
            out.insert(key.clone(), acc);
        }
        Ok(out)
    }
}

#[test]
fn test_nelder_mead_invokes_custom_combination_strategy() {
    let mut m0 = LoraStateDict::new();
    m0.insert("w".to_string(), DMatrix::from_element(1, 1, 1.0));
    let strategy = CountingScaledStrategy {
        scale: 2.0,
        calls: AtomicUsize::new(0),
    };
    let ensemble = LoraEnsemble::with_strategies(
        vec![m0],
        strategy,
        crate::ai::lorahub::strategies::L1RegularizationStrategy::new(0.0),
    );
    let cfg = LoraWeightOptConfig::default();
    let res = ensemble
        .optimize_weights_nelder_mead(
            |comb| {
                let v = comb.get("w").unwrap()[(0, 0)];
                (v - 1.0).powi(2)
            },
            0.0,
            &cfg,
        )
        .expect("custom strategy Nelder-Mead");
    // Because scale == 2.0, optimal weight is 0.5 (not 1.0), and combine was called > 1 times.
    assert!(ensemble.combination_strategy.calls.load(Ordering::Relaxed) > 1);
    assert_relative_eq!(res.weights[0], 0.5, epsilon = 1e-3);
}

#[test]
fn test_compose_low_rank_adapters_huang_2023() {
    let a0 = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, 2.0, 0.0, 1.0, -1.0]);
    let b0 = DMatrix::from_row_slice(2, 2, &[1.0, 0.5, -0.5, 1.0]);
    let a1 = DMatrix::from_row_slice(2, 3, &[0.5, 1.0, 0.0, -1.0, 0.5, 2.0]);
    let b1 = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
    let weights = [0.6, 0.4];

    let comp = compose_low_rank_adapters(
        &[a0.clone(), a1.clone()],
        &[b0.clone(), b1.clone()],
        &weights,
    )
    .expect("valid low-rank composition");
    let expected_a = &a0 * 0.6 + &a1 * 0.4;
    let expected_b = &b0 * 0.6 + &b1 * 0.4;
    let expected_dw = &expected_b * &expected_a;

    assert_eq!(comp.a.shape(), expected_a.shape());
    for (&x, &y) in comp.a.as_slice().iter().zip(expected_a.as_slice()) {
        assert_relative_eq!(x, y, epsilon = 1e-12);
    }
    assert_eq!(comp.b.shape(), expected_b.shape());
    for (&x, &y) in comp.b.as_slice().iter().zip(expected_b.as_slice()) {
        assert_relative_eq!(x, y, epsilon = 1e-12);
    }
    assert_eq!(comp.delta_w.shape(), expected_dw.shape());
    for (&x, &y) in comp.delta_w.as_slice().iter().zip(expected_dw.as_slice()) {
        assert_relative_eq!(x, y, epsilon = 1e-12);
    }

    // Shape mismatch rejected.
    let bad_b = DMatrix::zeros(2, 3);
    assert_eq!(
        compose_low_rank_adapters(&[a0], &[bad_b], &[1.0]).unwrap_err(),
        LoraError::TensorShapeMismatch
    );
}

#[test]
fn test_compose_low_rank_adapters_multi_tile_matches_reference() {
    let rank = 4;
    let dim = 1_200; // 4,800 elements > 4,096-element L1 tile
    let weights = [0.25, -0.5, 0.75];
    let mut a_mats = Vec::with_capacity(weights.len());
    let mut b_mats = Vec::with_capacity(weights.len());

    for m in 0..weights.len() {
        let a_data: Vec<f64> = (0..(rank * dim))
            .map(|i| ((i * 5 + m * 11) % 19) as f64 * 0.1 - 0.9)
            .collect();
        let b_data: Vec<f64> = (0..(dim * rank))
            .map(|i| ((i * 3 + m * 7) % 17) as f64 * 0.1 - 0.8)
            .collect();
        a_mats.push(DMatrix::from_row_slice(rank, dim, &a_data));
        b_mats.push(DMatrix::from_row_slice(dim, rank, &b_data));
    }

    let comp = compose_low_rank_adapters(&a_mats, &b_mats, &weights)
        .expect("multi-tile low-rank composition must succeed");

    for idx in 0..(rank * dim) {
        let exp_a = a_mats[0].as_slice()[idx] * weights[0]
            + a_mats[1].as_slice()[idx] * weights[1]
            + a_mats[2].as_slice()[idx] * weights[2];
        let exp_b = b_mats[0].as_slice()[idx] * weights[0]
            + b_mats[1].as_slice()[idx] * weights[1]
            + b_mats[2].as_slice()[idx] * weights[2];
        assert_eq!(comp.a.as_slice()[idx].to_bits(), exp_a.to_bits());
        assert_eq!(comp.b.as_slice()[idx].to_bits(), exp_b.to_bits());
    }
    assert_eq!(comp.delta_w.shape(), (dim, dim));
    assert_relative_eq!(
        comp.delta_w[(0, 0)],
        (&comp.b * &comp.a)[(0, 0)],
        epsilon = 1e-12
    );
}

#[test]
fn test_compose_low_rank_adapters_edge_cases_and_errors() {
    let a0 = DMatrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b0 = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);

    let single =
        compose_low_rank_adapters(std::slice::from_ref(&a0), std::slice::from_ref(&b0), &[2.0])
            .expect("single-module composition");
    let exp_single_a = &a0 * 2.0;
    let exp_single_b = &b0 * 2.0;
    for (&x, &y) in single.a.as_slice().iter().zip(exp_single_a.as_slice()) {
        assert_relative_eq!(x, y, epsilon = 1e-12);
    }
    for (&x, &y) in single.b.as_slice().iter().zip(exp_single_b.as_slice()) {
        assert_relative_eq!(x, y, epsilon = 1e-12);
    }

    let zero_comp = compose_low_rank_adapters(
        &[DMatrix::zeros(0, 3), DMatrix::zeros(0, 3)],
        &[DMatrix::zeros(2, 0), DMatrix::zeros(2, 0)],
        &[0.4, 0.6],
    )
    .expect("zero-rank composition");
    assert_eq!(zero_comp.a.shape(), (0, 3));
    assert_eq!(zero_comp.b.shape(), (2, 0));
    assert_eq!(zero_comp.delta_w.shape(), (2, 3));

    assert_eq!(
        compose_low_rank_adapters(&[], &[], &[]).unwrap_err(),
        LoraError::EmptyEnsemble
    );
    assert_eq!(
        compose_low_rank_adapters(std::slice::from_ref(&a0), std::slice::from_ref(&b0), &[])
            .unwrap_err(),
        LoraError::EmptyWeights
    );
    assert_eq!(
        compose_low_rank_adapters(
            std::slice::from_ref(&a0),
            std::slice::from_ref(&b0),
            &[0.5, 0.5]
        )
        .unwrap_err(),
        LoraError::WeightModuleMismatch
    );
    assert_eq!(
        compose_low_rank_adapters(
            &[a0.clone(), DMatrix::zeros(2, 4)],
            &[b0.clone(), b0.clone()],
            &[0.5, 0.5]
        )
        .unwrap_err(),
        LoraError::TensorShapeMismatch
    );
    assert!(matches!(
        compose_low_rank_adapters(&[a0], &[b0], &[f64::NAN]),
        Err(LoraError::InvalidParameter(_))
    ));
}
