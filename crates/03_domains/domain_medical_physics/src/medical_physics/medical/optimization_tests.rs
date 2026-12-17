//! Unit and regression tests for IMRT inverse planning and Pareto frontier sweeps.

use super::*;

#[test]
#[verified_engine::verified]
fn test_cost_function_logic() {
    let doses = DVector::from_vec(vec![50.0, 40.0, 10.0, 30.0]);
    let tumor_idx = vec![0, 1];
    let organ_idx = vec![2, 3];
    let cost = calculate_cost(&doses, &tumor_idx, &organ_idx, 50.0, 20.0, 1.0, 1.0);
    assert!((cost - 200.0).abs() < math_commons::registry::TOLERANCE_FAST);

    let doses_safe = DVector::from_vec(vec![50.0, 50.0, 10.0, 15.0]);
    let cost_safe = calculate_cost(&doses_safe, &tumor_idx, &organ_idx, 50.0, 20.0, 1.0, 1.0);
    assert_eq!(cost_safe, 0.0);
}

#[test]
#[verified_engine::verified]
fn test_gradient_update() {
    let w_old = DVector::from_vec(vec![10.0, 5.0]);
    let grad = DVector::from_vec(vec![2.0, -1.0]);
    let w_new = update_weights(&w_old, &grad, 1.0);
    assert!((w_new[0] - 8.0).abs() < math_commons::registry::TOLERANCE_FAST);
    assert!((w_new[1] - 6.0).abs() < math_commons::registry::TOLERANCE_FAST);

    let w_new_clip = update_weights(
        &DVector::from_vec(vec![1.0]),
        &DVector::from_vec(vec![2.0]),
        1.0,
    );
    assert_eq!(w_new_clip[0], 0.0);
}

#[test]
fn test_constrained_imrt_solver_and_pareto_frontier_tradeoff() {
    let k = DenseMatrix::from_row_slice(3, 2, &[10.0, 10.0, 9.0, 11.0, 2.0, 9.0]);
    let tumor = [0usize, 1];
    let oar = [2usize];
    let problem = ImrtProblem {
        influence: &k,
        tumor_indices: &tumor,
        organ_indices: &oar,
        prescription: 60.0,
        limit: 15.0,
        alpha: 1.0,
    };
    let w0 = DVector::from_vec(vec![3.0, 3.0]);
    let cfg = ImrtOptConfig::default();

    let sol = solve_imrt_weights(&problem, 4.0, &w0, &cfg).expect("IMRT L-BFGS-B solve");
    assert!(sol.converged);
    assert!(sol.weights[0] > 4.5 && sol.weights[1] < 1.0);
    assert!(sol.weights.iter().all(|&w| w >= 0.0));

    let pareto_prob = ImrtProblem {
        limit: 12.0,
        ..problem
    };
    let frontier = sweep_imrt_pareto_frontier(&pareto_prob, &[0.0, 0.5, 2.0, 10.0, 50.0], &cfg)
        .expect("IMRT Pareto sweep");
    assert!(frontier.len() >= 3);
    for pair in frontier.windows(2) {
        assert!(pair[0].tumor_rmse_gy <= pair[1].tumor_rmse_gy + 1e-5);
        assert!(pair[0].oar_max_gy >= pair[1].oar_max_gy - 1e-5);
    }
}

#[test]
fn test_imrt_pareto_sweep_deduplicates_identical_betas_and_keeps_anchors() {
    let k = DenseMatrix::from_row_slice(3, 2, &[10.0, 10.0, 9.0, 11.0, 2.0, 9.0]);
    let tumor = [0usize, 1];
    let oar = [2usize];
    let problem = ImrtProblem {
        influence: &k,
        tumor_indices: &tumor,
        organ_indices: &oar,
        prescription: 60.0,
        limit: 12.0,
        alpha: 1.0,
    };
    let cfg = ImrtOptConfig::default();
    let betas = [0.0, 0.0, 0.5, 2.0, 2.0, 10.0, 50.0, 50.0];
    let frontier = sweep_imrt_pareto_frontier(&problem, &betas, &cfg).expect("IMRT Pareto sweep");
    assert!(frontier.len() >= 3);
    for i in 0..frontier.len() {
        for j in (i + 1)..frontier.len() {
            let d0 = (frontier[i].tumor_rmse_gy - frontier[j].tumor_rmse_gy).abs();
            let d1 = (frontier[i].oar_max_gy - frontier[j].oar_max_gy).abs();
            assert!(
                d0.max(d1) > 1e-5,
                "duplicate IMRT Pareto points retained: {:?} vs {:?}",
                frontier[i],
                frontier[j]
            );
        }
    }
}

// [cite:medical]
