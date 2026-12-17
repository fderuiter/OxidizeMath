//! Acceptance tests for New Keynesian DSGE Blanchard-Kahn regimes, Aiyagari/HANK
//! stationary equilibria + Kalman filtering, and social choice axioms.

use domain_economics::economics::macroeconomics::{
    AiyagariConfig, BlanchardKahnStatus, DsgeKalmanModel, filter_dsge_states,
    solve_aiyagari_equilibrium, solve_dsge_bk,
};
use domain_economics::economics::social_choice::{
    borda_count, condorcet_winner, gale_shapley, instant_runoff, schulze_method, shapley_values,
};
use engine_linalg::LinalgWorkspace;
use engine_linalg::qz::{GeneralizedEigenvalue, qz_schur, qz_schur_workspace_len};
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

/// Builds a canonical 3-equation New Keynesian DSGE system:
///   State:  v_t (monetary policy shock AR(1), rho = 0.5)
///   Jumps:  x_t (output gap), pi_t (inflation)
///   A E_t[w_{t+1}] = B w_t + C eps_t
/// where w_t = [v_t, x_t, pi_t]^T, n_states = 1.
fn nk_dsge_matrices(phi_pi: f64, rho: f64) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
    let beta = 0.99;
    let sigma = 1.0;
    let kappa = 0.17;
    let a = DMatrix::from_row_slice(
        3,
        3,
        &[1.0, 0.0, 0.0, 0.0, 1.0, 1.0 / sigma, 0.0, 0.0, beta],
    );
    let b = DMatrix::from_row_slice(
        3,
        3,
        &[
            rho,
            0.0,
            0.0,
            1.0 / sigma,
            1.0,
            phi_pi / sigma,
            0.0,
            -kappa,
            1.0,
        ],
    );
    let c = DMatrix::from_row_slice(3, 1, &[1.0, 0.0, 0.0]);
    (a, b, c)
}

#[test]
fn test_nk_dsge_blanchard_kahn_three_regimes_and_singular_lead() {
    // 1. Taylor principle satisfied (phi_pi = 1.5 > 1) => UniqueSaddlePath.
    let (a, b, c) = nk_dsge_matrices(1.5, 0.5);
    let sol = solve_dsge_bk(&a, &b, &c, 1, 1e-8).expect("dsge determinate");
    assert_eq!(sol.status, BlanchardKahnStatus::UniqueSaddlePath);
    assert_eq!(sol.n_stable, 1);
    let p = sol.state_transition.as_ref().expect("P");
    let gy = sol.jump_policy.as_ref().expect("G_y");
    assert!(
        (p[(0, 0)] - 0.5).abs() < 1e-6,
        "p={:?}, gy={:?}, eigs={:?}",
        p,
        gy,
        sol.eigenvalues
    );
    let lhs_vec = DVector::from_vec(vec![
        p[(0, 0)],
        gy[(0, 0)] * p[(0, 0)],
        gy[(1, 0)] * p[(0, 0)],
    ]);
    let rhs_vec = DVector::from_vec(vec![1.0, gy[(0, 0)], gy[(1, 0)]]);
    assert!((&a * lhs_vec - &b * rhs_vec).norm() < 1e-6);

    // 2. Passive Taylor rule (phi_pi = 0.8 < 1) => Indeterminate (too many stable roots).
    let (a_ind, b_ind, c_ind) = nk_dsge_matrices(0.8, 0.5);
    let sol_ind = solve_dsge_bk(&a_ind, &b_ind, &c_ind, 1, 1e-8).expect("dsge indeterminate");
    assert_eq!(sol_ind.status, BlanchardKahnStatus::Indeterminate);

    // 3. Explosive persistence (rho = 1.2) with singular lead matrix (static identity equation).
    let a_sing = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 0.0]);
    let b_sing = DMatrix::from_row_slice(2, 2, &[1.2, 0.0, -1.0, 1.0]);
    let c_sing = DMatrix::from_row_slice(2, 1, &[1.0, 0.0]);
    let sol_exp = solve_dsge_bk(&a_sing, &b_sing, &c_sing, 1, 1e-8).expect("dsge explosive");
    assert_eq!(sol_exp.status, BlanchardKahnStatus::Explosive);
    assert_eq!(sol_exp.n_stable, 0);
}

#[test]
fn test_aiyagari_hank_equilibrium_and_dsge_kalman_filter() {
    let cfg = AiyagariConfig {
        beta: 0.94,
        sigma: 1.5,
        capital_share: 0.36,
        depreciation: 0.08,
        asset_grid: (0..25).map(|i| (i as f64) * 0.5).collect(),
        income_states: vec![0.6, 1.4],
        income_transition: vec![vec![0.8, 0.2], vec![0.2, 0.8]],
        max_rate_iters: 18,
        rate_tol: 1e-2,
    };
    let eq = solve_aiyagari_equilibrium(&cfg).expect("aiyagari equilibrium");
    assert!(eq.interest_rate > -0.08 && eq.interest_rate < 0.07);
    assert!(eq.aggregate_capital > 0.0);
    assert!((eq.stationary_distribution.iter().sum::<f64>() - 1.0).abs() < 1e-8);

    // Kalman filter tracking on 1D AR(1) DSGE state.
    let model = DsgeKalmanModel {
        transition: DMatrix::from_element(1, 1, 0.8),
        measurement: DMatrix::from_element(1, 1, 1.0),
        process_cov: DMatrix::from_element(1, 1, 0.1),
        measurement_cov: DMatrix::from_element(1, 1, 0.25),
    };
    let obs: Vec<DVector<f64>> = [0.5, 0.9, 1.1, 0.7, 0.4]
        .iter()
        .map(|&v| DVector::from_element(1, v))
        .collect();
    let states = filter_dsge_states(
        model,
        DVector::from_element(1, 0.0),
        DMatrix::from_element(1, 1, 1.0),
        &obs,
    )
    .expect("kalman filter");
    assert_eq!(states.len(), 5);
    assert!(states[2][0] > 0.4 && states[2][0] < 1.2);
}

#[test]
fn test_social_choice_voting_matching_and_shapley() {
    // Condorcet winner exists: candidate 1 beats 0 and 2.
    let ballots = vec![vec![1, 0, 2], vec![1, 2, 0], vec![0, 1, 2]];
    assert_eq!(condorcet_winner(&ballots, 3).expect("condorcet"), Some(1));
    assert_eq!(schulze_method(&ballots, 3).expect("schulze").winner, 1);
    assert_eq!(borda_count(&ballots, 3).expect("borda").winner, 1);
    assert_eq!(instant_runoff(&ballots, 3).expect("irv").winner, 1);

    // Cyclic Condorcet paradox: no Condorcet winner, Schulze still returns valid ranking.
    let cycle = vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]];
    assert_eq!(condorcet_winner(&cycle, 3).expect("cycle"), None);
    assert_eq!(
        schulze_method(&cycle, 3)
            .expect("schulze cycle")
            .ranking
            .len(),
        3
    );

    // Gale-Shapley stable matching verification (no blocking pair).
    let prop = vec![vec![0, 1, 2], vec![1, 0, 2], vec![0, 1, 2]];
    let recv = vec![vec![1, 0, 2], vec![0, 1, 2], vec![0, 1, 2]];
    let m = gale_shapley(&prop, &recv).expect("gale shapley");
    for (p, prefs) in prop.iter().enumerate() {
        let matched_r = m.proposer_partner[p];
        let rank_matched = prefs.iter().position(|&r| r == matched_r).expect("rank");
        for &r in &prefs[..rank_matched] {
            let r_partner = m.receiver_partner[r];
            let r_rank_partner = recv[r].iter().position(|&x| x == r_partner).expect("rp");
            let r_rank_p = recv[r].iter().position(|&x| x == p).expect("r_p");
            assert!(r_rank_partner < r_rank_p, "blocking pair ({p}, {r}) found");
        }
    }

    // Shapley values: efficiency (sum = v(N)) and symmetry (symmetric players equal).
    let v = [0.0, 1.0, 1.0, 4.0, 2.0, 5.0, 5.0, 10.0];
    let phi = shapley_values(3, &v).expect("shapley");
    assert!((phi.iter().sum::<f64>() - 10.0).abs() < 1e-12);
    assert!((phi[0] - phi[1]).abs() < 1e-12);
}

#[test]
fn test_qz_decomposition_zero_heap_allocations_under_verified_allocator() {
    let n = 3;
    let a = [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.99];
    let b = [0.5, 0.0, 0.0, 1.0, 1.0, 1.5, 0.0, -0.17, 1.0];
    let mut s = [0.0; 9];
    let mut t = [0.0; 9];
    let mut q = [0.0; 9];
    let mut z = [0.0; 9];
    let mut eigs = [GeneralizedEigenvalue {
        alpha_re: 0.0,
        alpha_im: 0.0,
        beta: 0.0,
    }; 3];
    let mut buf = [0.0_f64; 64];
    assert!(qz_schur_workspace_len(n) <= buf.len());
    let mut ws = LinalgWorkspace::new(&mut buf);

    let (res, _metrics) = VerifiedEngine::run_verified(|| {
        qz_schur(
            &a,
            &b,
            n,
            &mut s,
            &mut t,
            Some(&mut q),
            Some(&mut z),
            &mut eigs,
            &mut ws,
        )
    });
    assert!(res.is_ok());
}
