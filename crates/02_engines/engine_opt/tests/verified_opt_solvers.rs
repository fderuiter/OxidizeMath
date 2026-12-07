//! Zero-allocation verification tests for `engine_opt::{mfg, ilqr, mpc, dp, nash}`.

mod opt_fixtures;

use engine_opt::dp::{
    DenseTabularMdp, HowardDpConfig, dp_finite_workspace_len, dp_infinite_workspace_len,
    solve_finite_horizon_dp, solve_infinite_horizon_dp,
};
use engine_opt::ilqr::{
    ControlModel, IlqrConfig, QuadraticBoxCost, ilqr_workspace_len, solve_ilqr,
};
use engine_opt::mfg::{
    MfgConfig1D, MfgHamiltonian, QuadraticMfgHamiltonian, mfg_1d_workspace_len, solve_mfg_1d,
};
use engine_opt::mpc::{MpcConfig, MpcProblem, mpc_workspace_len, solve_mpc};
use engine_opt::nash::{
    PolymatrixConfig, nash_bimatrix_workspace_len, nash_polymatrix_workspace_len,
    solve_bimatrix_lemke_howson, solve_polymatrix_regret_matching,
};
use engine_opt::{OptError, ScalarWorkspace};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

struct DoubleIntegrator {
    dt: f64,
}

impl ControlModel for DoubleIntegrator {
    fn state_dim(&self) -> usize {
        2
    }
    fn control_dim(&self) -> usize {
        1
    }
    fn step_and_linearize(
        &self,
        _step: usize,
        x: &[f64],
        u: &[f64],
        x_next: &mut [f64],
        fx: &mut [f64],
        fu: &mut [f64],
    ) -> Result<(), OptError> {
        let dt = self.dt;
        x_next[0] = x[0] + dt * x[1] + 0.5 * dt * dt * u[0];
        x_next[1] = x[1] + dt * u[0];
        fx.copy_from_slice(&[1.0, dt, 0.0, 1.0]);
        fu.copy_from_slice(&[0.5 * dt * dt, dt]);
        Ok(())
    }
}

#[test]
fn verified_mfg_zero_alloc_mass_and_inviscid_stability() {
    const NX: usize = 33;
    const NT: usize = 20;
    const WS_LEN: usize = mfg_1d_workspace_len(NX, NT);
    let mut u_grid = vec![0.0; NX * (NT + 1)];
    let mut m_grid = vec![0.0; NX * (NT + 1)];
    let mut ws_buf = vec![0.0; WS_LEN];

    let cfg = MfgConfig1D {
        space_min: 0.0,
        dx: 2.0 / ((NX - 1) as f64),
        dt: 0.04,
        viscosity: 0.0,
        nx: NX,
        nt: NT,
        max_iterations: 15,
        mann_alpha: 0.5,
        l1_tolerance: 1.0e-5,
    };
    let ham = QuadraticMfgHamiltonian::default();

    let (stats, _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        solve_mfg_1d(
            &cfg,
            &ham,
            &|x, m| 0.5 * (x - 1.0) * (x - 1.0) + 0.2 * m,
            &|x, _m| 0.5 * (x - 1.0) * (x - 1.0),
            &|_x| 0.5,
            &mut u_grid,
            &mut m_grid,
            &mut ws,
        )
        .expect("mfg must succeed")
    });

    assert!(stats.iterations >= 1);
    assert!(u_grid.iter().all(|v| v.is_finite()));
    assert!(m_grid.iter().all(|v| v.is_finite() && *v >= 0.0));
    for n in 0..=NT {
        let mass = m_grid[n * NX..(n + 1) * NX].iter().sum::<f64>() * cfg.dx;
        assert!((mass - 1.0).abs() < 1.0e-12, "mass at step {n} was {mass}");
    }
    let m_final = &m_grid[NT * NX..(NT + 1) * NX];
    assert!(
        m_final[NX / 2] > m_grid[0],
        "uniform m0 must compress toward center"
    );
}

#[test]
fn verified_mpc_zero_alloc_respects_bounds() {
    const H: usize = 15;
    const WS_LEN: usize = mpc_workspace_len(H, 2, 1);
    let model = DoubleIntegrator { dt: 0.2 };
    let mut x_traj = [0.0; (H + 1) * 2];
    let mut u_traj = [0.0; H];
    let mut u0 = [0.0; 1];
    let mut ws_buf = [0.0; WS_LEN];

    let prob = MpcProblem {
        q_diag: &[4.0, 1.0],
        r_diag: &[0.1],
        qf_diag: &[25.0, 8.0],
        x_ref: &[1.0, 0.0],
        u_ref: &[0.0],
        u_min: &[-1.5],
        u_max: &[1.5],
        x_min: &[-0.2, -1.2],
        x_max: &[1.15, 1.2],
        state_penalty_weight: 200.0,
        state_margin: 0.02,
    };
    let mpc_cfg = MpcConfig {
        horizon: H,
        max_iterations: 30,
        tolerance: 1.0e-6,
        reg_init: 1.0e-6,
    };

    let (stats, _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        solve_mpc(
            &model,
            &prob,
            &mpc_cfg,
            &[0.0, 0.0],
            &mut x_traj,
            &mut u_traj,
            &mut u0,
            &mut ws,
        )
        .expect("mpc must succeed")
    });

    assert!(stats.optimal_cost.is_finite());
    assert!(
        u_traj
            .iter()
            .all(|&u| (-1.5 - 1e-12..=1.5 + 1e-12).contains(&u))
    );
    assert!(stats.max_state_violation < 0.05);
}

#[test]
fn verified_ilqr_zero_alloc_converges() {
    const H: usize = 15;
    let model = DoubleIntegrator { dt: 0.2 };
    let mut x_traj = [0.0; (H + 1) * 2];
    let mut u_traj = [0.0; H];
    let mut ilqr_ws_buf = [0.0; ilqr_workspace_len(H, 2, 1)];
    let cost = QuadraticBoxCost {
        q_diag: &[2.0, 0.5],
        r_diag: &[0.1],
        qf_diag: &[20.0, 5.0],
        x_ref: &[1.0, 0.0],
        u_ref: &[0.0],
        x_min: None,
        x_max: None,
        bound_weight: 0.0,
    };
    let (ilqr_stats, _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ilqr_ws_buf);
        solve_ilqr(
            &model,
            &cost,
            &IlqrConfig {
                horizon: H,
                ..Default::default()
            },
            &[0.0, 0.0],
            Some(&[-2.0]),
            Some(&[2.0]),
            &mut x_traj,
            &mut u_traj,
            &mut ws,
        )
        .expect("ilqr must succeed")
    });
    assert!(ilqr_stats.converged);
}

#[test]
fn verified_ilqr_and_mpc_large_dimensions_above_64_jacobian_entries_zero_alloc() {
    opt_fixtures::verify_high_dim_case::<6, 9, 2>();
    opt_fixtures::verify_high_dim_case::<6, 12, 4>();
    opt_fixtures::verify_high_dim_case::<5, 8, 9>();
}

#[test]
fn verified_ilqr_coupled_nu2_box_qp_kkt_and_all_clamped_zero_alloc() {
    use opt_fixtures::{CoupledTwoInputModel, assert_coupled_kkt};
    const H: usize = 4;
    let cost = QuadraticBoxCost {
        q_diag: &[0.0, 0.0],
        r_diag: &[0.2, 0.2],
        qf_diag: &[40.0, 10.0],
        x_ref: &[6.0, -2.2],
        u_ref: &[0.0, 0.0],
        x_min: None,
        x_max: None,
        bound_weight: 0.0,
    };
    let (u_lo, u_hi, fixed) = ([-0.2, -0.2], [1.0, 1.0], [0.25, -0.25]);
    let (mut x_traj, mut u_traj, mut u_fix) = ([0.0; (H + 1) * 2], [0.0; H * 2], [0.0; H * 2]);
    let mut ws_buf = [0.0; ilqr_workspace_len(H, 2, 2)];
    let cfg = IlqrConfig {
        horizon: H,
        tolerance: 1.0e-10,
        ..Default::default()
    };
    let ((s1, s2), _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        let s1 = solve_ilqr(
            &CoupledTwoInputModel,
            &cost,
            &cfg,
            &[0.0, 0.0],
            Some(&u_lo),
            Some(&u_hi),
            &mut x_traj,
            &mut u_traj,
            &mut ws,
        )
        .expect("coupled nu=2 ilqr");
        let mut ws2 = ScalarWorkspace::new(&mut ws_buf);
        let s2 = solve_ilqr(
            &CoupledTwoInputModel,
            &cost,
            &cfg,
            &[0.0, 0.0],
            Some(&fixed),
            Some(&fixed),
            &mut [0.0; (H + 1) * 2],
            &mut u_fix,
            &mut ws2,
        )
        .expect("fixed nu=2 ilqr");
        (s1, s2)
    });
    assert!(s1.converged && s2.converged);
    assert!((u_traj[0] - 1.0).abs() < 1.0e-9 && (u_traj[1] - 0.5).abs() < 0.05);
    assert!(
        u_fix
            .as_chunks::<2>()
            .0
            .iter()
            .all(|u| (u[0] - 0.25).abs() < 1e-12 && (u[1] + 0.25).abs() < 1e-12)
    );
    assert_coupled_kkt(&cost, &x_traj, &u_traj, &u_lo, &u_hi, H);
}

#[test]
fn verified_rejected_armijo_search_sets_converged_false_zero_alloc() {
    use opt_fixtures::UphillLinearizationModel;
    const H: usize = 12;
    let (mut x_traj, mut u_traj, mut u0) = ([0.0; (H + 1) * 2], [0.0; H], [0.0; 1]);
    let mut ws_buf = [0.0; mpc_workspace_len(H, 2, 1)];
    let prob = MpcProblem {
        q_diag: &[2.0, 2.0],
        r_diag: &[0.1],
        qf_diag: &[10.0, 10.0],
        x_ref: &[0.0, 0.0],
        u_ref: &[0.0],
        u_min: &[-2.0],
        u_max: &[2.0],
        x_min: &[-5.0, -5.0],
        x_max: &[5.0, 5.0],
        state_penalty_weight: 0.0,
        state_margin: 0.0,
    };
    let cost = QuadraticBoxCost {
        q_diag: prob.q_diag,
        r_diag: prob.r_diag,
        qf_diag: prob.qf_diag,
        x_ref: prob.x_ref,
        u_ref: prob.u_ref,
        x_min: None,
        x_max: None,
        bound_weight: 0.0,
    };
    let ((s_ilqr, s_mpc), _) = VerifiedEngine::run_verified(|| {
        let mut ws1 = ScalarWorkspace::new(&mut ws_buf[..ilqr_workspace_len(H, 2, 1)]);
        let s1 = solve_ilqr(
            &UphillLinearizationModel,
            &cost,
            &IlqrConfig::default(),
            &[1.0, 0.5],
            Some(&[-2.0]),
            Some(&[2.0]),
            &mut x_traj,
            &mut u_traj,
            &mut ws1,
        )
        .expect("rejected ilqr returns Ok");
        let mut ws2 = ScalarWorkspace::new(&mut ws_buf);
        let s2 = solve_mpc(
            &UphillLinearizationModel,
            &prob,
            &MpcConfig::default(),
            &[1.0, 0.5],
            &mut x_traj,
            &mut u_traj,
            &mut u0,
            &mut ws2,
        )
        .expect("rejected mpc returns Ok");
        (s1, s2)
    });
    assert!(!s_ilqr.converged && !s_mpc.converged);
}

#[test]
fn verified_howard_and_finite_dp_zero_alloc_high_discount() {
    const N: usize = 6;
    const A: usize = 2;
    let mut trans = [0.0; N * A * N];
    let mut rewards = [0.0; N * A];
    let term = [false, false, false, false, false, true];
    for s in 0..(N - 1) {
        let left = s.saturating_sub(1);
        let right = (s + 1).min(N - 1);
        trans[(s * A) * N + left] = 1.0;
        rewards[s * A] = -0.1;
        trans[(s * A + 1) * N + right] = 1.0;
        rewards[s * A + 1] = if right == N - 1 { 10.0 } else { -0.1 };
    }
    let mdp = DenseTabularMdp {
        n_states: N,
        n_actions: A,
        transitions: &trans,
        rewards: &rewards,
        terminal_mask: Some(&term),
    };

    let mut values = [0.0; N];
    let mut q_table = [0.0; N * A];
    let mut policy = [0usize; N];
    let mut ws_buf = [0.0; dp_infinite_workspace_len(N, A)];
    let cfg = HowardDpConfig {
        gamma: 0.999,
        max_sweeps: 20,
        tolerance: 1.0e-10,
    };

    let (stats, _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        solve_infinite_horizon_dp(&mdp, &cfg, &mut values, &mut q_table, &mut policy, &mut ws)
            .expect("howard dp must succeed")
    });
    assert!(stats.converged);
    assert!(stats.sweeps < 10);
    assert!(stats.bellman_residual < 1.0e-10);
    for &act in &policy[..(N - 1)] {
        assert_eq!(act, 1);
    }

    let mut fh_values = [0.0; 9 * N];
    let mut fh_policy = [0usize; 8 * N];
    let mut fh_ws_buf = [0.0; dp_finite_workspace_len(N, A)];
    let _ = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut fh_ws_buf);
        solve_finite_horizon_dp(
            &mdp,
            8,
            0.99,
            &[0.0; N],
            &mut fh_values,
            &mut fh_policy,
            &mut ws,
        )
        .expect("finite dp must succeed")
    });
    assert!(fh_values[0] > 9.0);
}

#[test]
fn verified_nash_lemke_howson_and_polymatrix_zero_alloc() {
    // Rock-Paper-Scissors bimatrix game (unique mixed Nash = [1/3, 1/3, 1/3]).
    let a = [0.0, -1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 1.0, 0.0];
    let b = [0.0, 1.0, -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0];
    let mut sa = [0.0; 3];
    let mut sb = [0.0; 3];
    let mut lh_ws_buf = [0.0; nash_bimatrix_workspace_len(3, 3)];

    let (lh_stats, _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut lh_ws_buf);
        solve_bimatrix_lemke_howson(&a, &b, 3, 3, &mut sa, &mut sb, &mut ws)
            .expect("lemke-howson must succeed")
    });
    assert!(lh_stats.max_regret < 1.0e-12);
    for &p in sa.iter().chain(sb.iter()) {
        assert!((p - 1.0 / 3.0).abs() < 1.0e-12);
    }

    // 3-player coordination / matching polymatrix game (2 actions per player, M = 6).
    let counts = [2usize, 2, 2];
    let mut poly = [0.0; 36];
    // Each player wants to match the next player's action modulo 3 (coordination -> pure/mixed fixed point).
    for (p, next_p) in [(0usize, 1usize), (1, 2), (2, 0)] {
        for act in 0..2 {
            poly[(2 * p + act) * 6 + (2 * next_p + act)] = 1.0;
        }
    }
    let mut avg_strat = [0.0; 6];
    let mut poly_ws_buf = [0.0; nash_polymatrix_workspace_len(6)];
    let (poly_stats, _) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut poly_ws_buf);
        solve_polymatrix_regret_matching(
            &counts,
            &poly,
            &PolymatrixConfig {
                max_iterations: 2_000,
                tolerance: 1.0e-5,
                cfr_plus: true,
            },
            &mut avg_strat,
            &mut ws,
        )
        .expect("polymatrix regret matching must succeed")
    });
    assert!(poly_stats.exploitability < 1.0e-4);
}

struct DriftedKinkHam {
    p0: f64,
    kink: f64,
}

impl MfgHamiltonian for DriftedKinkHam {
    fn eval(&self, p: f64) -> f64 {
        let d = p - self.p0;
        0.5 * d * d + self.kink * d.abs()
    }
    fn deriv(&self, p: f64) -> f64 {
        let d = p - self.p0;
        if d == 0.0 {
            0.0
        } else {
            d + self.kink * d.signum()
        }
    }
}

struct MonotoneExpHam;

impl MfgHamiltonian for MonotoneExpHam {
    fn eval(&self, p: f64) -> f64 {
        (0.5 * p).exp()
    }
    fn deriv(&self, p: f64) -> f64 {
        0.5 * (0.5 * p).exp()
    }
}

const fn tabular2<'a>(transitions: &'a [f64], rewards: &'a [f64]) -> DenseTabularMdp<'a> {
    DenseTabularMdp {
        n_states: 2,
        n_actions: 2,
        transitions,
        rewards,
        terminal_mask: None,
    }
}

#[test]
fn verified_lemke_howson_asymmetric_shifts_and_constant_payoffs() {
    let (a, s) = ([2.0, 0.0, 0.0, 1.0], -2.0e15);
    let (b, sub) = ([s, s + 1.0, s + 2.0, s], [0.0, 1.0e-320, 1.0e-320, 0.0]);
    let (mut sa, mut sb, mut sa_c, mut sb_c) = ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
    let (mut sa_s, mut sb_s, mut ws_buf) = ([0.0; 2], [0.0; 2], [0.0; 32]);

    let (st, st_c, st_s) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        let s1 = solve_bimatrix_lemke_howson(&a, &b, 2, 2, &mut sa, &mut sb, &mut ws).unwrap();
        let s2 =
            solve_bimatrix_lemke_howson(&[4.0; 4], &[-9.0; 4], 2, 2, &mut sa_c, &mut sb_c, &mut ws)
                .unwrap();
        let s3 =
            solve_bimatrix_lemke_howson(&sub, &sub, 2, 2, &mut sa_s, &mut sb_s, &mut ws).unwrap();
        (s1, s2, s3)
    })
    .0;

    assert!((sa[0] - 2.0 / 3.0).abs() < 1.0e-11 && (sb[1] - 2.0 / 3.0).abs() < 1.0e-11);
    assert!((st.payoff_a - 2.0 / 3.0).abs() < 1.0e-11 && st_c.max_regret == 0.0);
    assert!((sa_c.iter().sum::<f64>() - 1.0).abs() < 1.0e-12 && st_s.max_regret <= 1.0e-320);
}

#[test]
fn verified_polymatrix_micro_scale_and_zero_cfr_plus() {
    let (counts, s) = ([2usize, 2], 1.0e-22);
    let mut dom_poly = [0.0; 16];
    dom_poly[2] = 3.0 * s;
    dom_poly[3] = s;
    dom_poly[8] = 3.0 * s;
    dom_poly[9] = s;
    let (mut avg_micro, mut avg_zero, mut ws_buf) = ([0.0; 4], [0.0; 4], [0.0; 16]);
    let cfg = PolymatrixConfig {
        max_iterations: 512,
        tolerance: 1.0e-26,
        cfr_plus: true,
    };

    let (micro_st, zero_st) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        let sm =
            solve_polymatrix_regret_matching(&counts, &dom_poly, &cfg, &mut avg_micro, &mut ws)
                .unwrap();
        let sz =
            solve_polymatrix_regret_matching(&counts, &[0.0; 16], &cfg, &mut avg_zero, &mut ws)
                .unwrap();
        (sm, sz)
    })
    .0;

    assert!(micro_st.converged && micro_st.exploitability <= 1.0e-26 && avg_micro[0] > 0.999);
    assert!(zero_st.converged && avg_zero.iter().all(|&p| (p - 0.5).abs() < 1.0e-12));
}

#[test]
fn verified_dp_validation_exit_rewards_and_micro_tie_breaking() {
    let (mut v, mut q, mut pi) = ([0.0; 2], [0.0; 4], [0usize; 2]);
    let (mut fh_v, mut fh_pi, mut ws_buf) = ([0.0; 6], [0usize; 4], [0.0; 32]);
    let cfg = HowardDpConfig {
        gamma: 0.5,
        max_sweeps: 16,
        tolerance: 1.0e-30,
    };
    let tr = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let rw = [1.0, 5.0, 1.0e-18, 2.0e-18];
    let mdp = tabular2(&tr, &rw);
    let tie = tabular2(
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        &[1.0, 0.5, 1.0 + 4.0 * f64::EPSILON, 0.0],
    );

    let (e_sh, e_su, e_na, st, ur) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        let sh = tabular2(&tr[..7], &rw);
        let su = tabular2(&[1.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &rw);
        let na = tabular2(&tr, &[1.0, f64::NAN, 0.0, 0.0]);
        let es = solve_infinite_horizon_dp(&sh, &cfg, &mut v, &mut q, &mut pi, &mut ws);
        let ep = solve_infinite_horizon_dp(&su, &cfg, &mut v, &mut q, &mut pi, &mut ws);
        let en = solve_finite_horizon_dp(&na, 2, 0.5, &[0.0; 2], &mut fh_v, &mut fh_pi, &mut ws);
        let ok = solve_infinite_horizon_dp(&mdp, &cfg, &mut v, &mut q, &mut pi, &mut ws).unwrap();
        let _ = solve_finite_horizon_dp(&mdp, 2, 0.5, &[0.0; 2], &mut fh_v, &mut fh_pi, &mut ws)
            .unwrap();
        let zcfg = HowardDpConfig {
            tolerance: 0.0,
            ..cfg
        };
        let mut vt = [0.0; 2];
        let u = solve_infinite_horizon_dp(&tie, &zcfg, &mut vt, &mut q, &mut pi, &mut ws).unwrap();
        (es, ep, en, ok, u)
    })
    .0;

    assert_eq!(e_sh, Err(OptError::InvalidDimension));
    assert_eq!(e_su, Err(OptError::InvalidParameter));
    assert_eq!(e_na, Err(OptError::NonFiniteInput));
    assert!(st.converged && (v[0] - 5.0).abs() < 1.0e-12 && (fh_v[0] - 5.0).abs() < 1.0e-12);
    assert!((v[1] - 2.0e-18).abs() < 1.0e-32 && !ur.converged);
}

#[test]
fn verified_mfg_drifted_kink_and_monotone_hamiltonians() {
    const NX: usize = 33;
    const NT: usize = 2;
    let (mut u_k, mut m_k) = ([0.0; NX * (NT + 1)], [0.0; NX * (NT + 1)]);
    let (mut u_m, mut m_m) = ([0.0; NX * (NT + 1)], [0.0; NX * (NT + 1)]);
    let mut ws_buf = [0.0; mfg_1d_workspace_len(NX, NT)];
    let cfg = MfgConfig1D {
        space_min: 0.0,
        dx: 2.0 / ((NX - 1) as f64),
        dt: 0.01,
        viscosity: 0.0,
        nx: NX,
        nt: NT,
        max_iterations: 6,
        mann_alpha: 0.5,
        l1_tolerance: 1.0e-6,
    };
    let kink = DriftedKinkHam { p0: 0.6, kink: 0.2 };
    let (zero_c, unif) = (|_: f64, _: f64| 0.0, |_: f64| 0.5);
    let (v_term, q_term) = (
        |x: f64, _: f64| 2.0 * (x - 1.0).abs(),
        |x: f64, _: f64| 0.5 * (x - 1.0) * (x - 1.0),
    );
    let lin_c = |x: f64, m: f64| 0.1 * x + 0.05 * m;

    let (sk, sm) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut ws_buf);
        let a = solve_mfg_1d(
            &cfg, &kink, &zero_c, &v_term, &unif, &mut u_k, &mut m_k, &mut ws,
        )
        .unwrap();
        let b = solve_mfg_1d(
            &cfg,
            &MonotoneExpHam,
            &lin_c,
            &q_term,
            &unif,
            &mut u_m,
            &mut m_m,
            &mut ws,
        )
        .unwrap();
        (a, b)
    })
    .0;

    assert!(sk.iterations >= 1 && u_k[NX / 2].abs() < 1.0e-14 && sm.iterations >= 1);
    let mono_mass = m_m[NT * NX..(NT + 1) * NX].iter().sum::<f64>() * cfg.dx;
    assert!(u_m.iter().all(|v| v.is_finite()) && (mono_mass - 1.0).abs() < 1.0e-12);
}
