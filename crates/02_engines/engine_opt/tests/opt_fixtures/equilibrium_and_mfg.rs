//! Zero-allocation scaling, validation, and Hamiltonian tests for `engine_opt::{dp, mfg, nash}`.

use engine_opt::dp::{
    DenseTabularMdp, HowardDpConfig, solve_finite_horizon_dp, solve_infinite_horizon_dp,
};
use engine_opt::mfg::{MfgConfig1D, MfgHamiltonian, mfg_1d_workspace_len, solve_mfg_1d};
use engine_opt::nash::{
    PolymatrixConfig, solve_bimatrix_lemke_howson, solve_polymatrix_regret_matching,
};
use engine_opt::{OptError, ScalarWorkspace};
use verified_engine::engine::VerifiedEngine;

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
