//! Reusable zero-allocation test models and KKT assertions for `verified_opt_solvers`.

mod equilibrium_and_mfg;
mod ilqr_convergence;
mod validation;

pub(crate) use ilqr_convergence::verify_small_cost_lqr_and_cubic_dyn;
pub(crate) use validation::{verify_ilqr_entry_validation, verify_mpc_entry_validation};

use engine_linalg::mat_idx;
use engine_opt::ilqr::{
    ControlModel, IlqrConfig, QuadraticBoxCost, StageCost, ilqr_workspace_len, solve_ilqr,
};
use engine_opt::mpc::{MpcConfig, MpcProblem, mpc_workspace_len, solve_mpc};
use engine_opt::{OptError, ScalarWorkspace};
use verified_engine::engine::VerifiedEngine;

pub(crate) struct CoupledChainModel<const NX: usize, const NU: usize>;

impl<const NX: usize, const NU: usize> ControlModel for CoupledChainModel<NX, NU> {
    fn state_dim(&self) -> usize {
        NX
    }
    fn control_dim(&self) -> usize {
        NU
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
        fx.fill(0.0);
        for i in 0..NX {
            let next_i = (i + 1) % NX;
            let mut val = 0.90 * x[i] + 0.05 * x[next_i];
            fx[mat_idx(i, i, NX)] = 0.90;
            fx[mat_idx(i, next_i, NX)] += 0.05;
            for (j, &u_j) in u.iter().enumerate().take(NU) {
                let b = if i % NU == j { 0.35 } else { 0.04 };
                val += b * u_j;
                fu[mat_idx(i, j, NU)] = b;
            }
            x_next[i] = val;
        }
        Ok(())
    }
}

pub(crate) fn verify_high_dim_case<const H: usize, const NX: usize, const NU: usize>() {
    let model = CoupledChainModel::<NX, NU>;
    let (x0, q, qf, x_ref) = (vec![0.8; NX], vec![1.5; NX], vec![6.0; NX], vec![0.0; NX]);
    let (r, u_ref, u_lo, u_hi) = (
        vec![0.2; NU],
        vec![0.0; NU],
        vec![-0.75; NU],
        vec![0.75; NU],
    );
    let (x_lo, x_hi) = (vec![-5.0; NX], vec![5.0; NX]);
    let prob = MpcProblem {
        q_diag: &q,
        r_diag: &r,
        qf_diag: &qf,
        x_ref: &x_ref,
        u_ref: &u_ref,
        u_min: &u_lo,
        u_max: &u_hi,
        x_min: &x_lo,
        x_max: &x_hi,
        state_penalty_weight: 20.0,
        state_margin: 0.0,
    };
    run_high_dim_solves::<H, NX, NU>(&model, &prob, &x0);
}

fn run_high_dim_solves<const H: usize, const NX: usize, const NU: usize>(
    model: &CoupledChainModel<NX, NU>,
    prob: &MpcProblem<'_>,
    x0: &[f64],
) {
    let (mut x_traj, mut u_traj, mut u0) =
        (vec![0.0; (H + 1) * NX], vec![0.0; H * NU], vec![0.0; NU]);
    let mut ws_buf = vec![0.0; mpc_workspace_len(H, NX, NU)];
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
    let ((s1, s2), _) = VerifiedEngine::run_verified(|| {
        let mut ws1 = ScalarWorkspace::new(&mut ws_buf[..ilqr_workspace_len(H, NX, NU)]);
        let cfg_i = IlqrConfig {
            horizon: H,
            ..Default::default()
        };
        let s1 = solve_ilqr(
            model,
            &cost,
            &cfg_i,
            x0,
            None,
            None,
            &mut x_traj,
            &mut u_traj,
            &mut ws1,
        )
        .expect("high-dim ilqr");
        u_traj.fill(0.0);
        let mut ws2 = ScalarWorkspace::new(&mut ws_buf);
        let cfg_m = MpcConfig {
            horizon: H,
            ..Default::default()
        };
        let s2 = solve_mpc(
            model,
            prob,
            &cfg_m,
            x0,
            &mut x_traj,
            &mut u_traj,
            &mut u0,
            &mut ws2,
        )
        .expect("high-dim mpc");
        (s1, s2)
    });
    assert!(s1.converged && s2.converged);
    assert!(
        u_traj
            .iter()
            .all(|&u| (-0.75 - 1e-12..=0.75 + 1e-12).contains(&u))
    );
}

pub(crate) struct CoupledTwoInputModel;

impl ControlModel for CoupledTwoInputModel {
    fn state_dim(&self) -> usize {
        2
    }
    fn control_dim(&self) -> usize {
        2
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
        x_next[0] = x[0] + u[0] + 0.85 * u[1];
        x_next[1] = x[1] + 0.35 * u[1];
        fx.copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
        fu.copy_from_slice(&[1.0, 0.85, 0.0, 0.35]);
        Ok(())
    }
}

pub(crate) fn assert_coupled_kkt(
    cost: &QuadraticBoxCost<'_>,
    x_traj: &[f64],
    u_traj: &[f64],
    u_lo: &[f64; 2],
    u_hi: &[f64; 2],
    h: usize,
) {
    let (mut adj, mut dxx) = ([0.0; 2], [0.0; 4]);
    cost.terminal_derivatives(&x_traj[h * 2..(h + 1) * 2], &mut adj, &mut dxx);
    for k in (0..h).rev() {
        let (mut lx, mut lu, mut luu, mut lux) = ([0.0; 2], [0.0; 2], [0.0; 4], [0.0; 4]);
        let (x_k, u_k) = (&x_traj[k * 2..(k + 1) * 2], &u_traj[k * 2..(k + 1) * 2]);
        cost.stage_derivatives(k, x_k, u_k, &mut lx, &mut lu, &mut dxx, &mut luu, &mut lux);
        let g = [lu[0] + adj[0], lu[1] + 0.85 * adj[0] + 0.35 * adj[1]];
        for j in 0..2 {
            let proj = (u_k[j] - g[j]).clamp(u_lo[j], u_hi[j]);
            assert!(
                (u_k[j] - proj).abs() < 1.0e-8,
                "KKT residual at ({k},{j}) = {}",
                (u_k[j] - proj).abs()
            );
        }
        adj = [lx[0] + adj[0], lx[1] + adj[1]];
    }
}

pub(crate) struct UphillLinearizationModel;

impl ControlModel for UphillLinearizationModel {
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
        x_next[0] = x[0] + u[0];
        x_next[1] = x[1] + 0.5 * u[0];
        fx.copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
        fu.copy_from_slice(&[-1.0, -0.5]);
        Ok(())
    }
}
