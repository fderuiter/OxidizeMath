//! Entry validation regression fixtures for `engine_opt::{ilqr, mpc}`.

use super::CoupledChainModel;
use engine_opt::ilqr::{
    ControlModel, IlqrConfig, QuadraticBoxCost, ilqr_workspace_len, solve_ilqr,
};
use engine_opt::mpc::{MpcConfig, MpcProblem, mpc_workspace_len, solve_mpc};
use engine_opt::{OptError, ScalarWorkspace};

struct ZeroDimModel(usize, usize);

impl ControlModel for ZeroDimModel {
    fn state_dim(&self) -> usize {
        self.0
    }
    fn control_dim(&self) -> usize {
        self.1
    }
    fn step_and_linearize(
        &self,
        _step: usize,
        _x: &[f64],
        _u: &[f64],
        _x_next: &mut [f64],
        _fx: &mut [f64],
        _fu: &mut [f64],
    ) -> Result<(), OptError> {
        Ok(())
    }
}

pub(crate) fn verify_ilqr_entry_validation() {
    const H: usize = 3;
    let model = CoupledChainModel::<2, 1>;
    let cost = QuadraticBoxCost {
        q_diag: &[1.0, 1.0],
        r_diag: &[0.1],
        qf_diag: &[2.0, 2.0],
        x_ref: &[0.0, 0.0],
        u_ref: &[0.0],
        x_min: None,
        x_max: None,
        bound_weight: 0.0,
    };
    let (mut x_traj, mut u_traj) = ([0.0; (H + 1) * 2], [0.0; H]);
    let mut ws_buf = [0.0; ilqr_workspace_len(H, 2, 1)];
    let mut ws = ScalarWorkspace::new(&mut ws_buf);

    for bad_h in [usize::MAX, usize::MAX / 2 + 1] {
        let cfg = IlqrConfig {
            horizon: bad_h,
            ..Default::default()
        };
        let res = solve_ilqr(
            &model,
            &cost,
            &cfg,
            &[0.0, 0.0],
            None,
            None,
            &mut x_traj,
            &mut u_traj,
            &mut ws,
        );
        assert_eq!(res, Err(OptError::InvalidDimension));
    }
    verify_ilqr_bound_cases(&model, &cost, H, &mut x_traj, &mut u_traj, &mut ws);
}

fn verify_ilqr_bound_cases(
    model: &CoupledChainModel<2, 1>,
    cost: &QuadraticBoxCost<'_>,
    horizon: usize,
    x_traj: &mut [f64],
    u_traj: &mut [f64],
    ws: &mut ScalarWorkspace<'_, f64>,
) {
    let cfg = IlqrConfig {
        horizon,
        ..Default::default()
    };
    type BoundCase<'a> = (Option<&'a [f64]>, Option<&'a [f64]>, OptError);
    let bad_bounds: [BoundCase<'_>; 7] = [
        (Some(&[f64::NAN]), Some(&[1.0]), OptError::NonFiniteInput),
        (Some(&[-1.0]), Some(&[f64::NAN]), OptError::NonFiniteInput),
        (Some(&[f64::NAN]), None, OptError::NonFiniteInput),
        (None, Some(&[f64::NAN]), OptError::NonFiniteInput),
        (Some(&[f64::INFINITY]), None, OptError::InvalidParameter),
        (None, Some(&[f64::NEG_INFINITY]), OptError::InvalidParameter),
        (
            Some(&[f64::INFINITY]),
            Some(&[f64::INFINITY]),
            OptError::InvalidParameter,
        ),
    ];
    for (lo, hi, expected) in bad_bounds {
        let res = solve_ilqr(model, cost, &cfg, &[0.5, -0.5], lo, hi, x_traj, u_traj, ws);
        assert_eq!(res, Err(expected));
    }
    let stats = solve_ilqr(
        model,
        cost,
        &cfg,
        &[0.5, -0.5],
        Some(&[f64::NEG_INFINITY]),
        Some(&[f64::INFINITY]),
        x_traj,
        u_traj,
        ws,
    )
    .expect("disabled infinite bounds must remain valid");
    assert!(stats.total_cost.is_finite());
}

pub(crate) fn verify_mpc_entry_validation() {
    const H: usize = 3;
    let cfg = MpcConfig {
        horizon: H,
        ..Default::default()
    };
    let mut ws_buf = [0.0; mpc_workspace_len(H, 2, 1)];
    let mut ws = ScalarWorkspace::new(&mut ws_buf);
    verify_mpc_zero_dims(&cfg, &mut ws);
    verify_mpc_nonfinite_inputs(&cfg, &mut ws);
    verify_mpc_bad_and_overflowing_bounds(&cfg, &mut ws);
}

fn verify_mpc_zero_dims(cfg: &MpcConfig, ws: &mut ScalarWorkspace<'_, f64>) {
    let zero_x = MpcProblem {
        q_diag: &[],
        r_diag: &[0.1],
        qf_diag: &[],
        x_ref: &[],
        u_ref: &[0.0],
        u_min: &[-1.0],
        u_max: &[1.0],
        x_min: &[],
        x_max: &[],
        state_penalty_weight: 10.0,
        state_margin: 0.0,
    };
    let r_x = solve_mpc(
        &ZeroDimModel(0, 1),
        &zero_x,
        cfg,
        &[],
        &mut [],
        &mut [0.0; 3],
        &mut [0.0; 1],
        ws,
    );
    assert_eq!(r_x, Err(OptError::InvalidDimension));

    let zero_u = MpcProblem {
        q_diag: &[1.0],
        r_diag: &[],
        qf_diag: &[1.0],
        x_ref: &[0.0],
        u_ref: &[],
        u_min: &[],
        u_max: &[],
        x_min: &[-1.0],
        x_max: &[1.0],
        state_penalty_weight: 10.0,
        state_margin: 0.0,
    };
    let r_u = solve_mpc(
        &ZeroDimModel(1, 0),
        &zero_u,
        cfg,
        &[0.0],
        &mut [0.0; 4],
        &mut [],
        &mut [],
        ws,
    );
    assert_eq!(r_u, Err(OptError::InvalidDimension));
}

fn base_mpc_problem<'a>() -> MpcProblem<'a> {
    MpcProblem {
        q_diag: &[1.0, 1.0],
        r_diag: &[0.1],
        qf_diag: &[2.0, 2.0],
        x_ref: &[0.0, 0.0],
        u_ref: &[0.0],
        u_min: &[-1.0],
        u_max: &[1.0],
        x_min: &[-5.0, -5.0],
        x_max: &[5.0, 5.0],
        state_penalty_weight: 10.0,
        state_margin: 0.0,
    }
}

fn verify_mpc_nonfinite_inputs(cfg: &MpcConfig, ws: &mut ScalarWorkspace<'_, f64>) {
    let model = CoupledChainModel::<2, 1>;
    let base = base_mpc_problem();
    let cases = [
        MpcProblem {
            q_diag: &[f64::NAN, 1.0],
            ..base
        },
        MpcProblem {
            qf_diag: &[1.0, f64::INFINITY],
            ..base
        },
        MpcProblem {
            r_diag: &[f64::NAN],
            ..base
        },
        MpcProblem {
            x_ref: &[f64::NEG_INFINITY, 0.0],
            ..base
        },
        MpcProblem {
            u_ref: &[f64::NAN],
            ..base
        },
        MpcProblem {
            x_min: &[f64::NAN, -5.0],
            ..base
        },
    ];
    let (mut x_traj, mut u_traj, mut u0) = ([0.0; 8], [0.0; 3], [0.0; 1]);
    for prob in cases {
        let res = solve_mpc(
            &model,
            &prob,
            cfg,
            &[0.0, 0.0],
            &mut x_traj,
            &mut u_traj,
            &mut u0,
            ws,
        );
        assert_eq!(res, Err(OptError::NonFiniteInput));
    }
}

fn verify_mpc_bad_and_overflowing_bounds(cfg: &MpcConfig, ws: &mut ScalarWorkspace<'_, f64>) {
    let model = CoupledChainModel::<2, 1>;
    let base = base_mpc_problem();
    let cases = [
        (
            MpcProblem {
                x_min: &[f64::INFINITY, -5.0],
                x_max: &[f64::INFINITY, 5.0],
                ..base
            },
            OptError::InvalidParameter,
        ),
        (
            MpcProblem {
                u_min: &[-1.0],
                u_max: &[f64::NEG_INFINITY],
                ..base
            },
            OptError::InvalidParameter,
        ),
        (
            MpcProblem {
                x_min: &[f64::MAX, -5.0],
                x_max: &[f64::INFINITY, 5.0],
                state_margin: 1.0e308,
                ..base
            },
            OptError::NumericalInstability,
        ),
        (
            MpcProblem {
                x_min: &[f64::NEG_INFINITY, -5.0],
                x_max: &[f64::MIN, 5.0],
                state_margin: 1.0e308,
                ..base
            },
            OptError::NumericalInstability,
        ),
    ];
    let (mut x_traj, mut u_traj, mut u0) = ([0.0; 8], [0.0; 3], [0.0; 1]);
    for (prob, expected) in cases {
        let res = solve_mpc(
            &model,
            &prob,
            cfg,
            &[0.0, 0.0],
            &mut x_traj,
            &mut u_traj,
            &mut u0,
            ws,
        );
        assert_eq!(res, Err(expected));
    }
}
