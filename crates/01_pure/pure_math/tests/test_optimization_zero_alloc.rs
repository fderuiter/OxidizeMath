//! Zero-allocation runtime verification tests for initialized `Adam`, `SGD`, `ISTA`, `FISTA`,
//! `SimplexSolver`, `QuadraticProgram`, `ProjectedGradientSolver`, `LbfgsBSolver`,
//! `AugmentedLagrangianSolver`, `NelderMeadSolver`, `BrentMinimizer`, and `pareto` under `VerifiedAllocator`.

use approx::assert_relative_eq;
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};
use oxidize_core::rng::OxidizeRng;
use pure_math::pure_math::analysis::evolution::EvolutionEngine;
use pure_math::pure_math::analysis::optimization::{
    Adam, AdamState, AugmentedLagrangianConfig, AugmentedLagrangianSolver,
    AugmentedLagrangianWorkspace, BoxBounds, BrentMinimizer, L1RegularizedLeastSquares,
    LbfgsBConfig, LbfgsBSolver, LbfgsBWorkspace, LinearProgram, LpStatus, Minimizer1D,
    NelderMeadConfig, NelderMeadSolver, NelderMeadWorkspace, Optimizer, ParamType, ParetoWorkspace,
    ProjectedGradientConfig, ProjectedGradientSolver, ProjectedGradientWorkspace, ProximalConfig,
    ProximalWorkspace, QpConfig, QpStatus, QpWorkspace, QuadraticProgram, SGD, SimplexConfig,
    SimplexSolver, SimplexWorkspace, extract_pareto_frontier_indices_into,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

struct ZeroAllocSolverBench {
    lasso: L1RegularizedLeastSquares,
    lasso_a: DMatrix<f64>,
    lasso_y: DVector<f64>,
    lasso_x0: DVector<f64>,
    prox_ws: ProximalWorkspace,
    ista_x: DVector<f64>,
    fista_x: DVector<f64>,
    lp: LinearProgram,
    lp_ws: SimplexWorkspace,
    lp_x: DVector<f64>,
    lp_y: DVector<f64>,
    qp: QuadraticProgram,
    qp_ws: QpWorkspace,
    qp_x0: DVector<f64>,
    qp_x: DVector<f64>,
    qp_eq_m: DVector<f64>,
    qp_in_m: DVector<f64>,
    bounds: BoxBounds,
    box_x0: DVector<f64>,
    pg_ws: ProjectedGradientWorkspace,
    pg_x: DVector<f64>,
    lbfgs_ws: LbfgsBWorkspace,
    lbfgs_x: DVector<f64>,
    al_ws: AugmentedLagrangianWorkspace,
    al_x: DVector<f64>,
    nm_ws: NelderMeadWorkspace,
    nm_x: DVector<f64>,
    pareto_flat: [f64; 8],
    pareto_ws: ParetoWorkspace,
    pareto_idx: [usize; 4],
}

impl ZeroAllocSolverBench {
    fn preallocate() -> Self {
        Self {
            lasso: L1RegularizedLeastSquares::new(0.2),
            lasso_a: DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 1.0]),
            lasso_y: DVector::from_vec(vec![2.2, 0.1]),
            lasso_x0: DVector::zeros(2),
            prox_ws: ProximalWorkspace::new(2, 2),
            ista_x: DVector::zeros(2),
            fista_x: DVector::zeros(2),
            lp: LinearProgram::standard_le(
                DVector::from_vec(vec![-3.0, -2.0]),
                DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 2.0, 1.0]),
                DVector::from_vec(vec![4.0, 6.0]),
            )
            .expect("lp"),
            lp_ws: SimplexWorkspace::new(2, 2, 16),
            lp_x: DVector::zeros(2),
            lp_y: DVector::zeros(2),
            qp: QuadraticProgram::inequality_constrained(
                DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]),
                DVector::from_vec(vec![-2.0, -5.0]),
                DMatrix::from_row_slice(1, 2, &[1.0, 1.0]),
                DVector::from_vec(vec![2.0]),
            )
            .expect("qp"),
            qp_ws: QpWorkspace::new(2, 0, 1),
            qp_x0: DVector::zeros(2),
            qp_x: DVector::zeros(2),
            qp_eq_m: DVector::zeros(0),
            qp_in_m: DVector::zeros(1),
            bounds: BoxBounds::uniform(2, 0.0, 0.8).expect("bounds"),
            box_x0: DVector::from_vec(vec![0.1, 0.2]),
            pg_ws: ProjectedGradientWorkspace::new(2),
            pg_x: DVector::zeros(2),
            lbfgs_ws: LbfgsBWorkspace::new(2, 6),
            lbfgs_x: DVector::zeros(2),
            al_ws: AugmentedLagrangianWorkspace::new(2, 1, 0),
            al_x: DVector::zeros(2),
            nm_ws: NelderMeadWorkspace::new(2),
            nm_x: DVector::zeros(2),
            pareto_flat: [1.0, 4.0, 2.0, 2.0, 3.0, 5.0, 4.0, 1.0],
            pareto_ws: ParetoWorkspace::new(4),
            pareto_idx: [0usize; 4],
        }
    }

    #[verified_engine::verified]
    fn run_all_zero_alloc(&mut self) -> (LpStatus, QpStatus, f64, usize) {
        let p_cfg = ProximalConfig::default();
        let _ = self.lasso.solve_ista_with_workspace(
            &self.lasso_a,
            &self.lasso_y,
            &self.lasso_x0,
            &p_cfg,
            &mut self.prox_ws,
            &mut self.ista_x,
        );
        let _ = self.lasso.solve_fista_with_workspace(
            &self.lasso_a,
            &self.lasso_y,
            &self.lasso_x0,
            &p_cfg,
            &mut self.prox_ws,
            &mut self.fista_x,
        );
        let lp_res = SimplexSolver::new(SimplexConfig::default())
            .solve_with_workspace(&self.lp, &mut self.lp_ws, &mut self.lp_x, &mut self.lp_y)
            .map_or(LpStatus::Infeasible, |s| s.status);
        let qp_res = self
            .qp
            .solve_with_workspace(
                &self.qp_x0,
                &QpConfig::default(),
                &mut self.qp_ws,
                &mut self.qp_x,
                &mut self.qp_eq_m,
                &mut self.qp_in_m,
            )
            .map_or(QpStatus::Infeasible, |s| s.status);
        let _ = ProjectedGradientSolver::new(ProjectedGradientConfig::default())
            .solve_with_workspace(
                |x, g| {
                    g[0] = 2.0 * (x[0] - 1.2);
                    g[1] = 2.0 * (x[1] - 0.5);
                    (x[0] - 1.2).powi(2) + (x[1] - 0.5).powi(2)
                },
                &self.box_x0,
                &self.bounds,
                &mut self.pg_ws,
                &mut self.pg_x,
            );
        let _ = LbfgsBSolver::new(LbfgsBConfig::default()).solve_with_workspace(
            |x, g| {
                g[0] = 2.0 * (x[0] - 1.2);
                g[1] = 2.0 * (x[1] - 0.5);
                (x[0] - 1.2).powi(2) + (x[1] - 0.5).powi(2)
            },
            &self.box_x0,
            &self.bounds,
            &mut self.lbfgs_ws,
            &mut self.lbfgs_x,
        );
        let _ = AugmentedLagrangianSolver::new(AugmentedLagrangianConfig::default())
            .solve_with_workspace(
                |x, gf, gv, jg, _hv, _jh| {
                    gf[0] = 2.0 * (x[0] - 1.0);
                    gf[1] = 2.0 * (x[1] - 1.0);
                    gv[0] = x[0] + x[1] - 1.0;
                    jg[(0, 0)] = 1.0;
                    jg[(0, 1)] = 1.0;
                    (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2)
                },
                &self.box_x0,
                &self.bounds,
                &mut self.al_ws,
                &mut self.al_x,
            );
        let _ = NelderMeadSolver::new(NelderMeadConfig::default()).solve_with_workspace(
            |x| (x[0] - 0.5).powi(2) + (x[1] - 0.4).powi(2),
            &self.box_x0,
            &mut self.nm_ws,
            &mut self.nm_x,
        );
        let brent_x = BrentMinimizer::default()
            .minimize(|x| (x - 1.25).powi(2), -1.0, 3.0)
            .map_or(f64::NAN, |r| r.x_min);
        let p_count = extract_pareto_frontier_indices_into(
            &self.pareto_flat,
            4,
            2,
            1e-9,
            &mut self.pareto_ws,
            &mut self.pareto_idx,
        )
        .unwrap_or(0);
        (lp_res, qp_res, brent_x, p_count)
    }
}

#[test]
#[verified_engine::verified]
fn test_initialized_adam_and_sgd_updates_zero_heap_allocations() {
    let mut rng = OxidizeRng::new(0x0A11_0C00);
    let mut adam = Adam::<f64, (usize, ParamType)>::new(0.05).expect("valid Adam");
    let mut sgd = SGD::new(0.25_f64);
    let mut adam_mat = DMatrix::from_element(3, 4, 1.0_f64);
    let adam_mat_grad = DMatrix::from_element(3, 4, 0.2_f64);
    let mut adam_vec = DVector::from_element(5, -0.5_f64);
    let adam_vec_grad = DVector::from_element(5, -0.1_f64);
    let _ = adam.get_state((0, ParamType::Weight), (3, 4));
    let _ = adam.get_state((0, ParamType::Bias), (5, 1));

    let mut evo_adam_mat = DMatrix::from_element(2, 3, 0.75_f64);
    let mut evo_adam_mat_state = AdamState {
        m: DMatrix::zeros(2, 3),
        v: DMatrix::zeros(2, 3),
        t: 0,
    };
    let mut evo_adam_mat_aux = (
        DMatrix::from_element(2, 3, 0.15_f64),
        &mut evo_adam_mat_state,
    );
    let mut evo_adam_vec = DVector::from_element(4, 0.4_f64);
    let mut evo_adam_vec_state = AdamState {
        m: DMatrix::zeros(4, 1),
        v: DMatrix::zeros(4, 1),
        t: 0,
    };
    let mut evo_adam_vec_aux = (DVector::from_element(4, 0.05_f64), &mut evo_adam_vec_state);
    let mut sgd_mat = DMatrix::from_element(3, 4, 2.0_f64);
    let sgd_mat_grad = DMatrix::from_element(3, 4, 0.5_f64);
    let mut sgd_vec = DVector::from_element(5, 1.5_f64);
    let sgd_vec_grad = DVector::from_element(5, 0.4_f64);
    let mut evo_sgd_mat = DMatrix::from_element(2, 2, 1.0_f64);
    let mut evo_sgd_mat_grad = DMatrix::from_element(2, 2, 0.2_f64);
    let mut evo_sgd_vec = DVector::from_element(3, 1.0_f64);
    let mut evo_sgd_vec_grad = DVector::from_element(3, 0.2_f64);
    let mut bench = ZeroAllocSolverBench::preallocate();

    let ((), first_order_metrics) = VerifiedEngine::run_verified(|| {
        for _ in 0..16 {
            let _ = adam.update_matrix((0, ParamType::Weight), &mut adam_mat, &adam_mat_grad);
            let _ = adam.update_vector((0, ParamType::Bias), &mut adam_vec, &adam_vec_grad);
            let _ = adam.step(&mut evo_adam_mat, &mut evo_adam_mat_aux, &mut rng, 0.02);
            let _ = adam.step(&mut evo_adam_vec, &mut evo_adam_vec_aux, &mut rng, 0.02);
            let _ =
                Optimizer::<f64, usize>::update_matrix(&mut sgd, 0, &mut sgd_mat, &sgd_mat_grad);
            let _ =
                Optimizer::<f64, usize>::update_vector(&mut sgd, 1, &mut sgd_vec, &sgd_vec_grad);
            let _ = sgd.step(&mut evo_sgd_mat, &mut evo_sgd_mat_grad, &mut rng, 0.05);
            let _ = sgd.step(&mut evo_sgd_vec, &mut evo_sgd_vec_grad, &mut rng, 0.05);
        }
    });
    assert_eq!(first_order_metrics.memory_loads, 0);

    let ((lp_st, qp_st, brent_x, pareto_n), solver_metrics) =
        VerifiedEngine::run_verified(|| bench.run_all_zero_alloc());
    assert!(solver_metrics.memory_loads > 0);
    assert!(solver_metrics.function_calls >= 10);
    assert!(adam_mat[(0, 0)] < 1.0 && adam_vec[0] > -0.5);
    assert!(evo_adam_mat[(0, 0)] < 0.75 && evo_adam_vec[0] < 0.4);
    assert_relative_eq!(sgd_mat[(0, 0)], 2.0 - 16.0 * 0.25 * 0.5, epsilon = 1e-12);
    assert_relative_eq!(sgd_vec[0], 1.5 - 16.0 * 0.25 * 0.4, epsilon = 1e-12);
    assert_relative_eq!(
        evo_sgd_mat[(0, 0)],
        1.0 - 16.0 * 0.05 * 0.2,
        epsilon = 1e-12
    );
    assert_relative_eq!(evo_sgd_vec[0], 1.0 - 16.0 * 0.05 * 0.2, epsilon = 1e-12);
    assert_eq!(lp_st, LpStatus::Optimal);
    assert_eq!(qp_st, QpStatus::Optimal);
    assert_relative_eq!(bench.fista_x[0], 1.05, epsilon = 1e-5);
    assert_relative_eq!(bench.fista_x[1], 0.0, epsilon = 1e-8);
    assert_relative_eq!(bench.lp_x[0], 2.0, epsilon = 1e-9);
    assert_relative_eq!(bench.qp_x[0], 0.25, epsilon = 1e-6);
    assert_relative_eq!(bench.pg_x[0], 0.8, epsilon = 1e-6);
    assert_relative_eq!(bench.lbfgs_x[0], 0.8, epsilon = 1e-6);
    assert_relative_eq!(bench.al_x[0], 0.5, epsilon = 1e-4);
    assert_relative_eq!(bench.nm_x[0], 0.5, epsilon = 1e-4);
    assert_relative_eq!(brent_x, 1.25, epsilon = 1e-7);
    assert_eq!(pareto_n, 3);
}

#[test]
#[verified_engine::verified]
fn test_hardened_qp_backtracking_proximal_and_pareto_dedup_zero_alloc() {
    let qp_unb = QuadraticProgram::inequality_constrained(
        DMatrix::zeros(1, 1),
        DVector::from_vec(vec![-1.0]),
        DMatrix::from_row_slice(1, 1, &[-1.0]),
        DVector::from_vec(vec![0.0]),
    )
    .expect("zero-curvature QP");
    let mut qp_ws = QpWorkspace::new(1, 0, 1);
    let qp_x0 = DVector::zeros(1);
    let mut qp_x = DVector::zeros(1);
    let mut qp_eq = DVector::zeros(0);
    let mut qp_in = DVector::zeros(1);

    let lasso = L1RegularizedLeastSquares::new(0.1);
    let a = DMatrix::from_row_slice(2, 2, &[10.0, -10.0, 0.0, 1.0]);
    let y = DVector::from_vec(vec![5.0, 1.0]);
    let x0 = DVector::zeros(2);
    let mut prox_ws = ProximalWorkspace::new(2, 2);
    let mut x_out = DVector::zeros(2);

    let pareto_flat = [0.0, 1.0, 1e-6, 1.0 - 1e-6, 0.5, 0.5, 1.0, 0.0];
    let mut pareto_ws = ParetoWorkspace::new(4);
    let mut pareto_idx = [0usize; 4];

    let ((qp_st, fista_ok, p_count), _metrics) = VerifiedEngine::run_verified(|| {
        let qp_st = qp_unb
            .solve_with_workspace(
                &qp_x0,
                &QpConfig::default(),
                &mut qp_ws,
                &mut qp_x,
                &mut qp_eq,
                &mut qp_in,
            )
            .map_or(QpStatus::Infeasible, |s| s.status);
        let fista_ok = lasso
            .solve_fista_with_workspace(
                &a,
                &y,
                &x0,
                &ProximalConfig::default(),
                &mut prox_ws,
                &mut x_out,
            )
            .is_ok_and(|s| s.converged);
        let p_count = extract_pareto_frontier_indices_into(
            &pareto_flat,
            4,
            2,
            1e-4,
            &mut pareto_ws,
            &mut pareto_idx,
        )
        .unwrap_or(0);
        (qp_st, fista_ok, p_count)
    });
    assert_eq!(qp_st, QpStatus::Unbounded);
    assert!(fista_ok);
    assert_eq!(p_count, 3);
}
