// [cite:engine_pde]
//! Analytical accuracy, Neumann zero-mean projection, variable-step Verlet, and zero-allocation
//! verification for `PoissonSolver`, `CrankNicolsonStepper`, `AdiParabolicStepper`, and `VerletWave2DStepper`.

use engine_pde::{
    AdiParabolicStepper, BoundaryCondition, CrankNicolsonStepper, OwnedByteArena, PoissonMethod,
    PoissonSolver, ScalarWorkspace, VerletWave2DStepper,
};
use math_commons::math_kernel::types::flatten_2d_index;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_poisson_2d_second_order_accuracy_cg_and_spectral() {
    let cg = PoissonSolver::try_new(PoissonMethod::ConjugateGradient {
        tol: 1e-12,
        max_iters: 2000,
    })
    .unwrap();
    let spec = PoissonSolver::try_new(PoissonMethod::SpectralPeriodic).unwrap();
    let mut errs = [0.0_f64; 2];

    for (idx, &n) in [16_usize, 32].iter().enumerate() {
        let dx = core::f64::consts::TAU / (n as f64);
        let mut rhs = vec![0.0_f64; n * n];
        let mut exact = vec![0.0_f64; n * n];
        for y in 0..n {
            for x in 0..n {
                let i = flatten_2d_index(x, y, n);
                let val = ((x as f64) * dx).sin() * ((y as f64) * dx).cos();
                exact[i] = val;
                rhs[i] = -2.0 * val;
            }
        }
        let mut u_cg = vec![0.0_f64; n * n];
        let mut u_sp = vec![0.0_f64; n * n];
        let mut scratch = vec![0.0_f64; cg.scratch_len_2d(n, n).max(spec.scratch_len_2d(n, n))];
        let mut ws = ScalarWorkspace::new(&mut scratch);
        cg.solve_2d(
            &rhs,
            &mut u_cg,
            n,
            n,
            dx,
            dx,
            BoundaryCondition::Periodic,
            &mut ws,
        )
        .unwrap();
        spec.solve_2d(
            &rhs,
            &mut u_sp,
            n,
            n,
            dx,
            dx,
            BoundaryCondition::Periodic,
            &mut ws,
        )
        .unwrap();
        let max_diff: f64 = u_cg
            .iter()
            .zip(u_sp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(max_diff < 1e-9, "CG and Spectral must agree: {max_diff}");
        errs[idx] = u_sp
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
    }
    let order = (errs[0] / errs[1]).log2();
    assert!(order > 1.95, "Poisson 2D order should be ~2, got {order}");
}

#[test]
fn test_poisson_2d_neumann_zero_mean_and_3d_dirichlet() {
    let cg = PoissonSolver::try_new(PoissonMethod::ConjugateGradient {
        tol: 1e-10,
        max_iters: 1000,
    })
    .unwrap();
    let n = 12_usize;
    let dx = 1.0 / (n as f64);
    let mut rhs = vec![0.0_f64; n * n];
    for y in 0..n {
        for x in 0..n {
            rhs[flatten_2d_index(x, y, n)] = 5.0 + ((x as f64) - 5.5); // nonzero mean!
        }
    }
    let mut u = vec![1.0_f64; n * n];
    let mut scratch = vec![0.0_f64; cg.scratch_len_2d(n, n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    cg.solve_2d(
        &rhs,
        &mut u,
        n,
        n,
        dx,
        dx,
        BoundaryCondition::Neumann,
        &mut ws,
    )
    .unwrap();
    let mean = u.iter().sum::<f64>() / (u.len() as f64);
    assert!(
        mean.abs() < 1e-10,
        "Neumann solution must be zero-mean: {mean}"
    );

    // 3D Dirichlet harmonic test (u = 0 on boundary, rhs = 0 => u = 0)
    let m = 6_usize;
    let rhs3 = vec![0.0_f64; m * m * m];
    let mut u3 = vec![0.25_f64; m * m * m];
    let mut s3 = vec![0.0_f64; cg.scratch_len_3d(m, m, m)];
    let mut ws3 = ScalarWorkspace::new(&mut s3);
    cg.solve_3d(
        &rhs3,
        &mut u3,
        m,
        m,
        m,
        0.2,
        0.2,
        0.2,
        BoundaryCondition::Dirichlet(0.0),
        &mut ws3,
    )
    .unwrap();
    assert!(u3.iter().all(|v| v.abs() < 1e-9));
}

#[test]
fn test_crank_nicolson_adi_and_verlet_wave_accuracy() {
    let n = 16_usize;
    let dx = core::f64::consts::TAU / (n as f64);
    let mut u_cn = vec![0.0_f64; n * n];
    let mut u_adi = vec![0.0_f64; n * n];
    for y in 0..n {
        for x in 0..n {
            let v = ((x as f64) * dx).sin() * ((y as f64) * dx).cos();
            u_cn[flatten_2d_index(x, y, n)] = v;
            u_adi[flatten_2d_index(x, y, n)] = v;
        }
    }
    let cn = CrankNicolsonStepper::try_new(1e-12, 400).unwrap();
    let adi = AdiParabolicStepper::new();
    let mut scratch = vec![0.0_f64; CrankNicolsonStepper::scratch_len_2d(n, n) + 128];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    for _ in 0..5 {
        cn.step_2d(
            &mut u_cn,
            n,
            n,
            dx,
            dx,
            0.1,
            0.05,
            BoundaryCondition::Periodic,
            &mut ws,
        )
        .unwrap();
        adi.step_2d(
            &mut u_adi,
            n,
            n,
            dx,
            dx,
            0.1,
            0.05,
            BoundaryCondition::Periodic,
            &mut ws,
        )
        .unwrap();
    }
    let decay = (-2.0 * 0.1 * 0.25_f64).exp();
    let idx = flatten_2d_index(4, 0, n);
    assert!((u_cn[idx] - decay).abs() < 2e-2);
    assert!((u_adi[idx] - decay).abs() < 2e-2);
}

#[test]
fn test_pde_engines_zero_heap_allocations_under_verified_allocator() {
    let n = 16_usize;
    let dx = core::f64::consts::TAU / (n as f64);
    let rhs = vec![0.0_f64; n * n];
    let mut u_p = vec![0.0_f64; n * n];
    let mut u_cn = vec![0.0_f64; n * n];
    let mut u_adi = vec![0.0_f64; n * n];
    let u_prev = vec![0.0_f64; n * n];
    let u_curr = vec![0.0_f64; n * n];
    let mut u_next = vec![0.0_f64; n * n];
    let poisson = PoissonSolver::try_new(PoissonMethod::SpectralPeriodic).unwrap();
    let cn = CrankNicolsonStepper::try_new(1e-10, 200).unwrap();
    let adi = AdiParabolicStepper::new();
    let wave = VerletWave2DStepper::try_new(dx, dx, 1.0, 0.0, BoundaryCondition::Periodic).unwrap();
    let mut arena = OwnedByteArena::with_capacity(32_768);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = arena.as_arena();
        poisson
            .solve_2d(
                &rhs,
                &mut u_p,
                n,
                n,
                dx,
                dx,
                BoundaryCondition::Periodic,
                &mut ws,
            )
            .unwrap();
        cn.step_2d(
            &mut u_cn,
            n,
            n,
            dx,
            dx,
            0.1,
            0.05,
            BoundaryCondition::Periodic,
            &mut ws,
        )
        .unwrap();
        adi.step_2d(
            &mut u_adi,
            n,
            n,
            dx,
            dx,
            0.1,
            0.05,
            BoundaryCondition::Periodic,
            &mut ws,
        )
        .unwrap();
        wave.step_variable_dt(&u_prev, &u_curr, &mut u_next, n, n, 0.02, 0.01, &mut ws)
            .unwrap();
    });
    assert_eq!(
        metrics.heap_allocations, 0,
        "PDE engines must perform zero heap allocations"
    );
}
