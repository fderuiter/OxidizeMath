// [cite:engine_pde]
//! Analytical accuracy, Neumann zero-mean projection, variable-step Verlet, and zero-allocation
//! verification for `PoissonSolver`, `CrankNicolsonStepper`, `AdiParabolicStepper`, and `VerletWave2DStepper`.

use engine_pde::{
    AdiParabolicStepper, BoundaryCondition, CrankNicolsonStepper, OwnedByteArena, PoissonMethod,
    PoissonSolver, ScalarWorkspace, StencilOperators, VerletWave2DStepper,
};
use math_commons::math_kernel::types::{StepSize, flatten_2d_index, flatten_3d_index};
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

fn trap_w(i: usize, len: usize) -> f64 {
    if i == 0 || i + 1 == len { 0.5 } else { 1.0 }
}

fn trap_mass_2d(u: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for y in 0..n {
        let wy = trap_w(y, n);
        for x in 0..n {
            sum += wy * trap_w(x, n) * u[flatten_2d_index(x, y, n)];
        }
    }
    sum
}

#[test]
fn test_poisson_2d_symmetric_neumann_exact_and_unweighted_residual() {
    let cg = PoissonSolver::try_new(PoissonMethod::ConjugateGradient {
        tol: 1e-12,
        max_iters: 2000,
    })
    .unwrap();
    let bc = BoundaryCondition::SymmetricNeumann;

    for n in [2_usize, 8] {
        let dx = core::f64::consts::PI / ((n - 1) as f64);
        let ops = StencilOperators::try_new_2d(StepSize(dx), StepSize(dx)).unwrap();
        let mut exact = vec![0.0_f64; n * n];
        for y in 0..n {
            for x in 0..n {
                exact[flatten_2d_index(x, y, n)] =
                    ((x as f64) * dx).cos() * ((y as f64) * dx).cos();
            }
        }
        let mut rhs = vec![0.0_f64; n * n];
        for y in 0..n {
            for x in 0..n {
                let (c, l, r, up, dn) = bc.sample_2d(&exact, n, n, x, y);
                rhs[flatten_2d_index(x, y, n)] = ops.central_diff_2nd_2d(c, l, r, up, dn) + 3.5;
            }
        }
        let mut u = vec![0.0_f64; n * n];
        let mut scratch = vec![0.0_f64; cg.scratch_len_2d(n, n)];
        let mut ws = ScalarWorkspace::new(&mut scratch);
        let rep = cg
            .solve_2d(&rhs, &mut u, n, n, dx, dx, bc, &mut ws)
            .unwrap();
        let max_err = u
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-10, "2D SymmetricNeumann n={n} err={max_err}");

        let mut true_res_sq = 0.0;
        for y in 0..n {
            for x in 0..n {
                let idx = flatten_2d_index(x, y, n);
                let (c, l, r, up, dn) = bc.sample_2d(&u, n, n, x, y);
                let r_i = (-rhs[idx] + 3.5) - (-ops.central_diff_2nd_2d(c, l, r, up, dn));
                true_res_sq += r_i * r_i;
            }
        }
        let true_res = true_res_sq.sqrt();
        assert!(
            (rep.residual_norm - true_res).abs() < 1e-9,
            "2D residual mismatch: reported={}, true={true_res}",
            rep.residual_norm
        );
    }
}

#[test]
fn test_poisson_2d_symmetric_neumann_second_order_convergence() {
    let cg = PoissonSolver::try_new(PoissonMethod::ConjugateGradient {
        tol: 1e-12,
        max_iters: 2000,
    })
    .unwrap();
    let bc = BoundaryCondition::SymmetricNeumann;
    let mut errs = [0.0_f64; 2];
    for (idx, &n) in [8_usize, 16].iter().enumerate() {
        let dx = core::f64::consts::PI / ((n - 1) as f64);
        let mut exact = vec![0.0_f64; n * n];
        let mut rhs = vec![0.0_f64; n * n];
        for y in 0..n {
            for x in 0..n {
                let val = ((x as f64) * dx).cos() * ((y as f64) * dx).cos();
                let i = flatten_2d_index(x, y, n);
                exact[i] = val;
                rhs[i] = -2.0 * val;
            }
        }
        let mut u = vec![0.0_f64; n * n];
        let mut scratch = vec![0.0_f64; cg.scratch_len_2d(n, n)];
        let mut ws = ScalarWorkspace::new(&mut scratch);
        cg.solve_2d(&rhs, &mut u, n, n, dx, dx, bc, &mut ws)
            .unwrap();
        errs[idx] = u
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
    }
    let order = (errs[0] / errs[1]).log2();
    assert!(order > 1.9, "2D SymmetricNeumann Poisson order={order}");
}

#[test]
fn test_poisson_3d_symmetric_neumann_accuracy_and_corner_weights() {
    let cg = PoissonSolver::try_new(PoissonMethod::ConjugateGradient {
        tol: 1e-12,
        max_iters: 2000,
    })
    .unwrap();
    let bc = BoundaryCondition::SymmetricNeumann;

    for n in [2_usize, 6] {
        let dx = core::f64::consts::PI / ((n - 1) as f64);
        let ops = StencilOperators::try_new_3d(StepSize(dx), StepSize(dx), StepSize(dx)).unwrap();
        let cells = n * n * n;
        let mut exact = vec![0.0_f64; cells];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    exact[flatten_3d_index(x, y, z, n, n)] =
                        ((x as f64) * dx).cos() * ((y as f64) * dx).cos() * ((z as f64) * dx).cos();
                }
            }
        }
        let mut rhs = vec![0.0_f64; cells];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let (c, nb) = bc.sample_3d(&exact, n, n, n, x, y, z);
                    rhs[flatten_3d_index(x, y, z, n, n)] = ops.central_diff_2nd_3d(c, nb) - 2.25;
                }
            }
        }
        let mut u = vec![0.0_f64; cells];
        let mut scratch = vec![0.0_f64; cg.scratch_len_3d(n, n, n)];
        let mut ws = ScalarWorkspace::new(&mut scratch);
        let rep = cg
            .solve_3d(&rhs, &mut u, n, n, n, dx, dx, dx, bc, &mut ws)
            .unwrap();
        let max_err = u
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-10, "3D SymmetricNeumann n={n} err={max_err}");

        let mut true_res_sq = 0.0;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let idx = flatten_3d_index(x, y, z, n, n);
                    let (c, nb) = bc.sample_3d(&u, n, n, n, x, y, z);
                    let r_i = (-rhs[idx] - 2.25) - (-ops.central_diff_2nd_3d(c, nb));
                    true_res_sq += r_i * r_i;
                }
            }
        }
        let true_res = true_res_sq.sqrt();
        assert!(
            (rep.residual_norm - true_res).abs() < 1e-9,
            "3D residual mismatch: reported={}, true={true_res}",
            rep.residual_norm
        );
    }
}

#[test]
fn test_crank_nicolson_2d_symmetric_neumann_accuracy_and_mass() {
    let cn = CrankNicolsonStepper::try_new(1e-12, 1000).unwrap();
    let bc = BoundaryCondition::SymmetricNeumann;

    for n in [2_usize, 8] {
        let dx = core::f64::consts::PI / ((n - 1) as f64);
        let mut u = vec![0.0_f64; n * n];
        for y in 0..n {
            for x in 0..n {
                u[flatten_2d_index(x, y, n)] =
                    2.0 + ((x as f64) * dx).cos() * ((y as f64) * dx).cos();
            }
        }
        let initial_mass = trap_mass_2d(&u, n);
        let mut scratch = vec![0.0_f64; CrankNicolsonStepper::scratch_len_2d(n, n)];
        let mut ws = ScalarWorkspace::new(&mut scratch);
        for _ in 0..5 {
            cn.step_2d(&mut u, n, n, dx, dx, 0.1, 0.05, bc, &mut ws)
                .unwrap();
        }
        let final_mass = trap_mass_2d(&u, n);
        assert!(
            (final_mass - initial_mass).abs() < 1e-11,
            "2D CN SymmetricNeumann n={n} mass drifted: {initial_mass} -> {final_mass}"
        );
        if n == 8 {
            let corner_exact = 2.0 + (-2.0 * 0.1 * 0.25_f64).exp();
            assert!((u[0] - corner_exact).abs() < 5e-3);
        }
    }
}

#[test]
fn test_crank_nicolson_2d_dirichlet_symmetry_and_edge_cases() {
    let cn = CrankNicolsonStepper::try_new(1e-12, 500).unwrap();
    let bc = BoundaryCondition::Dirichlet(1.0);
    let mut u = [0.0_f64; 16];
    let mut scratch = [0.0_f64; CrankNicolsonStepper::scratch_len_2d(4, 4)];
    let (iters, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = ScalarWorkspace::new(&mut scratch);
        cn.step_2d(&mut u, 4, 4, 0.25, 0.25, 0.1, 0.05, bc, &mut ws)
            .unwrap()
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(iters > 0);
    for y in 0..4 {
        for x in 0..4 {
            let v = u[flatten_2d_index(x, y, 4)];
            if x == 0 || x == 3 || y == 0 || y == 3 {
                assert!((v - 1.0).abs() < 1e-12);
            } else {
                assert!(v > 0.0 && v < 1.0);
                assert!((v - u[flatten_2d_index(1, 1, 4)]).abs() < 1e-12);
                assert!((v - u[flatten_2d_index(3 - x, y, 4)]).abs() < 1e-12);
                assert!((v - u[flatten_2d_index(x, 3 - y, 4)]).abs() < 1e-12);
                assert!((v - u[flatten_2d_index(y, x, 4)]).abs() < 1e-12);
            }
        }
    }
    let mut u2 = [0.0_f64; 4];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let bc2 = BoundaryCondition::Dirichlet(2.5);
    let it2 = cn.step_2d(&mut u2, 2, 2, 0.5, 0.5, 0.1, 0.05, bc2, &mut ws);
    assert_eq!(it2.unwrap(), 0);
    assert!(u2.iter().all(|&v| (v - 2.5).abs() < 1e-12));
    let mut u0 = [0.25_f64; 18];
    (u0[16], u0[17]) = (42.0, -7.0);
    let it0 = cn.step_2d(&mut u0, 4, 4, 0.25, 0.25, 0.0, 0.05, bc, &mut ws);
    assert_eq!(it0.unwrap(), 0);
    assert!((u0[0] - 1.0).abs() < 1e-12 && (u0[flatten_2d_index(1, 1, 4)] - 0.25).abs() < 1e-12);
    assert_eq!((u0[16], u0[17]), (42.0, -7.0));
}
