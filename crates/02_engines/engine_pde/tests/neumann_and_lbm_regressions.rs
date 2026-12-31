// [cite:engine_pde]
//! Zero-allocation regression tests for `MultigridPoissonSolver` `SymmetricNeumann`,
//! `FvmConservationStepper` Neumann mass conservation, and `D2Q9BgkStepper` obstacle handling.

use engine_pde::{
    D2Q9BgkStepper, FluxLimiter, FvmConservationStepper, GridBoundary, LbmBoundaryY,
    MultigridPoissonSolver, PdeError, ScalarWorkspace,
};
use math_commons::math_kernel::types::flatten_2d_index;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_multigrid_symmetric_neumann_second_order_zero_alloc() {
    let mg = MultigridPoissonSolver::try_new(1e-10, 40, 2, 2).unwrap();
    let tau = core::f64::consts::TAU;
    let mut errs = [0.0_f64; 2];

    for (idx, &n) in [17_usize, 33].iter().enumerate() {
        let h = 1.0 / ((n - 1) as f64);
        let mut rhs = vec![0.0_f64; n * n];
        let mut exact = vec![0.0_f64; n * n];
        for y in 0..n {
            for x in 0..n {
                let v = (tau * (x as f64) * h).cos() * (tau * (y as f64) * h).cos();
                let i = flatten_2d_index(x, y, n);
                exact[i] = v;
                rhs[i] = -2.0 * tau * tau * v;
            }
        }
        let mean = exact.iter().sum::<f64>() / ((n * n) as f64);
        for v in &mut exact {
            *v -= mean;
        }
        let mut u = vec![0.0_f64; n * n];
        let mut scratch = vec![0.0_f64; MultigridPoissonSolver::scratch_len_2d(n, n)];
        let (rep, metrics) = VerifiedEngine::run_verified(|| {
            let mut ws = ScalarWorkspace::new(&mut scratch);
            mg.solve_2d(
                &rhs,
                &mut u,
                n,
                n,
                h,
                h,
                GridBoundary::SymmetricNeumann,
                &mut ws,
            )
            .unwrap()
        });
        assert_eq!(metrics.heap_allocations, 0);
        assert!(
            rep.iterations <= 20,
            "SymmetricNeumann V-cycle should converge O(N), got {}",
            rep.iterations
        );
        errs[idx] = u
            .iter()
            .zip(&exact)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
    }
    let order = (errs[0] / errs[1]).log2();
    assert!(
        order > 1.9,
        "SymmetricNeumann multigrid order should be ~2, got {order} (errs={errs:?})"
    );
}

#[test]
fn test_fvm_1d_and_2d_neumann_mass_conservation_zero_alloc() {
    let fvm = FvmConservationStepper::new(FluxLimiter::Minmod);
    let mut s1 = vec![0.0_f64; FvmConservationStepper::scratch_len_1d(4)];
    let mut s2 = vec![0.0_f64; FvmConservationStepper::scratch_len_2d(6, 6)];

    for bc in [GridBoundary::Neumann, GridBoundary::SymmetricNeumann] {
        let mut u1 = [1.0, 2.0, 3.0, 4.0];
        let mut u2: Vec<f64> = (0..36).map(|i| 1.0 + (i as f64) * 0.1).collect();
        let m1_0: f64 = u1.iter().sum();
        let m2_0: f64 = u2.iter().sum();

        let (_, metrics) = VerifiedEngine::run_verified(|| {
            let mut ws1 = ScalarWorkspace::new(&mut s1);
            let mut ws2 = ScalarWorkspace::new(&mut s2);
            for _ in 0..5 {
                fvm.step_1d(&mut u1, 1.0, 0.25, bc, |v| v, |_| 1.0, &mut ws1)
                    .unwrap();
                fvm.step_2d(
                    &mut u2,
                    6,
                    6,
                    0.5,
                    0.5,
                    0.1,
                    bc,
                    |v| 0.8 * v,
                    |v| -0.5 * v,
                    |_| 0.8,
                    |_| 0.5,
                    &mut ws2,
                )
                .unwrap();
            }
        });
        assert_eq!(metrics.heap_allocations, 0);
        let m1_1: f64 = u1.iter().sum();
        let m2_1: f64 = u2.iter().sum();
        assert!(
            (m1_1 - m1_0).abs() < 1e-12,
            "1D FVM {bc:?} mass drift: {m1_0} -> {m1_1}"
        );
        assert!(
            (m2_1 - m2_0).abs() < 1e-12,
            "2D FVM {bc:?} mass drift: {m2_0} -> {m2_1}"
        );
    }
}

#[test]
fn test_lbm_obstacles_nan_prefill_and_init_validation_zero_alloc() {
    let mut f_src = vec![0.0_f64; 9 * 16];
    let mut f_dst = vec![0.0_f64; 9 * 16];
    assert_eq!(
        D2Q9BgkStepper::init_equilibrium(4, 4, f64::NAN, 0.0, 0.0, &mut f_src),
        Err(PdeError::InvalidParameter { parameter: "rho0" })
    );
    assert_eq!(
        D2Q9BgkStepper::init_equilibrium(4, 4, 1.0, f64::INFINITY, 0.0, &mut f_src),
        Err(PdeError::InvalidParameter { parameter: "ux0" })
    );
    assert_eq!(
        D2Q9BgkStepper::init_equilibrium(4, 4, 1.0, 0.0, f64::NEG_INFINITY, &mut f_src),
        Err(PdeError::InvalidParameter { parameter: "uy0" })
    );
    assert!(matches!(
        D2Q9BgkStepper::init_equilibrium(usize::MAX / 4, 1, 1.0, 0.0, 0.0, &mut f_src),
        Err(PdeError::InvalidGridDimension { .. })
    ));

    D2Q9BgkStepper::init_equilibrium(4, 4, 1.0, 0.02, 0.0, &mut f_src).unwrap();
    let mut obs = [false; 16];
    obs[5] = true;
    let mut rho = [f64::NAN; 16];
    let mut ux = [f64::NAN; 16];
    let mut uy = [f64::NAN; 16];
    let lbm = D2Q9BgkStepper::try_new(0.8, LbmBoundaryY::BounceBack).unwrap();

    let (rep, metrics) = VerifiedEngine::run_verified(|| {
        lbm.step_soa(
            4,
            4,
            &f_src,
            &mut f_dst,
            Some(&obs),
            &mut rho,
            &mut ux,
            &mut uy,
        )
        .unwrap()
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(rep.all_finite);
    assert_eq!((rho[5], ux[5], uy[5]), (0.0, 0.0, 0.0));
    assert!(rho.iter().all(|v| v.is_finite()));
    assert!(ux.iter().all(|v| v.is_finite()));
    assert!(uy.iter().all(|v| v.is_finite()));

    let mut scratch = vec![0.0_f64; 16];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    assert!(matches!(
        lbm.step_in_place(
            usize::MAX / 4,
            1,
            &mut f_src,
            None,
            &mut rho,
            &mut ux,
            &mut uy,
            &mut ws,
        ),
        Err(PdeError::InvalidGridDimension { .. })
    ));
}

fn assert_lbm_clean_row_parity(stepper: D2Q9BgkStepper, width: usize, height: usize) {
    let cells = width * height;
    let mut f_fast = vec![0.0_f64; 9 * cells];
    let mut f_ref = vec![0.0_f64; 9 * cells];
    for y in 0..height {
        for x in 0..width {
            let idx = flatten_2d_index(x, y, width);
            let ux = 0.03 * ((x as f64 + 1.0) / width as f64);
            let uy = -0.02 * ((y as f64 + 1.0) / height as f64);
            let eq = engine_pde::d2q9_equilibrium(1.0 + 0.01 * (x as f64), ux, uy);
            for (k, &val) in eq.iter().enumerate() {
                let off = flatten_2d_index(idx, k, cells);
                f_fast[off] = val;
                f_ref[off] = val;
            }
        }
    }
    let mut f_dst_fast = vec![0.0_f64; 9 * cells];
    let mut f_dst_ref = vec![0.0_f64; 9 * cells];
    let no_obs = vec![false; cells];
    let (mut r_f, mut ux_f, mut uy_f) = (vec![0.0; cells], vec![0.0; cells], vec![0.0; cells]);
    let (mut r_r, mut ux_r, mut uy_r) = (vec![0.0; cells], vec![0.0; cells], vec![0.0; cells]);

    let (rep_fast, metrics) = VerifiedEngine::run_verified(|| {
        stepper
            .step_soa(
                width,
                height,
                &f_fast,
                &mut f_dst_fast,
                None,
                &mut r_f,
                &mut ux_f,
                &mut uy_f,
            )
            .unwrap()
    });
    assert_eq!(metrics.heap_allocations, 0);
    let rep_ref = stepper
        .step_soa(
            width,
            height,
            &f_ref,
            &mut f_dst_ref,
            Some(&no_obs),
            &mut r_r,
            &mut ux_r,
            &mut uy_r,
        )
        .unwrap();
    assert!(rep_fast.all_finite && rep_ref.all_finite);
    for i in 0..cells {
        assert!((r_f[i] - r_r[i]).abs() < 1e-13);
        assert!((ux_f[i] - ux_r[i]).abs() < 1e-13);
        assert!((uy_f[i] - uy_r[i]).abs() < 1e-13);
    }
    for (a, b) in f_dst_fast.iter().zip(&f_dst_ref) {
        assert!((a - b).abs() < 1e-13);
    }
}

#[test]
fn test_lbm_clean_row_fast_path_remainders_and_boundary_y_parity_zero_alloc() {
    for boundary_y in [LbmBoundaryY::BounceBack, LbmBoundaryY::Periodic] {
        let stepper = D2Q9BgkStepper::try_new(0.72, boundary_y).unwrap();
        for &(width, height) in &[(2, 2), (2, 5), (6, 2), (6, 6), (7, 6), (8, 6), (9, 6)] {
            assert_lbm_clean_row_parity(stepper, width, height);
        }
    }
}

#[test]
fn test_lbm_clean_row_fast_path_nan_and_inf_propagation() {
    let (width, height) = (9, 6);
    let cells = width * height;
    let stepper = D2Q9BgkStepper::try_new(0.8, LbmBoundaryY::Periodic).unwrap();
    for &(x, y) in &[(2_usize, 3_usize), (7, 3)] {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut f_src = vec![0.0_f64; 9 * cells];
            let mut f_dst = vec![0.0_f64; 9 * cells];
            D2Q9BgkStepper::init_equilibrium(width, height, 1.0, 0.0, 0.0, &mut f_src).unwrap();
            f_src[flatten_2d_index(x, y, width)] = bad;
            let (mut rho, mut ux, mut uy) = (vec![0.0; cells], vec![0.0; cells], vec![0.0; cells]);
            let rep = stepper
                .step_soa(
                    width, height, &f_src, &mut f_dst, None, &mut rho, &mut ux, &mut uy,
                )
                .unwrap();
            assert!(!rep.all_finite);
        }
    }
}
