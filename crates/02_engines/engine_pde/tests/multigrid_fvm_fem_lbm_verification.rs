// [cite:engine_pde]
//! Convergence, physical accuracy, and `VerifiedAllocator` zero-heap-allocation verification for
//! `MultigridPoissonSolver`, `FvmConservationStepper`, `CotangentFemSolver`, and `D2Q9BgkStepper`.

use engine_pde::{
    CotangentFemSolver, D2Q9BgkStepper, FluxLimiter, FvmConservationStepper, GridBoundary,
    LbmBoundaryY, MultigridPoissonSolver, OwnedByteArena, ScalarWorkspace,
};
use math_commons::math_kernel::types::flatten_2d_index;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_multigrid_poisson_2d_dirichlet_second_order() {
    let mg = MultigridPoissonSolver::try_new(1e-10, 40, 2, 2).unwrap();
    let mut errs = [0.0_f64; 2];

    for (idx, &n) in [17_usize, 33].iter().enumerate() {
        let h = 1.0 / ((n - 1) as f64);
        let mut rhs = vec![0.0_f64; n * n];
        let mut exact = vec![0.0_f64; n * n];
        for y in 0..n {
            for x in 0..n {
                let xv = (x as f64) * h;
                let yv = (y as f64) * h;
                let val = (core::f64::consts::PI * xv).sin() * (core::f64::consts::PI * yv).sin();
                let i = flatten_2d_index(x, y, n);
                exact[i] = val;
                rhs[i] = -2.0 * core::f64::consts::PI * core::f64::consts::PI * val;
            }
        }
        let mut u = vec![0.0_f64; n * n];
        let mut scratch = vec![0.0_f64; MultigridPoissonSolver::scratch_len_2d(n, n)];
        let mut ws = ScalarWorkspace::new(&mut scratch);
        let rep = mg
            .solve_2d(
                &rhs,
                &mut u,
                n,
                n,
                h,
                h,
                GridBoundary::Dirichlet(0.0),
                &mut ws,
            )
            .unwrap();
        assert!(
            rep.iterations <= 15,
            "V-cycle should converge in mesh-independent iterations, got {}",
            rep.iterations
        );
        errs[idx] = u
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
    }
    let order = (errs[0] / errs[1]).log2();
    assert!(
        order > 1.95,
        "Multigrid 2D Dirichlet order should be ~2, got {order} (errs={errs:?})"
    );
}

#[test]
fn test_multigrid_poisson_2d_periodic_accuracy() {
    let mg = MultigridPoissonSolver::try_new(1e-10, 40, 2, 2).unwrap();
    let np = 16_usize;
    let dx = core::f64::consts::TAU / (np as f64);
    let mut rhs_p = vec![0.0_f64; np * np];
    let mut exact_p = vec![0.0_f64; np * np];
    for y in 0..np {
        for x in 0..np {
            let val = ((x as f64) * dx).sin() * ((y as f64) * dx).cos();
            let i = flatten_2d_index(x, y, np);
            exact_p[i] = val;
            rhs_p[i] = -2.0 * val;
        }
    }
    let mut u_p = vec![0.0_f64; np * np];
    let mut scratch_p = vec![0.0_f64; MultigridPoissonSolver::scratch_len_2d(np, np)];
    let mut ws_p = ScalarWorkspace::new(&mut scratch_p);
    let rep_p = mg
        .solve_2d(
            &rhs_p,
            &mut u_p,
            np,
            np,
            dx,
            dx,
            GridBoundary::Periodic,
            &mut ws_p,
        )
        .unwrap();
    assert!(rep_p.residual_norm < 1e-8);
    let err_p = u_p
        .iter()
        .zip(exact_p.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(err_p < 2e-2, "Periodic multigrid accuracy error={err_p}");
}

#[test]
fn test_fvm_1d_burgers_shock_capturing() {
    // 1D Inviscid Burgers: u_t + (0.5 u^2)_x = 0 with localized top-hat pulse away from x = 0.
    // Right shock moves at s = (1.0 + 0.0) / 2 = 0.5 while zero-flux walls conserve total mass.
    let n = 100_usize;
    let dx = 1.0 / (n as f64);
    let dt = 0.4 * dx;
    let mut u = vec![0.0_f64; n];
    for (i, slot) in u.iter_mut().enumerate() {
        *slot = if (10..40).contains(&i) { 1.0 } else { 0.0 };
    }
    let init_tv: f64 = u.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    let fvm = FvmConservationStepper::new(FluxLimiter::VanLeer);
    let mut scratch = vec![0.0_f64; FvmConservationStepper::scratch_len_1d(n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);

    let steps = 50_usize;
    let t_final = (steps as f64) * dt;
    for _ in 0..steps {
        let cfl = fvm
            .step_1d(
                &mut u,
                dx,
                dt,
                GridBoundary::Neumann,
                |val| 0.5 * val * val,
                |val| val.abs(),
                &mut ws,
            )
            .unwrap();
        assert!(cfl <= 0.5, "CFL should stay bounded: {cfl}");
    }
    let final_tv: f64 = u.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    assert!(
        final_tv <= init_tv + 1e-12,
        "TVD violated: init_tv={init_tv}, final_tv={final_tv}"
    );
    assert!(u.iter().all(|&v| (-1e-12..=1.0 + 1e-12).contains(&v)));
    let expected_x = 0.4 + 0.5 * t_final;
    let shock_cell = u
        .iter()
        .rposition(|&v| v >= 0.5)
        .expect("shock transition exists")
        + 1;
    let measured_x = (shock_cell as f64) * dx;
    assert!(
        (measured_x - expected_x).abs() < 2.5 * dx,
        "Burgers shock position mismatch: expected={expected_x}, measured={measured_x}"
    );
}

#[test]
fn test_fvm_2d_periodic_conservation() {
    let fvm = FvmConservationStepper::new(FluxLimiter::VanLeer);
    let (w, h) = (16_usize, 16_usize);
    let mut u2 = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let rx = (x as f64) - 7.5;
            let ry = (y as f64) - 7.5;
            u2[flatten_2d_index(x, y, w)] = (-(rx * rx + ry * ry) / 8.0).exp();
        }
    }
    let mass0: f64 = u2.iter().sum();
    let mut s2 = vec![0.0_f64; FvmConservationStepper::scratch_len_2d(w, h)];
    let mut ws2 = ScalarWorkspace::new(&mut s2);
    for _ in 0..10 {
        fvm.step_2d(
            &mut u2,
            w,
            h,
            0.1,
            0.1,
            0.02,
            GridBoundary::Periodic,
            |v| 0.8 * v,
            |v| -0.5 * v,
            |_| 0.8,
            |_| 0.5,
            &mut ws2,
        )
        .unwrap();
    }
    let mass1: f64 = u2.iter().sum();
    assert!(
        (mass1 - mass0).abs() < 1e-11,
        "2D FVM periodic mass must be conserved: {mass0} -> {mass1}"
    );
}

fn build_unit_square_triangulation(m: usize) -> (Vec<[f64; 2]>, Vec<[usize; 3]>, Vec<bool>) {
    let n_side = m + 1;
    let h = 1.0 / (m as f64);
    let mut verts = Vec::with_capacity(n_side * n_side);
    let mut mask = Vec::with_capacity(n_side * n_side);
    for j in 0..n_side {
        for i in 0..n_side {
            verts.push([(i as f64) * h, (j as f64) * h]);
            mask.push(i == 0 || i == m || j == 0 || j == m);
        }
    }
    let mut tris = Vec::with_capacity(2 * m * m);
    for j in 0..m {
        for i in 0..m {
            let v00 = j * n_side + i;
            let v10 = v00 + 1;
            let v01 = (j + 1) * n_side + i;
            let v11 = v01 + 1;
            tris.push([v00, v10, v11]);
            tris.push([v00, v11, v01]);
        }
    }
    (verts, tris, mask)
}

#[test]
fn test_cotangent_fem_unstructured_triangle_second_order_convergence() {
    let fem = CotangentFemSolver::try_new(1e-12, 2000).unwrap();
    let mut errs = [0.0_f64; 2];

    for (idx, &m) in [8_usize, 16].iter().enumerate() {
        let (verts, tris, mask) = build_unit_square_triangulation(m);
        let nv = verts.len();
        let mut source = vec![0.0_f64; nv];
        let mut exact = vec![0.0_f64; nv];
        let dvals = vec![0.0_f64; nv];
        for (i, &[x, y]) in verts.iter().enumerate() {
            let val = (core::f64::consts::PI * x).sin() * (core::f64::consts::PI * y).sin();
            exact[i] = val;
            source[i] = 2.0 * core::f64::consts::PI * core::f64::consts::PI * val;
        }
        let max_nnz = CotangentFemSolver::max_csr_nnz(nv, tris.len());
        let mut row_ptr = vec![0_usize; nv + 1];
        let mut col_ind = vec![0_usize; max_nnz];
        let mut values = vec![0.0_f64; max_nnz];
        let mut rhs_buf = vec![0.0_f64; nv];
        let mut u = vec![0.0_f64; nv];
        let mut scratch = vec![0.0_f64; CotangentFemSolver::scratch_len(nv)];
        let mut ws = ScalarWorkspace::new(&mut scratch);

        let rep = fem
            .solve_poisson_mesh(
                &verts,
                &tris,
                &source,
                &mask,
                &dvals,
                &mut u,
                &mut row_ptr,
                &mut col_ind,
                &mut values,
                &mut rhs_buf,
                &mut ws,
            )
            .unwrap();
        assert!(rep.residual_norm < 1e-10);
        errs[idx] = u
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
    }
    let order = (errs[0] / errs[1]).log2();
    assert!(
        order > 1.9,
        "Cotangent FEM P1 order should be ~2, got {order} (errs={errs:?})"
    );
}

#[test]
fn test_lbm_d2q9_poiseuille_channel_flow_parabolic_profile() {
    let width = 4_usize;
    let height = 16_usize;
    let cells = width * height;
    let tau = 0.8;
    let fx = 1.0e-5;
    let stepper =
        D2Q9BgkStepper::try_new_with_forcing(tau, fx, 0.0, LbmBoundaryY::BounceBack).unwrap();
    let nu = stepper.viscosity();

    let mut f = vec![0.0_f64; 9 * cells];
    let mut rho = vec![1.0_f64; cells];
    let mut ux = vec![0.0_f64; cells];
    let mut uy = vec![0.0_f64; cells];
    D2Q9BgkStepper::init_equilibrium(width, height, 1.0, 0.0, 0.0, &mut f).unwrap();

    let mut scratch = vec![0.0_f64; D2Q9BgkStepper::scratch_len(width, height)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    for _ in 0..2500 {
        let rep = stepper
            .step_in_place(
                width, height, &mut f, None, &mut rho, &mut ux, &mut uy, &mut ws,
            )
            .unwrap();
        assert!(rep.all_finite);
    }
    let h_f = height as f64;
    let mut max_rel_err = 0.0_f64;
    let u_center_exact = fx * h_f * h_f / (8.0 * nu);
    for y in 0..height {
        let yp = (y as f64) + 0.5;
        let exact_u = (fx / (2.0 * nu)) * yp * (h_f - yp);
        let sim_u = ux[flatten_2d_index(1, y, width)];
        max_rel_err = max_rel_err.max((sim_u - exact_u).abs() / u_center_exact);
    }
    assert!(
        max_rel_err < 1.5e-2,
        "Poiseuille profile max relative error too large: {max_rel_err}"
    );
}

#[test]
fn test_multigrid_and_fvm_zero_heap_allocations_under_verified_allocator() {
    let n_mg = 9_usize;
    let h_mg = 1.0 / ((n_mg - 1) as f64);
    let rhs_mg = vec![-1.0_f64; n_mg * n_mg];
    let mut u_mg = vec![0.0_f64; n_mg * n_mg];
    let mg = MultigridPoissonSolver::try_new(1e-8, 30, 2, 2).unwrap();

    let mut u_fvm = vec![0.5_f64; 32];
    u_fvm[..10].fill(1.0);
    let fvm = FvmConservationStepper::new(FluxLimiter::Minmod);
    let mut arena = OwnedByteArena::with_capacity(65_536);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = arena.as_arena();
        mg.solve_2d(
            &rhs_mg,
            &mut u_mg,
            n_mg,
            n_mg,
            h_mg,
            h_mg,
            GridBoundary::Dirichlet(0.0),
            &mut ws,
        )
        .unwrap();
        fvm.step_1d(
            &mut u_fvm,
            0.05,
            0.01,
            GridBoundary::Neumann,
            |v| 0.5 * v * v,
            |v| v.abs(),
            &mut ws,
        )
        .unwrap();
    });
    assert_eq!(metrics.heap_allocations, 0);
}

#[test]
fn test_fem_and_lbm_zero_heap_allocations_under_verified_allocator() {
    let (verts, tris, mask) = build_unit_square_triangulation(4);
    let nv = verts.len();
    let source = vec![1.0_f64; nv];
    let dvals = vec![0.0_f64; nv];
    let max_nnz = CotangentFemSolver::max_csr_nnz(nv, tris.len());
    let mut row_ptr = vec![0_usize; nv + 1];
    let mut col_ind = vec![0_usize; max_nnz];
    let mut values = vec![0.0_f64; max_nnz];
    let mut rhs_fem = vec![0.0_f64; nv];
    let mut u_fem = vec![0.0_f64; nv];
    let fem = CotangentFemSolver::try_new(1e-10, 500).unwrap();

    let (lw, lh) = (6_usize, 6_usize);
    let lcells = lw * lh;
    let mut f_lbm = vec![0.0_f64; 9 * lcells];
    let mut rho = vec![1.0_f64; lcells];
    let mut ux = vec![0.0_f64; lcells];
    let mut uy = vec![0.0_f64; lcells];
    D2Q9BgkStepper::init_equilibrium(lw, lh, 1.0, 0.01, 0.0, &mut f_lbm).unwrap();
    let lbm =
        D2Q9BgkStepper::try_new_with_forcing(0.8, 1e-5, 0.0, LbmBoundaryY::BounceBack).unwrap();
    let mut arena = OwnedByteArena::with_capacity(65_536);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = arena.as_arena();
        fem.solve_poisson_mesh(
            &verts,
            &tris,
            &source,
            &mask,
            &dvals,
            &mut u_fem,
            &mut row_ptr,
            &mut col_ind,
            &mut values,
            &mut rhs_fem,
            &mut ws,
        )
        .unwrap();
        lbm.step_in_place(
            lw, lh, &mut f_lbm, None, &mut rho, &mut ux, &mut uy, &mut ws,
        )
        .unwrap();
    });
    assert_eq!(metrics.heap_allocations, 0);
}

#[test]
fn test_lbm_branchless_macroscopic_non_positive_and_non_finite_report() {
    let (r0, ux0, uy0) = engine_pde::lbm::d2q9_macroscopic_branchless(&[0.0; 9]);
    assert_eq!((r0, ux0, uy0), (0.0, 0.0, 0.0));
    assert!(r0.is_finite() && ux0.is_finite() && uy0.is_finite());

    let neg = [-1.0, 0.2, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let (rn, uxn, uyn) = engine_pde::lbm::d2q9_macroscopic_branchless(&neg);
    assert_eq!((rn, uxn, uyn), (0.0, 0.0, 0.0));
    assert!(rn.is_finite() && uxn.is_finite() && uyn.is_finite());

    let (w, h) = (4_usize, 4_usize);
    let cells = w * h;
    let mut f_src = vec![0.0_f64; 9 * cells];
    let mut f_dst = vec![0.0_f64; 9 * cells];
    let mut rho = vec![1.0_f64; cells];
    let mut ux = vec![0.0_f64; cells];
    let mut uy = vec![0.0_f64; cells];
    D2Q9BgkStepper::init_equilibrium(w, h, 1.0, 0.0, 0.0, &mut f_src).unwrap();
    f_src[5] = f64::NAN;
    let stepper = D2Q9BgkStepper::try_new(0.8, LbmBoundaryY::BounceBack).unwrap();
    let rep = stepper
        .step_soa(w, h, &f_src, &mut f_dst, None, &mut rho, &mut ux, &mut uy)
        .unwrap();
    assert!(!rep.all_finite);
}
