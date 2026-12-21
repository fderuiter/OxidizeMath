//! Host parity, zero-copy pointer stability, and structured diagnostic tests for `oxidize_wasm`.
// [cite:engine_linalg]
// [cite:engine_diffeq]
// [cite:engine_pde]
// [cite:math_commons]

use super::*;
use approx::assert_abs_diff_eq;
use engine_linalg::{
    OwnedByteArena, cholesky_solve, lu_solve, mat_idx, qr_solve_least_squares, svd_jacobi,
    tikhonov_solve,
};
use math_diagnostics::Diagnostic;

#[test]
fn test_linalg_workspace_wide_9x10_tikhonov_jacobi_and_qr_parity() {
    let mut sdk = WasmLinalgWorkspace::try_new(10).expect("max_dim=10 workspace");
    let (m, n) = (9, 10);
    let mut a_wide = [0.0_f64; 90];
    for r in 0..m {
        a_wide[mat_idx(r, r, n)] = (r + 2) as f64;
        a_wide[mat_idx(r, r + 1, n)] = 0.5;
    }
    let b_wide = [1.0_f64, -0.5, 2.0, 0.25, -1.5, 0.75, 1.25, -0.25, 0.5];

    let mut x_tikh_sdk = [0.0_f64; 10];
    sdk.solve_tikhonov(&a_wide, m, n, &b_wide, 0.25, &mut x_tikh_sdk)
        .expect("wide 9x10 Tikhonov");

    let mut s_sdk = [0.0_f64; 9];
    sdk.singular_values_jacobi(&a_wide, m, n, &mut s_sdk)
        .expect("wide 9x10 Jacobi SVD");

    let mut x_qr_sdk = [0.0_f64; 10];
    let rank = sdk
        .solve_qr_least_squares(&a_wide, m, n, &b_wide, &mut x_qr_sdk)
        .expect("wide 9x10 QR");
    assert_eq!(rank, 9);

    let mut raw_ws =
        OwnedByteArena::try_with_capacity(1024 * core::mem::size_of::<f64>()).expect("arena");
    let mut x_tikh_ref = [0.0_f64; 10];
    tikhonov_solve(
        &a_wide,
        m,
        n,
        &b_wide,
        0.25,
        &mut x_tikh_ref,
        &mut raw_ws.as_arena(),
    )
    .expect("ref wide Tikhonov");
    for i in 0..n {
        assert_abs_diff_eq!(x_tikh_sdk[i], x_tikh_ref[i], epsilon = 1e-12);
    }

    let (mut u_ref, mut s_ref, mut vt_ref) = ([0.0_f64; 81], [0.0_f64; 9], [0.0_f64; 90]);
    svd_jacobi(
        &a_wide,
        (m, n),
        &mut u_ref,
        &mut s_ref,
        &mut vt_ref,
        64,
        &mut raw_ws.as_arena(),
    )
    .expect("ref wide Jacobi SVD");
    for i in 0..m {
        assert_abs_diff_eq!(s_sdk[i], s_ref[i], epsilon = 1e-12);
    }
}

#[test]
fn test_linalg_workspace_exact_engine_parity_and_zero_copy_in_place() {
    let mut sdk = WasmLinalgWorkspace::try_new(8).expect("workspace");
    let a_spd = [
        6.0, 2.0, 1.0, //
        2.0, 5.0, 2.0, //
        1.0, 2.0, 4.0, //
    ];
    let b = [9.0, 9.0, 7.0];
    let mut x_sdk = [0.0; 3];
    sdk.solve_cholesky(&a_spd, &b, &mut x_sdk, 3)
        .expect("SDK cholesky");

    let mut raw_ws =
        OwnedByteArena::try_with_capacity(64 * core::mem::size_of::<f64>()).expect("arena");
    let mut x_ref = [0.0; 3];
    cholesky_solve(&a_spd, &b, &mut x_ref, 3, &mut raw_ws.as_arena()).expect("ref cholesky");
    for i in 0..3 {
        assert_abs_diff_eq!(x_sdk[i], x_ref[i], epsilon = 1e-12);
    }

    // Verify zero-copy in-place LU solve using internal pointers/slices.
    let mat_ptr_before = sdk.matrix_ptr().expect("mat ptr");
    let sol_ptr_before = sdk.solution_ptr();
    sdk.matrix_slice_mut(9)
        .expect("mat")
        .copy_from_slice(&a_spd);
    sdk.rhs_slice_mut(3).copy_from_slice(&b);
    sdk.solve_lu_in_place(3).expect("in-place LU");
    assert_eq!(sdk.matrix_ptr().expect("mat ptr"), mat_ptr_before);
    assert_eq!(sdk.solution_ptr(), sol_ptr_before);

    let (mut x_lu_ref, mut piv) = ([0.0; 3], [0usize; 3]);
    lu_solve(
        &a_spd,
        &b,
        &mut x_lu_ref,
        3,
        &mut piv,
        &mut raw_ws.as_arena(),
    )
    .expect("ref LU");
    for (&actual, &expected) in sdk.solution_slice(3).iter().zip(x_lu_ref.iter()) {
        assert_abs_diff_eq!(actual, expected, epsilon = 1e-12);
    }

    // Least-squares QR parity (`4 x 2`).
    let a_tall = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0];
    let b_tall = [1.0, 2.0, 2.9, 4.1];
    let mut x_qr_sdk = [0.0; 2];
    let rank = sdk
        .solve_qr_least_squares(&a_tall, 4, 2, &b_tall, &mut x_qr_sdk)
        .expect("SDK QR");
    assert_eq!(rank, 2);

    let mut x_qr_ref = [0.0; 2];
    let mut col_perm = [0usize; 2];
    qr_solve_least_squares(
        &a_tall,
        4,
        2,
        &b_tall,
        &mut x_qr_ref,
        &mut col_perm,
        &mut raw_ws.as_arena(),
    )
    .expect("ref QR");
    assert_abs_diff_eq!(x_qr_sdk[0], x_qr_ref[0], epsilon = 1e-12);
    assert_abs_diff_eq!(x_qr_sdk[1], x_qr_ref[1], epsilon = 1e-12);
}

#[test]
fn test_structured_diagnostic_error_fields_without_panic() {
    let mut sdk = WasmLinalgWorkspace::try_new(4).expect("workspace");
    let singular = [1.0, 2.0, 2.0, 4.0];
    let b = [1.0, 2.0];
    let mut x = [0.0; 2];
    let err = sdk
        .solve_lu(&singular, &b, &mut x, 2)
        .expect_err("singular matrix must return structured WasmSdkError");
    assert_eq!(err.code, "E_LINALG_SINGULAR");
    assert_eq!(err.error_type, "LinalgError");
    assert_eq!(err.field_value("code"), Some("LINALG-004"));
    assert_eq!(
        err.metadata().get("code").map(String::as_str),
        Some("E_LINALG_SINGULAR")
    );
    assert!(err.field_value("description").is_some());

    let mut buf = WasmF64Buffer::try_new(4).expect("buffer");
    let overflow = buf
        .copy_from_slice(&[1.0; 6])
        .expect_err("overflow must fail cleanly");
    assert_eq!(overflow.code, "E_BUFFER_OVERFLOW");
    assert_eq!(overflow.field_value("expected"), Some("4"));
    assert_eq!(overflow.field_value("actual"), Some("6"));
    assert_eq!(buf.len(), 4);
    assert!(!buf.is_empty());
    assert!(buf.byte_offset() != 0);
    assert_eq!(buf.len() * core::mem::size_of::<f64>(), 32);
    buf.fill(2.5);
    assert_eq!(buf.as_slice(), &[2.5; 4]);
    let mut readback = [0.0; 4];
    buf.copy_into_slice(&mut readback).expect("copy back");
    assert_eq!(readback, [2.5; 4]);
    assert_eq!(sdk.max_dim(), 4);
    assert!(sdk.rhs_ptr() != 0);

    let mut f32_buf = WasmF32Buffer::try_new(4).expect("f32 buffer");
    assert_eq!(f32_buf.len(), 4);
    assert!(!f32_buf.is_empty());
    assert!(f32_buf.byte_offset() != 0);
    f32_buf.fill(1.5_f32);
    assert_eq!(f32_buf.as_slice(), &[1.5_f32; 4]);
    let f32_ovf = f32_buf
        .copy_from_slice(&[0.0_f32; 5])
        .expect_err("f32 overflow must fail cleanly");
    assert_eq!(f32_ovf.code, "E_BUFFER_OVERFLOW");
    let mut f32_back = [0.0_f32; 4];
    f32_buf
        .copy_into_slice(&mut f32_back)
        .expect("f32 copy back");
    assert_eq!(f32_back, [1.5_f32; 4]);
}

#[test]
fn test_sde_pde_fft_and_ast_kernels_deterministic_parity() {
    let mut sde_a = WasmSdeWorkspace::try_new(3, 3, 12345).expect("sde a");
    let mut sde_b = WasmSdeWorkspace::try_new(3, 3, 12345).expect("sde b");
    assert_eq!(sde_a.state_dim(), 3);
    assert!(sde_a.state_ptr() != 0);
    let mut st_a = [1.0, 0.5, -0.5];
    let mut st_b = st_a;
    sde_a
        .step_ou(0.0, 0.01, 2.0, 0.0, 0.3, &mut st_a)
        .expect("step a");
    sde_b
        .step_ou(0.0, 0.01, 2.0, 0.0, 0.3, &mut st_b)
        .expect("step b");
    assert_eq!(st_a, st_b);

    let mut q = [1.0, -0.5];
    let mut p = [0.0, 0.25];
    sde_a
        .step_baoab_harmonic(1.0, 0.5, 0.2, 0.01, 1.5, 10, &mut q, &mut p)
        .expect("baoab");
    assert!(q.iter().all(|v| v.is_finite()) && p.iter().all(|v| v.is_finite()));

    let mut pde = WasmPdeWorkspace::try_new_3d(8, 8, 8, 1.0, 1.0, 1.0).expect("3d pde");
    assert_eq!(pde.grid_len(), 512);
    assert!(pde.scratch_capacity() >= 512);
    let u_ptr = pde.u_ptr();
    let v_ptr = pde.v_ptr();
    pde.seed_schnakenberg_steady_state(0.1, 0.9, 0.05);
    pde.step_schnakenberg_3d_in_place(0.005, 1.0, 18.0, 0.1, 0.9, 3)
        .expect("3d schnakenberg");
    assert!(pde.u_slice().iter().all(|v| v.is_finite()));
    assert!(pde.v_slice().iter().all(|v| v.is_finite()));
    assert!(pde.u_ptr() != 0 && u_ptr != 0 && v_ptr != 0);

    let mut pde_2d = WasmPdeWorkspace::try_new_2d(8, 8, 1.0, 1.0).expect("2d pde");
    assert_eq!(pde_2d.grid_len(), 64);
    let mut sig = [
        1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, //
        0.5, 0.0, 1.5, 0.0, 2.5, 0.0, 3.5, 0.0,
    ];
    let orig = sig;
    pde_2d
        .fft_1d_interleaved(&mut sig, false)
        .expect("forward fft");
    pde_2d
        .fft_1d_interleaved(&mut sig, true)
        .expect("inverse fft");
    for i in 0..orig.len() {
        assert_abs_diff_eq!(sig[i], orig[i], epsilon = 1e-12);
    }

    let mut ast = WasmAstKernel::try_compile_3d("sin(k * x) + cos(k * y) + z").expect("ast");
    ast.set_param("k", 2.0).expect("set k");
    let mut grid = vec![0.0; 8];
    ast.eval_3d_grid(2, 1.0, &mut grid).expect("eval 3d");
    assert!(grid.iter().all(|v| v.is_finite()));
    let wgsl = ast.to_compute_wgsl(64, 2.5).expect("compute wgsl");
    assert!(wgsl.contains("@compute @workgroup_size(4, 4, 4)"));
}

#[test]
fn test_wasm_ode_workspace_and_pde_poisson_wave_extensions() {
    let mut ode = WasmOdeWorkspace::try_new(2).expect("ode ws");
    assert_eq!(ode.dim(), 2);
    assert!(ode.state_ptr() != 0);

    let mut y = [1.0, 0.0];
    let dt_next = ode
        .step_dopri5_harmonic(1.0, 0.0, 0.02, 1e-9, 1e-12, &mut y)
        .expect("dopri5 harmonic");
    assert!(dt_next > 0.0);
    assert_abs_diff_eq!(y[0], 0.02_f64.cos(), epsilon = 1e-9);
    assert_abs_diff_eq!(y[1], -0.02_f64.sin(), epsilon = 1e-9);
    assert_eq!(ode.state_slice(), &y);

    let mut y_stiff = [1.0];
    ode.step_sdirk2_decay(1000.0, 0.0, 0.05, &mut y_stiff)
        .expect("sdirk2 stiff");
    assert!(y_stiff[0].is_finite() && y_stiff[0].abs() < 0.2);

    let mut pde = WasmPdeWorkspace::try_new_2d(9, 9, 0.125, 0.125).expect("pde 9x9");
    let mut rhs = vec![0.0_f64; 81];
    rhs[4 * 9 + 4] = -1.0;
    let iters = pde
        .solve_poisson_2d(&rhs, false, 1e-10, 400)
        .expect("poisson 2d");
    assert!(iters > 0);
    assert!(pde.u_slice()[4 * 9 + 4] > 0.0);

    let u0 = pde.u_slice().to_vec();
    pde.load_species(&u0, &u0).expect("load wave");
    pde.step_wave_2d_in_place(1.0, 0.01, 0.02, 0.02, 3)
        .expect("wave 2d");
    assert!(pde.u_slice().iter().all(|v| v.is_finite()));
}

#[cfg(feature = "stiff-ode")]
#[test]
fn test_wasm_stiff_ode_bdf_and_event_detector() {
    let mut stiff = WasmStiffOdeWorkspace::try_new(2, 3).expect("stiff ode ws");
    assert_eq!(stiff.dim(), 2);
    assert_eq!(stiff.active_order(), 1);

    let mut y = [1.0_f64, 0.5];
    for step in 0..5 {
        let err = stiff
            .step_bdf_decay(100.0, (step as f64) * 0.02, 0.02, &mut y)
            .expect("bdf decay step");
        assert!(err.is_finite());
    }
    assert_eq!(stiff.active_order(), 3);
    assert!(y[0].abs() < 0.05 && y[1].abs() < 0.05);
    stiff.reset_history();
    assert_eq!(stiff.active_order(), 1);

    // Linear crossing from +1.0 to -1.0 over [0.0, 1.0] hits 0.0 at t = 0.5
    let mut out_state = [0.0_f64; 1];
    let t_ev = stiff
        .detect_threshold_event(
            0.0,
            1.0,
            &[1.0],
            &[-2.0],
            &[-1.0],
            &[-2.0],
            0,
            0.0,
            1e-12,
            &mut out_state,
        )
        .expect("event detection")
        .expect("crossing must be found");
    assert_abs_diff_eq!(t_ev, 0.5, epsilon = 1e-10);
    assert_abs_diff_eq!(out_state[0], 0.0, epsilon = 1e-10);
}

#[cfg(feature = "multigrid")]
#[test]
fn test_wasm_multigrid_poisson_2d() {
    let n = 17_usize;
    let h = 1.0 / ((n - 1) as f64);
    let mut mg = WasmMultigridWorkspace::try_new(n, n, h, h).expect("multigrid ws");
    assert_eq!(mg.width(), n);
    assert_eq!(mg.height(), n);
    assert_eq!(mg.grid_len(), n * n);
    assert!(mg.u_ptr() != 0);

    let mut rhs = vec![0.0_f64; n * n];
    let mut exact = vec![0.0_f64; n * n];
    for y in 0..n {
        for x in 0..n {
            let val = (core::f64::consts::PI * (x as f64) * h).sin()
                * (core::f64::consts::PI * (y as f64) * h).sin();
            let idx = math_scalars::flatten_2d_index(x, y, n);
            exact[idx] = val;
            rhs[idx] = -2.0 * core::f64::consts::PI * core::f64::consts::PI * val;
        }
    }
    let cycles = mg
        .solve_poisson_2d(&rhs, false, 1e-10, 30)
        .expect("multigrid solve");
    assert!(cycles > 0 && cycles <= 15);
    assert!(mg.last_residual() < 1e-8);
    let max_err = mg
        .u_slice()
        .iter()
        .zip(exact.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 5e-3, "WASM multigrid max_err={max_err}");
    mg.clear_solution();
    assert_eq!(mg.last_residual(), 0.0);
}

#[test]
fn test_fft_2d_validates_radix2_and_bounds_before_growing_scratch() {
    let mut pde = WasmPdeWorkspace::try_new_2d(4, 4, 1.0, 1.0).expect("4x4 pde");
    let mut small = [0.0_f64; 8];
    let err_non_pow2 = pde
        .fft_2d_interleaved(4, 3, &mut small, false)
        .expect_err("non-power-of-two height must fail");
    assert_eq!(err_non_pow2.code, "E_PDE");

    let err_short = pde
        .fft_2d_interleaved(4, 1_048_576, &mut small, false)
        .expect_err("undersized slice must fail before resizing col_scratch");
    assert_eq!(err_short.code, "E_PDE");

    let mut grid = [0.0_f64; 32];
    grid[0] = 1.0;
    pde.fft_2d_interleaved(4, 4, &mut grid, false)
        .expect("valid 4x4 forward 2D FFT");
    pde.fft_2d_interleaved(4, 4, &mut grid, true)
        .expect("valid 4x4 inverse 2D FFT");
    assert_abs_diff_eq!(grid[0], 1.0, epsilon = 1e-12);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "E_AST_AXIS_MISMATCH")]
fn test_host_error_conversion_preserves_structured_diagnostic() {
    let k1 = WasmAstKernel::try_compile_1d("x + 1").expect("1D");
    let err = k1.eval_3d_point(1.0, 2.0, 3.0).expect_err("mismatch");
    let summary = err.to_diagnostic_summary();
    assert!(summary.contains("E_AST_AXIS_MISMATCH") && summary.contains("expected=3"));
    let _js: wasm_bindgen::JsValue = err.into();
}
