use crate::*;
use core::ffi::CStr;

fn c_buf_to_str(buf: &[core::ffi::c_char]) -> &str {
    let bytes: &[u8] = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
    let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    core::str::from_utf8(&bytes[..nul_pos]).unwrap_or("")
}

fn slice_f64(s: &[f64]) -> OxidizeSliceF64 {
    OxidizeSliceF64 {
        ptr: s.as_ptr(),
        len: s.len(),
    }
}

fn mut_slice_f64(s: &mut [f64]) -> OxidizeMutSliceF64 {
    OxidizeMutSliceF64 {
        ptr: s.as_mut_ptr(),
        len: s.len(),
    }
}

#[test]
fn test_ffi_version_and_lu_f64_f32() {
    let ver = unsafe { CStr::from_ptr(oxidize_ffi_version()) }
        .to_str()
        .expect("utf8 version");
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    let a = [2.0_f64, 1.0, 5.0, 3.0];
    let b = [3.0_f64, 8.0];
    let mut x = [0.0_f64; 2];
    let mut diag = OxidizeDiagnosticBuffer::default();
    let st = unsafe {
        oxidize_linalg_lu_solve_f64(
            slice_f64(&a),
            slice_f64(&b),
            mut_slice_f64(&mut x),
            2,
            &mut diag,
        )
    };
    assert_eq!(st, OxidizeStatus::Ok);
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 1.0).abs() < 1e-12);

    let a32 = [2.0_f32, 1.0, 5.0, 3.0];
    let b32 = [3.0_f32, 8.0];
    let mut x32 = [0.0_f32; 2];
    let st32 = unsafe {
        oxidize_linalg_lu_solve_f32(
            OxidizeSliceF32 {
                ptr: a32.as_ptr(),
                len: a32.len(),
            },
            OxidizeSliceF32 {
                ptr: b32.as_ptr(),
                len: b32.len(),
            },
            OxidizeMutSliceF32 {
                ptr: x32.as_mut_ptr(),
                len: x32.len(),
            },
            2,
            &mut diag,
        )
    };
    assert_eq!(st32, OxidizeStatus::Ok);
    assert!((x32[0] - 1.0).abs() < 1e-5);
}

#[test]
fn test_ffi_null_length_and_singular_diagnostics() {
    let b = [1.0_f64, 2.0];
    let mut x = [0.0_f64; 2];
    let mut diag = OxidizeDiagnosticBuffer::default();

    let null_a = OxidizeSliceF64 {
        ptr: core::ptr::null(),
        len: 4,
    };
    let null_st = unsafe {
        oxidize_linalg_lu_solve_f64(null_a, slice_f64(&b), mut_slice_f64(&mut x), 2, &mut diag)
    };
    assert_eq!(null_st, OxidizeStatus::NullPointer);
    assert_eq!(diag.status, OxidizeStatus::NullPointer);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-001");

    let singular = [1.0_f64, 2.0, 2.0, 4.0];
    let sing_st = unsafe {
        oxidize_linalg_lu_solve_f64(
            slice_f64(&singular),
            slice_f64(&b),
            mut_slice_f64(&mut x),
            2,
            &mut diag,
        )
    };
    assert_eq!(sing_st, OxidizeStatus::SingularMatrix);
    assert!(diag.field_count >= 1);
    assert!(!c_buf_to_str(&diag.message).is_empty());

    let dim_st = unsafe {
        oxidize_linalg_lu_solve_f64(
            slice_f64(&singular[..3]),
            slice_f64(&b),
            mut_slice_f64(&mut x),
            2,
            &mut diag,
        )
    };
    assert_eq!(dim_st, OxidizeStatus::InvalidDimension);
}

#[test]
fn test_ffi_qr_and_curve_fit() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let a_tall = [1.0_f64, 0.0, 1.0, 1.0, 1.0, 2.0];
    let b_tall = [1.0_f64, 3.0, 5.0];
    let mut x = [0.0_f64; 2];
    let mut rank = 0_usize;
    let st_qr = unsafe {
        oxidize_linalg_qr_least_squares_f64(
            slice_f64(&a_tall),
            3,
            2,
            slice_f64(&b_tall),
            mut_slice_f64(&mut x),
            &mut rank,
            &mut diag,
        )
    };
    assert_eq!(st_qr, OxidizeStatus::Ok);
    assert_eq!(rank, 2);
    assert!((x[0] - 1.0).abs() < 1e-12);

    let xs = [0.0_f64, 1.0, 2.0, 3.0];
    let ys = [1.0_f64, 3.0, 5.0, 7.0];
    let mut fit_res = OxidizeFitResult::default();
    let st_fit = unsafe {
        oxidize_opt_fit_model_f64(
            slice_f64(&xs),
            slice_f64(&ys),
            OxidizeFitModel::Linear as i32,
            false,
            &mut fit_res,
            &mut diag,
        )
    };
    assert_eq!(st_fit, OxidizeStatus::Ok);
    assert!(fit_res.r_squared > 0.999_999);
    assert_eq!(fit_res.coeff_len, 2);
}

#[test]
fn test_ffi_ode_and_pde_solvers() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let ode_a = [-1.0_f64];
    let ode_b = [0.0_f64];
    let mut ode_y = [1.0_f64];
    let st_ode = unsafe {
        oxidize_diffeq_rk4_linear_f64(
            slice_f64(&ode_a),
            slice_f64(&ode_b),
            mut_slice_f64(&mut ode_y),
            1,
            0.01,
            100,
            &mut diag,
        )
    };
    assert_eq!(st_ode, OxidizeStatus::Ok);
    assert!((ode_y[0] - (-1.0_f64).exp()).abs() < 1e-8);

    let n = 16_usize;
    let dx = core::f64::consts::TAU / (n as f64);
    let mut u: Vec<f64> = (0..n).map(|i| ((i as f64) * dx).sin()).collect();
    let st_pde = unsafe {
        oxidize_pde_crank_nicolson_1d_f64(
            mut_slice_f64(&mut u),
            dx,
            0.1,
            0.05,
            1,
            OxidizeBoundaryCondition::Periodic as i32,
            0.0,
            &mut diag,
        )
    };
    assert_eq!(st_pde, OxidizeStatus::Ok);
    assert!(u[4].is_finite());

    let mut fft_buf = [1.0_f64, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0];
    let st_fwd =
        unsafe { oxidize_pde_fft_1d_inplace_f64(mut_slice_f64(&mut fft_buf), false, &mut diag) };
    let st_inv =
        unsafe { oxidize_pde_fft_1d_inplace_f64(mut_slice_f64(&mut fft_buf), true, &mut diag) };
    assert_eq!(st_fwd, OxidizeStatus::Ok);
    assert_eq!(st_inv, OxidizeStatus::Ok);
    assert!((fft_buf[6] - 4.0).abs() < 1e-12);
}

#[test]
fn test_ffi_invalid_enum_tags() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let xs = [0.0_f64, 1.0, 2.0, 3.0];
    let ys = [1.0_f64, 3.0, 5.0, 7.0];
    let mut fit_res = OxidizeFitResult::default();
    let st_bad_model = unsafe {
        oxidize_opt_fit_model_f64(
            slice_f64(&xs),
            slice_f64(&ys),
            99,
            false,
            &mut fit_res,
            &mut diag,
        )
    };
    assert_eq!(st_bad_model, OxidizeStatus::InvalidParameter);
    assert_eq!(diag.status, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-004");

    let mut u = [0.0_f64; 11];
    let st_bad_bc = unsafe {
        oxidize_pde_crank_nicolson_1d_f64(
            mut_slice_f64(&mut u),
            0.1,
            0.5,
            0.05,
            1,
            -1,
            0.0,
            &mut diag,
        )
    };
    assert_eq!(st_bad_bc, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-005");
}

#[test]
fn test_ffi_dirichlet_values() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut u = [0.0_f64; 11];
    let st_nan_dir = unsafe {
        oxidize_pde_crank_nicolson_1d_f64(
            mut_slice_f64(&mut u),
            0.1,
            0.5,
            0.05,
            1,
            OxidizeBoundaryCondition::Dirichlet as i32,
            f64::NAN,
            &mut diag,
        )
    };
    assert_eq!(st_nan_dir, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-007");

    let st_dir = unsafe {
        oxidize_pde_crank_nicolson_1d_f64(
            mut_slice_f64(&mut u),
            0.1,
            0.5,
            0.1,
            200,
            OxidizeBoundaryCondition::Dirichlet as i32,
            25.0,
            &mut diag,
        )
    };
    assert_eq!(st_dir, OxidizeStatus::Ok);
    assert!((u[5] - 25.0).abs() < 1e-3);
}

#[test]
fn test_ffi_rejects_overlapping_lu_and_cholesky() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut a = [2.0_f64, 1.0, 5.0, 3.0];
    let mut b = [3.0_f64, 8.0];
    let a_view = OxidizeSliceF64 {
        ptr: a.as_ptr(),
        len: 4,
    };
    let b_view = OxidizeSliceF64 {
        ptr: b.as_ptr(),
        len: 2,
    };
    let b_mut = OxidizeMutSliceF64 {
        ptr: b.as_mut_ptr(),
        len: 2,
    };
    let a_mut = OxidizeMutSliceF64 {
        ptr: a.as_mut_ptr(),
        len: 2,
    };

    let st_lu = unsafe { oxidize_linalg_lu_solve_f64(a_view, b_view, b_mut, 2, &mut diag) };
    assert_eq!(st_lu, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let mut a32 = [2.0_f32, 1.0, 5.0, 3.0];
    let b32 = [3.0_f32, 8.0];
    let a32_view = OxidizeSliceF32 {
        ptr: a32.as_ptr(),
        len: 4,
    };
    let b32_view = OxidizeSliceF32 {
        ptr: b32.as_ptr(),
        len: 2,
    };
    let a32_sub = OxidizeMutSliceF32 {
        ptr: unsafe { a32.as_mut_ptr().add(1) },
        len: 2,
    };
    let st_lu32 = unsafe { oxidize_linalg_lu_solve_f32(a32_view, b32_view, a32_sub, 2, &mut diag) };
    assert_eq!(st_lu32, OxidizeStatus::InvalidParameter);

    let st_chol = unsafe { oxidize_linalg_cholesky_solve_f64(a_view, b_view, a_mut, 2, &mut diag) };
    assert_eq!(st_chol, OxidizeStatus::InvalidParameter);
}

#[test]
fn test_ffi_rejects_overlapping_qr_and_rk4() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let a = [2.0_f64, 1.0, 5.0, 3.0];
    let mut b = [3.0_f64, 8.0];
    let st_qr = unsafe {
        oxidize_linalg_qr_least_squares_f64(
            OxidizeSliceF64 {
                ptr: a.as_ptr(),
                len: 4,
            },
            2,
            2,
            OxidizeSliceF64 {
                ptr: b.as_ptr(),
                len: 2,
            },
            OxidizeMutSliceF64 {
                ptr: b.as_mut_ptr(),
                len: 2,
            },
            core::ptr::null_mut(),
            &mut diag,
        )
    };
    assert_eq!(st_qr, OxidizeStatus::InvalidParameter);

    let mut ode_y = [-1.0_f64];
    let st_ode = unsafe {
        oxidize_diffeq_rk4_linear_f64(
            OxidizeSliceF64 {
                ptr: ode_y.as_ptr(),
                len: 1,
            },
            OxidizeSliceF64 {
                ptr: b.as_ptr(),
                len: 1,
            },
            OxidizeMutSliceF64 {
                ptr: ode_y.as_mut_ptr(),
                len: 1,
            },
            1,
            0.01,
            10,
            &mut diag,
        )
    };
    assert_eq!(st_ode, OxidizeStatus::InvalidParameter);
}

#[test]
fn test_ffi_rejects_overlapping_rank_out_and_result_out() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut a = [1.0_f64, 0.0, 1.0, 1.0, 1.0, 2.0];
    let b = [1.0_f64, 3.0, 5.0];
    let mut x = [0.0_f64; 2];

    let st_rank_a = unsafe {
        oxidize_linalg_qr_least_squares_f64(
            slice_f64(&a),
            3,
            2,
            slice_f64(&b),
            mut_slice_f64(&mut x),
            a.as_mut_ptr().cast::<usize>(),
            &mut diag,
        )
    };
    assert_eq!(st_rank_a, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let st_rank_x = unsafe {
        oxidize_linalg_qr_least_squares_f64(
            slice_f64(&a),
            3,
            2,
            slice_f64(&b),
            OxidizeMutSliceF64 {
                ptr: x.as_mut_ptr(),
                len: x.len(),
            },
            x.as_mut_ptr().cast::<usize>(),
            &mut diag,
        )
    };
    assert_eq!(st_rank_x, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let mut fit_res = OxidizeFitResult::default();
    let xs_aliased = OxidizeSliceF64 {
        ptr: (&raw const fit_res).cast::<f64>(),
        len: 4,
    };
    let ys = [1.0_f64, 3.0, 5.0, 7.0];
    let st_fit = unsafe {
        oxidize_opt_fit_model_f64(
            xs_aliased,
            slice_f64(&ys),
            OxidizeFitModel::Linear as i32,
            false,
            &mut fit_res,
            &mut diag,
        )
    };
    assert_eq!(st_fit, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");
}
