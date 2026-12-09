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
            OxidizeFitModel::Linear,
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
            OxidizeBoundaryCondition::Periodic,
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
