//! C ABI solver entrypoints wrapping `oxidizemath::solvers` with structured status codes.
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_pde]

use crate::ffi_safety::{
    maybe_diag_mut, validate_const_slice, validate_mut_slice, validate_out_ptr, write_solver_err,
};
use crate::types::{
    OxidizeBoundaryCondition, OxidizeDiagnosticBuffer, OxidizeFitModel, OxidizeFitResult,
    OxidizeMutSliceF32, OxidizeMutSliceF64, OxidizeSliceF32, OxidizeSliceF64, OxidizeStatus,
};
use core::ffi::c_char;
use oxidizemath::solvers::{
    fft_1d_inplace_f64, fit_curve_f64, integrate_linear_ode_rk4_f64, solve_cholesky_f64,
    solve_lu_f32, solve_lu_f64, solve_qr_least_squares_f64, step_crank_nicolson_1d_f64,
};

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Returns a static NUL-terminated ASCII string containing the `oxidize_ffi` crate version.
#[unsafe(no_mangle)]
#[must_use]
pub extern "C" fn oxidize_ffi_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Resets a caller-allocated [`OxidizeDiagnosticBuffer`] to [`OxidizeStatus::Ok`].
///
/// # Safety
/// If `diag_out` is non-null, it must point to a valid, writable `OxidizeDiagnosticBuffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_diagnostic_clear(diag_out: *mut OxidizeDiagnosticBuffer) {
    // SAFETY: `maybe_diag_mut` checks nullness and alignment before dereferencing.
    if let Some(buf) = unsafe { maybe_diag_mut(diag_out) } {
        *buf = OxidizeDiagnosticBuffer::default();
    }
}

/// Solves a dense square linear system $A x = b$ (`f64`) via partial-pivoting LU decomposition.
///
/// # Safety
/// `a`, `b`, and `x` must reference valid contiguous buffers for their declared lengths, and
/// `diag_out` must either be null or point to a valid writable `OxidizeDiagnosticBuffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_linalg_lu_solve_f64(
    a: OxidizeSliceF64,
    b: OxidizeSliceF64,
    x: OxidizeMutSliceF64,
    n: usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let a_slice = match unsafe { validate_const_slice(a.ptr, a.len, "a", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let b_slice = match unsafe { validate_const_slice(b.ptr, b.len, "b", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let x_slice = match unsafe { validate_mut_slice(x.ptr, x.len, "x", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    match solve_lu_f64(a_slice, b_slice, x_slice, n) {
        Ok(()) => {
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(err) => unsafe { write_solver_err(diag_out, &err) },
    }
}

/// Solves a dense square linear system $A x = b$ (`f32`) via partial-pivoting LU decomposition.
///
/// # Safety
/// `a`, `b`, and `x` must reference valid contiguous `f32` buffers for their declared lengths, and
/// `diag_out` must either be null or point to a valid writable `OxidizeDiagnosticBuffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_linalg_lu_solve_f32(
    a: OxidizeSliceF32,
    b: OxidizeSliceF32,
    x: OxidizeMutSliceF32,
    n: usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let a_slice = match unsafe { validate_const_slice(a.ptr, a.len, "a", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let b_slice = match unsafe { validate_const_slice(b.ptr, b.len, "b", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let x_slice = match unsafe { validate_mut_slice(x.ptr, x.len, "x", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    match solve_lu_f32(a_slice, b_slice, x_slice, n) {
        Ok(()) => {
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(err) => unsafe { write_solver_err(diag_out, &err) },
    }
}

/// Solves a symmetric positive-definite linear system $A x = b$ (`f64`) via Cholesky ($L L^T$).
///
/// # Safety
/// `a`, `b`, and `x` must reference valid contiguous `f64` buffers for their declared lengths, and
/// `diag_out` must either be null or point to a valid writable `OxidizeDiagnosticBuffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_linalg_cholesky_solve_f64(
    a: OxidizeSliceF64,
    b: OxidizeSliceF64,
    x: OxidizeMutSliceF64,
    n: usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let a_slice = match unsafe { validate_const_slice(a.ptr, a.len, "a", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let b_slice = match unsafe { validate_const_slice(b.ptr, b.len, "b", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let x_slice = match unsafe { validate_mut_slice(x.ptr, x.len, "x", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    match solve_cholesky_f64(a_slice, b_slice, x_slice, n) {
        Ok(()) => {
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(err) => unsafe { write_solver_err(diag_out, &err) },
    }
}

/// Solves $\min_x \|A x - b\|_2$ (`f64`) via Householder QR with column pivoting and writes the
/// numerical rank to `rank_out` (when non-null).
///
/// # Safety
/// `a`, `b`, and `x` must reference valid contiguous `f64` buffers; `rank_out` and `diag_out` must
/// each either be null or point to valid writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_linalg_qr_least_squares_f64(
    a: OxidizeSliceF64,
    m: usize,
    n: usize,
    b: OxidizeSliceF64,
    x: OxidizeMutSliceF64,
    rank_out: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let a_slice = match unsafe { validate_const_slice(a.ptr, a.len, "a", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let b_slice = match unsafe { validate_const_slice(b.ptr, b.len, "b", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let x_slice = match unsafe { validate_mut_slice(x.ptr, x.len, "x", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    match solve_qr_least_squares_f64(a_slice, m, n, b_slice, x_slice) {
        Ok(rank) => {
            if !rank_out.is_null() {
                if let Ok(slot) = unsafe { validate_out_ptr(rank_out, diag_out) } {
                    *slot = rank;
                } else {
                    return OxidizeStatus::MisalignedPointer;
                }
            }
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(err) => unsafe { write_solver_err(diag_out, &err) },
    }
}

/// Fits a canonical parametric [`OxidizeFitModel`] to paired `(xs, ys)` samples.
///
/// # Safety
/// `xs` and `ys` must reference valid contiguous `f64` buffers, `result_out` must point to a valid
/// writable `OxidizeFitResult`, and `diag_out` must be null or a valid writable diagnostic buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_opt_fit_model_f64(
    xs: OxidizeSliceF64,
    ys: OxidizeSliceF64,
    model: OxidizeFitModel,
    log_mode: bool,
    result_out: *mut OxidizeFitResult,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let xs_slice = match unsafe { validate_const_slice(xs.ptr, xs.len, "xs", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let ys_slice = match unsafe { validate_const_slice(ys.ptr, ys.len, "ys", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let out = match unsafe { validate_out_ptr(result_out, diag_out) } {
        Ok(r) => r,
        Err(st) => return st,
    };
    match fit_curve_f64(xs_slice, ys_slice, model.into_engine(), log_mode) {
        Ok(fit) => {
            let mut coeffs = [0.0_f64; 5];
            let src = fit.coefficients();
            let count = src.len().min(5);
            coeffs[..count].copy_from_slice(&src[..count]);
            *out = OxidizeFitResult {
                coeffs,
                coeff_len: count,
                r_squared: fit.r_squared,
                rmse: fit.rmse,
                degree: fit.degree,
                valid_points: fit.valid_points,
            };
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(err) => unsafe { write_solver_err(diag_out, &err) },
    }
}

/// Integrates $y' = A y + b$ in-place for `steps` steps of size `dt` using RK4.
///
/// # Safety
/// `a`, `b`, and `y` must reference valid contiguous `f64` buffers; `diag_out` must be null or a
/// valid writable `OxidizeDiagnosticBuffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_diffeq_rk4_linear_f64(
    a: OxidizeSliceF64,
    b: OxidizeSliceF64,
    y: OxidizeMutSliceF64,
    dim: usize,
    dt: f64,
    steps: usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let a_slice = match unsafe { validate_const_slice(a.ptr, a.len, "a", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let b_slice = match unsafe { validate_const_slice(b.ptr, b.len, "b", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let y_slice = match unsafe { validate_mut_slice(y.ptr, y.len, "y", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    match integrate_linear_ode_rk4_f64(a_slice, b_slice, y_slice, dim, 0.0, dt, steps) {
        Ok(_) => {
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(err) => unsafe { write_solver_err(diag_out, &err) },
    }
}

/// Advances a 1D parabolic diffusion field $u_t = D u_{xx}$ in-place using Crank-Nicolson.
///
/// # Safety
/// `u` must reference a valid contiguous mutable `f64` buffer; `diag_out` must be null or a valid
/// writable `OxidizeDiagnosticBuffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_pde_crank_nicolson_1d_f64(
    u: OxidizeMutSliceF64,
    dx: f64,
    diffusivity: f64,
    dt: f64,
    steps: usize,
    bc: OxidizeBoundaryCondition,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let u_slice = match unsafe { validate_mut_slice(u.ptr, u.len, "u", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    match step_crank_nicolson_1d_f64(u_slice, dx, diffusivity, dt, steps, bc.into_engine(0.0)) {
        Ok(()) => {
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(err) => unsafe { write_solver_err(diag_out, &err) },
    }
}

/// Computes an in-place radix-2 1D FFT on an interleaved `[re, im, ...]` `f64` buffer.
///
/// # Safety
/// `interleaved` must reference a valid contiguous mutable `f64` buffer of length `2 * n`;
/// `diag_out` must be null or a valid writable `OxidizeDiagnosticBuffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_pde_fft_1d_inplace_f64(
    interleaved: OxidizeMutSliceF64,
    inverse: bool,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let slice = match unsafe {
        validate_mut_slice(interleaved.ptr, interleaved.len, "interleaved", diag_out)
    } {
        Ok(s) => s,
        Err(st) => return st,
    };
    match fft_1d_inplace_f64(slice, inverse) {
        Ok(()) => {
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(err) => unsafe { write_solver_err(diag_out, &err) },
    }
}
