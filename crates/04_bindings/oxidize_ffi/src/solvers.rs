//! C ABI solver entrypoints wrapping `oxidizemath::solvers` with structured status codes.
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_pde]

use crate::ffi_safety::{
    MemorySpan, SliceLengthPolicy, catch_ffi_panic, check_spans_disjoint, maybe_diag_mut,
    raw_const_slice, raw_mut_slice, validate_mut_slice, validate_out_ptr_meta,
    validate_raw_slice_meta, validate_two_const_and_one_mut_slices, write_boundary_err,
    write_solver_err,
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (a_slice, b_slice, x_slice) = match validate_two_const_and_one_mut_slices(
                a.ptr, a.len, b.ptr, b.len, x.ptr, x.len, diag_out,
            ) {
                Ok(slices) => slices,
                Err(st) => return st,
            };
            match solve_lu_f64(a_slice, b_slice, x_slice, n) {
                Ok(()) => {
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(err) => write_solver_err(diag_out, &err),
            }
        })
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (a_slice, b_slice, x_slice) = match validate_two_const_and_one_mut_slices(
                a.ptr, a.len, b.ptr, b.len, x.ptr, x.len, diag_out,
            ) {
                Ok(slices) => slices,
                Err(st) => return st,
            };
            match solve_lu_f32(a_slice, b_slice, x_slice, n) {
                Ok(()) => {
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(err) => write_solver_err(diag_out, &err),
            }
        })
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (a_slice, b_slice, x_slice) = match validate_two_const_and_one_mut_slices(
                a.ptr, a.len, b.ptr, b.len, x.ptr, x.len, diag_out,
            ) {
                Ok(slices) => slices,
                Err(st) => return st,
            };
            match solve_cholesky_f64(a_slice, b_slice, x_slice, n) {
                Ok(()) => {
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(err) => write_solver_err(diag_out, &err),
            }
        })
    }
}

type QrBuffers<'a> = (&'a [f64], &'a [f64], &'a mut [f64]);

unsafe fn validate_qr_buffers<'a>(
    a: OxidizeSliceF64,
    b: OxidizeSliceF64,
    x: OxidizeMutSliceF64,
    rank_out: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<QrBuffers<'a>, OxidizeStatus> {
    let non_empty = SliceLengthPolicy::NonEmpty;
    validate_raw_slice_meta(a.ptr, a.len, non_empty, false, diag_out)?;
    validate_raw_slice_meta(b.ptr, b.len, non_empty, false, diag_out)?;
    validate_raw_slice_meta(x.ptr.cast_const(), x.len, non_empty, true, diag_out)?;
    if !rank_out.is_null() {
        validate_out_ptr_meta(rank_out, diag_out)?;
    }
    let inputs = [
        MemorySpan::from_slice(a.ptr, a.len, false, diag_out)?,
        MemorySpan::from_slice(b.ptr, b.len, false, diag_out)?,
    ];
    let outputs = [
        MemorySpan::from_slice(x.ptr.cast_const(), x.len, true, diag_out)?,
        MemorySpan::from_ptr(rank_out.cast_const()),
    ];
    unsafe { check_spans_disjoint(&inputs, &outputs, diag_out) }?;
    Ok((
        unsafe { raw_const_slice(a.ptr, a.len) },
        unsafe { raw_const_slice(b.ptr, b.len) },
        unsafe { raw_mut_slice(x.ptr, x.len) },
    ))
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (a_slice, b_slice, x_slice) = match validate_qr_buffers(a, b, x, rank_out, diag_out)
            {
                Ok(slices) => slices,
                Err(st) => return st,
            };
            match solve_qr_least_squares_f64(a_slice, m, n, b_slice, x_slice) {
                Ok(rank) => {
                    if !rank_out.is_null() {
                        *rank_out = rank;
                    }
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(err) => write_solver_err(diag_out, &err),
            }
        })
    }
}

type FitBuffers<'a> = (&'a [f64], &'a [f64], &'a mut OxidizeFitResult);

unsafe fn validate_fit_buffers<'a>(
    xs: OxidizeSliceF64,
    ys: OxidizeSliceF64,
    result_out: *mut OxidizeFitResult,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<FitBuffers<'a>, OxidizeStatus> {
    let non_empty = SliceLengthPolicy::NonEmpty;
    validate_raw_slice_meta(xs.ptr, xs.len, non_empty, false, diag_out)?;
    validate_raw_slice_meta(ys.ptr, ys.len, non_empty, false, diag_out)?;
    validate_out_ptr_meta(result_out, diag_out)?;
    let inputs = [
        MemorySpan::from_slice(xs.ptr, xs.len, false, diag_out)?,
        MemorySpan::from_slice(ys.ptr, ys.len, false, diag_out)?,
    ];
    let outputs = [MemorySpan::from_ptr(result_out.cast_const())];
    unsafe { check_spans_disjoint(&inputs, &outputs, diag_out) }?;
    Ok((
        unsafe { raw_const_slice(xs.ptr, xs.len) },
        unsafe { raw_const_slice(ys.ptr, ys.len) },
        unsafe { &mut *result_out },
    ))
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
    model: i32,
    log_mode: bool,
    result_out: *mut OxidizeFitResult,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    unsafe {
        catch_ffi_panic(diag_out, || {
            let model_enum = match OxidizeFitModel::try_from(model) {
                Ok(m) => m,
                Err(_) => {
                    return write_boundary_err(
                        diag_out,
                        OxidizeStatus::InvalidParameter,
                        "FFI-004",
                        "invalid OxidizeFitModel tag",
                    );
                }
            };
            let (xs_slice, ys_slice, out) = match validate_fit_buffers(xs, ys, result_out, diag_out)
            {
                Ok(bufs) => bufs,
                Err(st) => return st,
            };
            match fit_curve_f64(xs_slice, ys_slice, model_enum.into_engine(), log_mode) {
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
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(err) => write_solver_err(diag_out, &err),
            }
        })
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (a_slice, b_slice, y_slice) = match validate_two_const_and_one_mut_slices(
                a.ptr, a.len, b.ptr, b.len, y.ptr, y.len, diag_out,
            ) {
                Ok(slices) => slices,
                Err(st) => return st,
            };
            match integrate_linear_ode_rk4_f64(a_slice, b_slice, y_slice, dim, 0.0, dt, steps) {
                Ok(_) => {
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(err) => write_solver_err(diag_out, &err),
            }
        })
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
    bc: i32,
    dirichlet_value: f64,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    unsafe {
        catch_ffi_panic(diag_out, || {
            let bc_enum = match OxidizeBoundaryCondition::try_from(bc) {
                Ok(b) => b,
                Err(_) => {
                    return write_boundary_err(
                        diag_out,
                        OxidizeStatus::InvalidParameter,
                        "FFI-005",
                        "invalid OxidizeBoundaryCondition tag",
                    );
                }
            };
            if bc_enum == OxidizeBoundaryCondition::Dirichlet && !dirichlet_value.is_finite() {
                return write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "FFI-007",
                    "dirichlet_value must be finite when bc selects Dirichlet",
                );
            }
            let u_slice = match validate_mut_slice(u.ptr, u.len, "u", diag_out) {
                Ok(s) => s,
                Err(st) => return st,
            };
            match step_crank_nicolson_1d_f64(
                u_slice,
                dx,
                diffusivity,
                dt,
                steps,
                bc_enum.into_engine(dirichlet_value),
            ) {
                Ok(()) => {
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(err) => write_solver_err(diag_out, &err),
            }
        })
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let slice =
                match validate_mut_slice(interleaved.ptr, interleaved.len, "interleaved", diag_out)
                {
                    Ok(s) => s,
                    Err(st) => return st,
                };
            match fft_1d_inplace_f64(slice, inverse) {
                Ok(()) => {
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(err) => write_solver_err(diag_out, &err),
            }
        })
    }
}
