//! Confined `unsafe` pointer alignment, nullness, and length validation helpers for C ABI shims.
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_pde]

use crate::diagnostics::{populate_boundary_error, populate_diagnostic};
use crate::types::{OxidizeDiagnosticBuffer, OxidizeStatus};
use core::mem::{align_of, size_of};
use core::slice;
use oxidizemath::error::Error;

/// Safely dereferences an optional diagnostic buffer pointer if non-null and properly aligned.
///
/// # Safety
/// If `diag_out` is non-null, it must point to a valid, writable `OxidizeDiagnosticBuffer`.
pub(crate) unsafe fn maybe_diag_mut<'a>(
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Option<&'a mut OxidizeDiagnosticBuffer> {
    if diag_out.is_null()
        || !(diag_out as usize).is_multiple_of(align_of::<OxidizeDiagnosticBuffer>())
    {
        return None;
    }
    // SAFETY: Caller guarantees `diag_out` is valid for writes when non-null, and we verified alignment.
    Some(unsafe { &mut *diag_out })
}

pub(crate) unsafe fn write_boundary_err(
    diag_out: *mut OxidizeDiagnosticBuffer,
    status: OxidizeStatus,
    code: &str,
    message: &str,
) -> OxidizeStatus {
    // SAFETY: Delegated to `maybe_diag_mut` which checks null and alignment.
    if let Some(buf) = unsafe { maybe_diag_mut(diag_out) } {
        populate_boundary_error(buf, status, "FfiBoundaryError", code, message)
    } else {
        status
    }
}

pub(crate) unsafe fn write_solver_err(
    diag_out: *mut OxidizeDiagnosticBuffer,
    err: &Error,
) -> OxidizeStatus {
    // SAFETY: Delegated to `maybe_diag_mut` which checks null and alignment.
    if let Some(buf) = unsafe { maybe_diag_mut(diag_out) } {
        populate_diagnostic(buf, err)
    } else {
        crate::diagnostics::map_error_to_status(err)
    }
}

/// Validates a raw const pointer and length before constructing an immutable Rust slice.
///
/// # Safety
/// When `ptr` is non-null and `len > 0`, `ptr` must be valid for reads of `len` contiguous `T` values.
pub(crate) unsafe fn validate_const_slice<'a, T>(
    ptr: *const T,
    len: usize,
    name: &str,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<&'a [T], OxidizeStatus> {
    if ptr.is_null() {
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::NullPointer,
                "FFI-001",
                "null input slice pointer",
            )
        });
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::MisalignedPointer,
                "FFI-002",
                "misaligned input slice pointer",
            )
        });
    }
    let max_elems = (isize::MAX as usize) / size_of::<T>().max(1);
    if len == 0 || len > max_elems {
        let _ = name;
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::InvalidDimension,
                "FFI-003",
                "input slice length is zero or exceeds address space bounds",
            )
        });
    }
    // SAFETY: Non-null, aligned, and within `isize::MAX` byte bounds; caller guarantees readable memory.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Validates a raw mut pointer and length before constructing a mutable Rust slice.
///
/// # Safety
/// When `ptr` is non-null and `len > 0`, `ptr` must be valid for exclusive reads and writes of `len`
/// contiguous `T` values.
pub(crate) unsafe fn validate_mut_slice<'a, T>(
    ptr: *mut T,
    len: usize,
    name: &str,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<&'a mut [T], OxidizeStatus> {
    if ptr.is_null() {
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::NullPointer,
                "FFI-001",
                "null output slice pointer",
            )
        });
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::MisalignedPointer,
                "FFI-002",
                "misaligned output slice pointer",
            )
        });
    }
    let max_elems = (isize::MAX as usize) / size_of::<T>().max(1);
    if len == 0 || len > max_elems {
        let _ = name;
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::InvalidDimension,
                "FFI-003",
                "output slice length is zero or exceeds address space bounds",
            )
        });
    }
    // SAFETY: Non-null, aligned, and within `isize::MAX` byte bounds; caller guarantees exclusive access.
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

/// Validates a raw mutable output pointer to a single scalar or struct `T`.
///
/// # Safety
/// When `ptr` is non-null, it must be valid for writes of a single `T`.
pub(crate) unsafe fn validate_out_ptr<'a, T>(
    ptr: *mut T,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<&'a mut T, OxidizeStatus> {
    if ptr.is_null() {
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::NullPointer,
                "FFI-001",
                "null output pointer",
            )
        });
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::MisalignedPointer,
                "FFI-002",
                "misaligned output pointer",
            )
        });
    }
    // SAFETY: Non-null and properly aligned; caller guarantees valid writable memory.
    Ok(unsafe { &mut *ptr })
}
