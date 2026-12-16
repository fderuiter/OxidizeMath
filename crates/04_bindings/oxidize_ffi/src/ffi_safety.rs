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

fn validate_raw_slice_meta<T>(
    ptr: *const T,
    len: usize,
    is_output: bool,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<(), OxidizeStatus> {
    if ptr.is_null() {
        let msg = if is_output {
            "null output slice pointer"
        } else {
            "null input slice pointer"
        };
        return Err(unsafe {
            write_boundary_err(diag_out, OxidizeStatus::NullPointer, "FFI-001", msg)
        });
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        let msg = if is_output {
            "misaligned output slice pointer"
        } else {
            "misaligned input slice pointer"
        };
        return Err(unsafe {
            write_boundary_err(diag_out, OxidizeStatus::MisalignedPointer, "FFI-002", msg)
        });
    }
    let max_elems = (isize::MAX as usize) / size_of::<T>().max(1);
    if len == 0 || len > max_elems {
        let msg = if is_output {
            "output slice length is zero or exceeds address space bounds"
        } else {
            "input slice length is zero or exceeds address space bounds"
        };
        return Err(unsafe {
            write_boundary_err(diag_out, OxidizeStatus::InvalidDimension, "FFI-003", msg)
        });
    }
    Ok(())
}

fn ranges_overlap_bytes(a_start: usize, a_bytes: usize, b_start: usize, b_bytes: usize) -> bool {
    let a_end = a_start.saturating_add(a_bytes);
    let b_end = b_start.saturating_add(b_bytes);
    a_start < b_end && b_start < a_end
}

pub(crate) unsafe fn check_no_overlap<T>(
    mut_ptr: *mut T,
    mut_len: usize,
    const_slices: &[(*const T, usize)],
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<(), OxidizeStatus> {
    let elem_size = size_of::<T>();
    let Some(mut_bytes) = mut_len.checked_mul(elem_size) else {
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::InvalidDimension,
                "FFI-003",
                "output slice byte length overflow",
            )
        });
    };
    let mut_start = mut_ptr as usize;
    for &(in_ptr, in_len) in const_slices {
        let Some(in_bytes) = in_len.checked_mul(elem_size) else {
            return Err(unsafe {
                write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidDimension,
                    "FFI-003",
                    "input slice byte length overflow",
                )
            });
        };
        if ranges_overlap_bytes(mut_start, mut_bytes, in_ptr as usize, in_bytes) {
            return Err(unsafe {
                write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "FFI-006",
                    "output slice overlaps an input slice",
                )
            });
        }
    }
    Ok(())
}

pub(crate) type TwoConstOneMutSlices<'a, T> = (&'a [T], &'a [T], &'a mut [T]);

/// Validates two immutable input slices and one mutable output slice, rejecting byte-range overlap
/// before constructing Rust references.
///
/// # Safety
/// All pointers must reference valid contiguous buffers for their declared lengths.
pub(crate) unsafe fn validate_two_const_and_one_mut_slices<'a, T>(
    a_ptr: *const T,
    a_len: usize,
    b_ptr: *const T,
    b_len: usize,
    out_ptr: *mut T,
    out_len: usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<TwoConstOneMutSlices<'a, T>, OxidizeStatus> {
    validate_raw_slice_meta(a_ptr, a_len, false, diag_out)?;
    validate_raw_slice_meta(b_ptr, b_len, false, diag_out)?;
    validate_raw_slice_meta(out_ptr.cast_const(), out_len, true, diag_out)?;
    unsafe {
        check_no_overlap(
            out_ptr,
            out_len,
            &[(a_ptr, a_len), (b_ptr, b_len)],
            diag_out,
        )
    }?;
    // SAFETY: All pointers are non-null, aligned, within `isize::MAX` byte bounds, and `out` is
    // verified disjoint from both `a` and `b`.
    Ok((
        unsafe { slice::from_raw_parts(a_ptr, a_len) },
        unsafe { slice::from_raw_parts(b_ptr, b_len) },
        unsafe { slice::from_raw_parts_mut(out_ptr, out_len) },
    ))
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
    let _ = name;
    validate_raw_slice_meta(ptr, len, false, diag_out)?;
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
    let _ = name;
    validate_raw_slice_meta(ptr.cast_const(), len, true, diag_out)?;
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
