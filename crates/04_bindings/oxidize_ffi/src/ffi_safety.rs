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

/// Controls whether zero-length C ABI slices are permitted during pointer validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SliceLengthPolicy {
    /// Reject zero-length slices with `FFI-003` (`InvalidDimension`), matching dense/ODE/PDE contracts.
    NonEmpty,
    /// Permit zero-length slices (even with null or unaligned pointers), returning `&[]` / `&mut []`.
    AllowEmpty,
}

/// Type-erased byte-range descriptor for stack-allocated FFI overlap detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemorySpan {
    start: usize,
    bytes: usize,
}

impl MemorySpan {
    /// Constructs a byte span for a typed raw slice, returning `FFI-003` if byte length overflows.
    pub(crate) fn from_slice<T>(
        ptr: *const T,
        len: usize,
        is_output: bool,
        diag_out: *mut OxidizeDiagnosticBuffer,
    ) -> Result<Self, OxidizeStatus> {
        if len == 0 {
            return Ok(Self { start: 0, bytes: 0 });
        }
        let Some(bytes) = len.checked_mul(size_of::<T>()) else {
            let msg = if is_output {
                "output slice byte length overflow"
            } else {
                "input slice byte length overflow"
            };
            return Err(unsafe {
                write_boundary_err(diag_out, OxidizeStatus::InvalidDimension, "FFI-003", msg)
            });
        };
        Ok(Self {
            start: ptr as usize,
            bytes,
        })
    }

    /// Constructs a byte span for a single typed pointer (`bytes == 0` when `ptr` is null).
    #[inline]
    pub(crate) fn from_ptr<T>(ptr: *const T) -> Self {
        if ptr.is_null() {
            Self { start: 0, bytes: 0 }
        } else {
            Self {
                start: ptr as usize,
                bytes: size_of::<T>(),
            }
        }
    }

    #[inline]
    fn overlaps(self, other: Self) -> bool {
        if self.bytes == 0 || other.bytes == 0 {
            return false;
        }
        let a_end = self.start.saturating_add(self.bytes);
        let b_end = other.start.saturating_add(other.bytes);
        self.start < b_end && other.start < a_end
    }
}

/// Catches any Rust unwind at an `extern "C"` boundary, returning `OxidizeStatus::InternalError` (`FFI-008`).
///
/// # Safety
/// If `diag_out` is non-null, it must point to a valid, writable `OxidizeDiagnosticBuffer`.
pub(crate) unsafe fn catch_ffi_panic<F: FnOnce() -> OxidizeStatus>(
    diag_out: *mut OxidizeDiagnosticBuffer,
    f: F,
) -> OxidizeStatus {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::InternalError,
                "FFI-008",
                "unexpected internal panic caught at FFI boundary",
            )
        },
    }
}

pub(crate) fn validate_raw_slice_meta<T>(
    ptr: *const T,
    len: usize,
    policy: SliceLengthPolicy,
    is_output: bool,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<(), OxidizeStatus> {
    if len == 0 && policy == SliceLengthPolicy::AllowEmpty {
        return Ok(());
    }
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

/// Validates that a single mutable output pointer is non-null and aligned without dereferencing it.
pub(crate) fn validate_out_ptr_meta<T>(
    ptr: *mut T,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<(), OxidizeStatus> {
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
    Ok(())
}

/// Checks that every mutable output span is disjoint from every input span, every other mutable
/// output span, and `diag_out` (when non-null), without heap allocation.
///
/// # Safety
/// Must be called before constructing Rust references to any overlapping buffers; `diag_out` must
/// be null or writable.
pub(crate) unsafe fn check_spans_disjoint(
    inputs: &[MemorySpan],
    mut_outputs: &[MemorySpan],
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<(), OxidizeStatus> {
    let diag_span = MemorySpan::from_ptr(diag_out.cast_const());
    for (i, &out) in mut_outputs.iter().enumerate() {
        for &inp in inputs {
            if out.overlaps(inp) {
                return Err(unsafe {
                    write_boundary_err(
                        diag_out,
                        OxidizeStatus::InvalidParameter,
                        "FFI-006",
                        "mutable output buffer overlaps an input buffer",
                    )
                });
            }
        }
        for &other in &mut_outputs[i + 1..] {
            if out.overlaps(other) {
                return Err(unsafe {
                    write_boundary_err(
                        diag_out,
                        OxidizeStatus::InvalidParameter,
                        "FFI-006",
                        "mutable output buffers overlap each other",
                    )
                });
            }
        }
        if out.overlaps(diag_span) {
            return Err(unsafe {
                write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "FFI-006",
                    "mutable output buffer overlaps diag_out",
                )
            });
        }
    }
    for &inp in inputs {
        if inp.overlaps(diag_span) {
            return Err(unsafe {
                write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "FFI-006",
                    "input buffer overlaps diag_out",
                )
            });
        }
    }
    Ok(())
}

/// Constructs an immutable slice from a pre-validated raw pointer, returning `&[]` when `len == 0`.
///
/// # Safety
/// When `len > 0`, `ptr` must be non-null, aligned, and valid for reads of `len` contiguous `T` values.
#[inline]
pub(crate) unsafe fn raw_const_slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

/// Constructs a mutable slice from a pre-validated raw pointer, returning `&mut []` when `len == 0`.
///
/// # Safety
/// When `len > 0`, `ptr` must be non-null, aligned, and valid for exclusive access to `len` `T` values.
#[inline]
pub(crate) unsafe fn raw_mut_slice<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(ptr, len) }
    }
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
    validate_raw_slice_meta(a_ptr, a_len, SliceLengthPolicy::NonEmpty, false, diag_out)?;
    validate_raw_slice_meta(b_ptr, b_len, SliceLengthPolicy::NonEmpty, false, diag_out)?;
    validate_raw_slice_meta(
        out_ptr.cast_const(),
        out_len,
        SliceLengthPolicy::NonEmpty,
        true,
        diag_out,
    )?;
    let inputs = [
        MemorySpan::from_slice(a_ptr, a_len, false, diag_out)?,
        MemorySpan::from_slice(b_ptr, b_len, false, diag_out)?,
    ];
    let outputs = [MemorySpan::from_slice(
        out_ptr.cast_const(),
        out_len,
        true,
        diag_out,
    )?];
    unsafe { check_spans_disjoint(&inputs, &outputs, diag_out) }?;
    // SAFETY: All pointers are non-null, aligned, within `isize::MAX` byte bounds, and `out` is
    // verified disjoint from both `a`, `b`, and `diag_out`.
    Ok((
        unsafe { raw_const_slice(a_ptr, a_len) },
        unsafe { raw_const_slice(b_ptr, b_len) },
        unsafe { raw_mut_slice(out_ptr, out_len) },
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
    validate_raw_slice_meta(ptr, len, SliceLengthPolicy::NonEmpty, false, diag_out)?;
    // SAFETY: Non-null, aligned, and within `isize::MAX` byte bounds; caller guarantees readable memory.
    Ok(unsafe { raw_const_slice(ptr, len) })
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
    validate_raw_slice_meta(
        ptr.cast_const(),
        len,
        SliceLengthPolicy::NonEmpty,
        true,
        diag_out,
    )?;
    let outputs = [MemorySpan::from_slice(
        ptr.cast_const(),
        len,
        true,
        diag_out,
    )?];
    unsafe { check_spans_disjoint(&[], &outputs, diag_out) }?;
    // SAFETY: Non-null, aligned, within `isize::MAX` byte bounds, and disjoint from `diag_out`.
    Ok(unsafe { raw_mut_slice(ptr, len) })
}

/// Validates a raw mutable output pointer to a single scalar or struct `T`.
///
/// # Safety
/// When `ptr` is non-null, it must be valid for writes of a single `T`.
pub(crate) unsafe fn validate_out_ptr<'a, T>(
    ptr: *mut T,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<&'a mut T, OxidizeStatus> {
    validate_out_ptr_meta(ptr, diag_out)?;
    // SAFETY: Non-null and properly aligned; caller guarantees valid writable memory.
    Ok(unsafe { &mut *ptr })
}
