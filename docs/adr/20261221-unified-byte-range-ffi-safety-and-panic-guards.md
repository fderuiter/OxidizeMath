# ADR 20261221: Unified Byte-Range FFI Safety and Panic Guards

## Status

Accepted (2026-12-21).

## Context

The C ABI (`oxidize_ffi`), Python (`oxidize_py`), and foundational CSR validation (`math_scalars`) layers exhibited four boundary safety and diagnostic defects:

1. `validate_raw_slice_meta` in `crates/04_bindings/oxidize_ffi/src/ffi_safety.rs` unconditionally rejected zero-length slices with `FFI-003` and null pointers with `FFI-001`, contradicting `types.rs` and rejecting valid edgeless CSR graphs across all five `oxidize_graph_*` C ABI entrypoints.
2. `check_no_overlap<T>` was monomorphic over `T`, omitting cross-type (`usize` vs `f64`), scalar output (`flow_out`, `count_out`, `matched_out`, `rank_out`), struct output (`result_out`), and `diag_out` byte-range overlap checks.
3. None of the `extern "C"` solver entrypoints in `graph_solvers.rs` or `solvers.rs` guarded against Rust unwinds across FFI, `validate_csr_structure` and `csr_mean_active_degree` computed `nrows + 1` without checked arithmetic, and `oxidize_py::graph_solvers` allocated output vectors without a vertex cap or fallible reservation.
4. `map_error_to_status` in `crates/04_bindings/oxidize_ffi/src/diagnostics.rs` mapped `GraphError::InvalidCsr(CsrError::NonFiniteValue)` via the wildcard arm to `OxidizeStatus::InvalidDimension` instead of `OxidizeStatus::NonFiniteInput`.

## Decision

1. **Introduce `SliceLengthPolicy` (`NonEmpty` / `AllowEmpty`) in `oxidize_ffi::ffi_safety`** so zero-length slices safely return `&[]` / `&mut []` without dereferencing null or unaligned pointers for CSR graph bindings (`graph_solvers.rs`) while preserving strict `NonEmpty` checks (`FFI-001`..`FFI-003`) for dense, ODE, and PDE solvers (`solvers.rs`).
2. **Replace monomorphic `check_no_overlap<T>` with stack-allocated `MemorySpan` and `check_spans_disjoint`** to validate every mutable output (slices, scalar pointers, struct pointers, and `diag_out`) against all inputs and all other mutable outputs before constructing Rust references, returning `OxidizeStatus::InvalidParameter` (`FFI-006`) on overlap without heap allocation.
3. **Wrap all `extern "C"` solver entrypoints in `graph_solvers.rs` and `solvers.rs` with `catch_ffi_panic` (`std::panic::catch_unwind`)**, returning `OxidizeStatus::InternalError` (`FFI-008`) on panic.
4. **Use `nrows.checked_add(1)` in `math_scalars::csr`** (`validate_csr_structure` and `csr_mean_active_degree`) while preserving `#![no_std]` and zero-allocation invariants.
5. **Enforce a bounded `try_alloc_vec` helper (`Vec::try_reserve_exact` + `MAX_GRAPH_VERTICES`) across all seven Python graph wrappers in `oxidize_py`**, raising `DomainValidationError` (`PY-002`) via `validation_py_err` before allocating output buffers.
6. **Map `GraphError::InvalidCsr(CsrError::NonFiniteValue)` explicitly to `OxidizeStatus::NonFiniteInput` (`CSR-004`)** in `oxidize_ffi::diagnostics::map_error_to_status`.

## Consequences

- All existing C ABI signatures, struct layouts, `OxidizeStatus` numeric discriminants, and `include/oxidizemath.h` remain unchanged.
- Edgeless CSR graphs succeed across all five `oxidize_graph_*` C ABI functions with both null and non-null zero-length slice pointers.
- Cross-type, scalar, struct, and diagnostic buffer aliasing is rejected deterministically with `FFI-006` before Rust references are created.
- Boundary CSR overflow (`usize::MAX`) and excessive Python vertex counts return structured errors without panicking or aborting.
