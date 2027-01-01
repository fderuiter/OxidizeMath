# ADR 20270101: Fallible Binding Allocations and Pre-Allocation Dimension Guards

## Status

Accepted (2027-01-01).

## Context

Release builds configure `panic = "abort"`, which prevents `catch_ffi_panic` or PyO3 panic unwinding from recovering from out-of-memory (OOM) panics at FFI and Python binding boundaries:

1. `qr_least_squares_f64` in `crates/04_bindings/oxidize_py/src/solvers.rs` allocated `vec![0.0_f64; n]` before `solve_qr_least_squares_f64` validated `m == 0 || n == 0 || b.len() != m`, allowing zero-byte NumPy arrays such as shape `(0, 10^12)` to trigger an infallible multi-terabyte allocation. `lu_solve_f64`, `lu_solve_f32`, and `cholesky_solve_f64` also used infallible `vec!` allocations.
2. All 7 CSR graph solvers in `crates/04_bindings/oxidize_py/src/graph_solvers.rs` and all 5 C ABI CSR graph solvers in `crates/04_bindings/oxidize_ffi/src/graph_solvers.rs` constructed scratch workspaces via the panicking `OwnedByteArena::with_capacity` constructor instead of the fallible `OwnedByteArena::try_with_capacity` API.
3. The static FFI boundary security gate in `apps/ci_verification/src/security_gate/ffi_boundary.rs` did not forbid infallible `OwnedByteArena::with_capacity(` or `OwnedByteArena::from_layout(` constructors in `oxidize_ffi` or `oxidize_py`.

## Decision

1. **Validate dense QR dimensions before allocating and use fallible `Vec::try_reserve_exact` in `oxidize_py::solvers`**:
   - Reject `m == 0 || n == 0 || b_slice.len() != m` in `qr_least_squares_f64` with `LinalgError::DimensionMismatch` before allocating `x`.
   - Use a local `try_alloc_vec` helper mapping `TryReserveError` to `PyMemoryError` in `qr_least_squares_f64`, `lu_solve_f64`, `lu_solve_f32`, and `cholesky_solve_f64`.
2. **Switch Python graph workspaces to `OwnedByteArena::try_with_capacity` in `oxidize_py::graph_solvers`**:
   - Add `GraphPyError::Allocation(String)` mapped to `PyMemoryError` and a shared `try_alloc_arena` helper, replacing all 7 `OwnedByteArena::with_capacity` calls.
3. **Switch C ABI graph workspaces to `OwnedByteArena::try_with_capacity` in `oxidize_ffi::graph_solvers`**:
   - Add a shared `try_alloc_graph_arena` helper reporting allocation failures via `write_boundary_err(diag_out, OxidizeStatus::InternalError, "FFI-009", ...)`, replacing all 5 `OwnedByteArena::with_capacity` calls.
4. **Enforce static prevention in `ci_verification::security_gate::ffi_boundary`**:
   - Forbid `OwnedByteArena::with_capacity(` and `OwnedByteArena::from_layout(` across production `.rs` files in `crates/04_bindings/oxidize_ffi/src/` and `crates/04_bindings/oxidize_py/src/`.

## Consequences

- Existing success paths, NumPy zero-copy semantics, `OxidizeStatus` ABI enum discriminants, and C header signatures remain unchanged.
- Degenerate `(0, 10^12)` QR inputs fail immediately with `LinalgError` without allocating memory.
- Arena OOM conditions return `MemoryError` in Python and `OxidizeStatus::InternalError` (`FFI-009`) in C ABI bindings instead of aborting release binaries.
- CI prevents regressions by statically rejecting infallible `OwnedByteArena` constructors in both binding crates.
