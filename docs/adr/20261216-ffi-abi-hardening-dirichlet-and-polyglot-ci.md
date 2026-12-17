# ADR 20261216: Targeted FFI ABI Hardening, Dirichlet Boundary Propagation, and Polyglot Packaging

## Status

Accepted

## Context

The native C (`oxidize_ffi`), Python (`oxidize_py`), Julia (`OxidizeMath.jl`), and R (`oxidizemath`) bindings exposed several soundness, feature-parity, and packaging defects:

- `oxidize_opt_fit_model_f64` and `oxidize_pde_crank_nicolson_1d_f64` accepted by-value Rust `#[repr(i32)]` enum parameters across the C ABI boundary, making invalid integer discriminants immediate undefined behavior.
- Five multi-slice C ABI entrypoints (`oxidize_linalg_lu_solve_f64`, `oxidize_linalg_lu_solve_f32`, `oxidize_linalg_cholesky_solve_f64`, `oxidize_linalg_qr_least_squares_f64`, and `oxidize_diffeq_rk4_linear_f64`) constructed immutable and mutable Rust slices without verifying that output buffers do not overlap input buffers.
- `oxidize_pde_crank_nicolson_1d_f64` hardcoded `0.0` for Dirichlet boundaries and Python, Julia, and R bindings did not expose `dirichlet_value`.
- The R C shim passed unprotected `Rf_coerceVector` results into `Rf_duplicate` and did not reject `NA_LOGICAL`, `NA_INTEGER`, or out-of-range enum tags.
- `OxidizeMath.jl` silently returned a missing path when no shared library was found, R `src/Makevars` did not use a `configure`/`Makevars.in`/`Makevars.win` flow, and CI skipped Windows MSVC `c_abi_test.c` execution and `actions/setup-python` on wheel builds.

## Decision

1. **Checked C ABI Enum Tags & Non-Overlapping Slice Validation**: Replace by-value `OxidizeFitModel` and `OxidizeBoundaryCondition` parameters with `i32` tags validated via `TryFrom<i32>` in `oxidize_ffi`, returning `OxidizeStatus::InvalidParameter` with structured diagnostics (`FFI-004`/`FFI-005`). Add byte-range overlap validation in `ffi_safety.rs` before constructing Rust slices (`FFI-006`).
2. **Non-Zero Dirichlet Boundary Support Across All Native Bindings**: Add `dirichlet_value: f64` to `oxidize_pde_crank_nicolson_1d_f64` (rejecting non-finite values when `bc` selects Dirichlet with `FFI-007`) and expose `dirichlet_value = 0.0` in Python (`oxidize_py`), Julia (`OxidizeMath.jl`), and R (`oxidizemath`). Regenerate `include/oxidizemath.h` and update `oxidize_ffi`/`oxidize_py` API baseline shards.
3. **R GC Safety, `NA` Rejection, and Packaging**: Protect `Rf_coerceVector` outputs before `Rf_duplicate` in `oxidizemath_r.c`, reject `NA_LOGICAL`/`NA_INTEGER`/out-of-range tags, and replace tracked `src/Makevars` with `configure`, `cleanup`, `src/Makevars.in`, and `src/Makevars.win` resolving absolute include/library directories and statically linking `liboxidize_ffi.a` when available.
4. **Julia Path Diagnostics & Polyglot CI**: Update `OxidizeMath.jl` `lib_path()` to probe `ENV["OXIDIZE_FFI_LIB"]`, tarball `lib/`, and workspace `target/release/` with a clear error listing checked locations; compile and run `c_abi_test.c` on Windows MSVC in `scripts/ci/package_c_ffi.sh`; pin `actions/setup-python` in `.github/workflows/bindings.yml` and detect `python`/`python3` cross-platform in `scripts/ci/package_python_wheel.sh`.

## Consequences

- C/C++ callers continue passing `OXIDIZE_FIT_MODEL_*` and `OXIDIZE_BOUNDARY_CONDITION_*` constants while invalid tags and overlapping buffers fail safely with `OxidizeStatus::InvalidParameter`.
- All four native bindings support non-zero Dirichlet 1D Crank-Nicolson diffusion with finiteness validation.
- R packages installed from either a workspace checkout or an unpacked release archive link cleanly without relative rpaths and pass `gctorture(TRUE)` stress tests.
- Every CI run verifies header freshness, Windows MSVC C ABI execution, Python wheel installation/stubtest, Julia tests, and R package tests.
