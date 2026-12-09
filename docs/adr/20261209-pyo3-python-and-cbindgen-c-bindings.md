# ADR 20261209: PyO3 Python and cbindgen C ABI Bindings (`oxidize_py` & `oxidize_ffi`)

## Status

Accepted

## Context

OxidizeMath's Tier 2 numerical engines (`engine_linalg`, `engine_opt`, `engine_diffeq`, and `engine_pde`) were previously accessible only to Rust callers via `oxidizemath` and to browser JavaScript callers via `oxidize_wasm`. External quantitative and scientific researchers working in Python, C, C++, Julia, and R lacked compiled zero-copy bindings and C headers, while `[profile.release]` enforces `panic = "abort"`.

## Decision

1. **Fallible Facade Boundary Helpers (`oxidizemath::solvers`)**: Add slice-based fallible helpers wrapping `engine_linalg`, `engine_opt`, `engine_diffeq`, and `engine_pde` with pre-call dimension and finite-scalar validation returning `oxidizemath::error::Result<T>`.
2. **Unified C99/C++ ABI Crate (`crates/04_bindings/oxidize_ffi`)**:
   - Declare `crate-type = ["cdylib", "staticlib", "rlib"]`, `tier = "04_bindings"`, `release_role = "release"`, `wasm_target = false`, and `[lints] workspace = true`.
   - Expose `#[repr(C)]` slice views, `#[repr(i32)]` status codes (`OxidizeStatus`), and a zero-allocation stack `DiagnosticVisitor` populating `OxidizeDiagnosticBuffer` without unwinding or aborting.
   - Generate `crates/04_bindings/oxidize_ffi/include/oxidizemath.h` via `cbindgen` and serve thin Julia (`bindings/julia/OxidizeMath.jl` with `ccall` + `GC.@preserve`) and R (`bindings/r/oxidizemath` with `.Call` shims) wrappers from the same C library.
3. **Zero-Copy PyO3 Python Crate (`crates/04_bindings/oxidize_py`)**:
   - Declare `crate-type = ["cdylib", "rlib"]`, `tier = "04_bindings"`, `release_role = "release"`, `wasm_target = false`, and `[lints] workspace = true`.
   - Scope `pyo3` (`abi3-py310`) and `numpy` under `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]` with no Cargo `extension-module` feature (passing `features = ["pyo3/extension-module"]` only in `pyproject.toml` for `maturin`) so host `--all-features` tests and `wasm32-unknown-unknown` Clippy succeed without linking native CPython symbols.
   - Borrow contiguous `float64`/`float32` NumPy arrays with zero copies, detach the Python GIL during solver loops, and map `math_diagnostics::Diagnostic` metadata onto typed Python exception subclasses.
4. **CI & Release Packaging**: Extend `.github/workflows/ci.yml` via a dedicated reusable workflow `.github/workflows/bindings.yml` and `scripts/ci/` packaging scripts to build `maturin` `abi3` wheels, package C archives, run polyglot tests, and publish SHA-256 verified release assets.

## Consequences

- Python, C, C++, Julia, and R researchers execute verified OxidizeMath solvers directly with structured diagnostics and zero-copy buffer semantics.
- All workspace governance gates (`check-profiles`, `check-dag`, `check-docs`, `check-api-drift`, `lint-workflows`, host Clippy, and `wasm32-unknown-unknown` Clippy) continue to pass without weakening any workspace floor.
