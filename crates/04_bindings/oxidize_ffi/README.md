# OxidizeMath C/C++ ABI Bindings (`oxidize_ffi`)

![License](https://img.shields.io/badge/license-AGPL-blue.svg)
![Language](https://img.shields.io/badge/language-Rust%20%2F%20C99-orange.svg)
![Maturity](https://img.shields.io/badge/maturity-Validated-0969da.svg)

Native C99/C++ foreign function interface (`cdylib`, `staticlib`, and `rlib`) exposing OxidizeMath's verified numerical engines (`engine_linalg`, `engine_opt`, `engine_diffeq`, and `engine_pde`) through a single `cbindgen`-generated header (`include/oxidizemath.h`) for C, C++, Julia, and R consumers.

> **Note:** For the full workspace overview, see the [Project Root README](../../../README.md).

## 1. Overview & Architecture

The `oxidize_ffi` crate provides a panic-free C ABI surface designed for release builds with `panic = "abort"`:

- **`#[repr(C)]` Slice Views**: Callers pass native contiguous buffers via `OxidizeSliceF64`, `OxidizeMutSliceF64`, `OxidizeSliceF32`, and `OxidizeMutSliceF32`. Boundary shims validate non-null pointers, alignment, length bounds, and finite scalars before constructing Rust slices.
- **`#[repr(i32)]` Status Codes**: Every entrypoint returns an `OxidizeStatus` integer status code (`OXIDIZE_STATUS_OK = 0` on success) and never unwinds across the FFI boundary.
- **Zero-Allocation Stack Diagnostic Buffers**: Passing a non-null `OxidizeDiagnosticBuffer *` populates fixed-size NUL-terminated `error_type`, `code`, `message`, `severity`, and `fields` buffers using a stack-allocated `math_diagnostics::DiagnosticVisitor`.
- **Single Shared C Library for Polyglot Callers**: Thin wrapper packages in `bindings/julia/OxidizeMath.jl` (`ccall` + `GC.@preserve`) and `bindings/r/oxidizemath` (`.Call` C shims) link directly against `liboxidize_ffi`.

## 2. Developer Instructions

### Building `liboxidize_ffi` and Regenerating `include/oxidizemath.h`

```bash
cargo build --release -p oxidize_ffi
cbindgen --config crates/04_bindings/oxidize_ffi/cbindgen.toml \
  --crate oxidize_ffi \
  --output crates/04_bindings/oxidize_ffi/include/oxidizemath.h
```

### Rust Verification Example

```rust
use oxidize_ffi::{
    OxidizeDiagnosticBuffer, OxidizeMutSliceF64, OxidizeSliceF64, OxidizeStatus,
    oxidize_linalg_lu_solve_f64,
};

let a = [2.0_f64, 1.0, 5.0, 3.0];
let b = [3.0_f64, 8.0];
let mut x = [0.0_f64; 2];
let mut diag = OxidizeDiagnosticBuffer::default();
let status = unsafe {
    oxidize_linalg_lu_solve_f64(
        OxidizeSliceF64 { ptr: a.as_ptr(), len: a.len() },
        OxidizeSliceF64 { ptr: b.as_ptr(), len: b.len() },
        OxidizeMutSliceF64 { ptr: x.as_mut_ptr(), len: x.len() },
        2,
        &mut diag,
    )
};
assert_eq!(status, OxidizeStatus::Ok);
assert!((x[0] - 1.0).abs() < 1e-12);
assert!((x[1] - 1.0).abs() < 1e-12);
```
