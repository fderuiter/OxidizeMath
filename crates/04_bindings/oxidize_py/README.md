# OxidizeMath Python & NumPy Bindings (`oxidize_py`)

![License](https://img.shields.io/badge/license-AGPL-blue.svg)
![Language](https://img.shields.io/badge/language-Rust%20%2F%20Python-orange.svg)
![Maturity](https://img.shields.io/badge/maturity-Validated-0969da.svg)

Native PyO3 (`abi3-py310`) and NumPy extension module exposing OxidizeMath's verified numerical engines (`engine_linalg`, `engine_opt`, `engine_diffeq`, and `engine_pde`) to Python researchers with zero-copy contiguous array borrowing, GIL detachment, and structured diagnostic exceptions.

> **Note:** For the full workspace overview, see the [Project Root README](../../../README.md).

## 1. Overview & Architecture

The `oxidize_py` crate compiles as both a `cdylib` Python wheel (via `maturin`) and an `rlib` for host Rust tests:

- **Zero-Copy NumPy Borrowing**: Solvers borrow C-contiguous `float64` and `float32` NumPy arrays directly via `PyReadonlyArray::as_slice` and `PyReadwriteArray::as_slice_mut` without copying buffers during inner solver loops; non-contiguous views fail fast with `DomainValidationError`.
- **GIL Release During Execution**: Solver loops execute inside `Python::detach` so multi-threaded Python workloads run concurrently across CPU cores.
- **Typed Diagnostic Exceptions**: `oxidizemath::error::Error` variants map to `OxidizeMathError` subclasses (`LinalgError`, `OptError`, `DiffeqError`, `PdeError`, `DomainValidationError`) carrying `.error_type`, `.severity`, and `.metadata` populated from `math_diagnostics::Diagnostic`.
- **WebAssembly-Safe Manifest**: `pyo3` and `numpy` are scoped under `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]` with no Cargo `extension-module` feature so host `--all-features` tests and `wasm32-unknown-unknown` Clippy succeed without linking native CPython symbols.

## 2. Developer Instructions

### Building a Local Wheel and Running `pytest`

```bash
maturin develop --manifest-path crates/04_bindings/oxidize_py/Cargo.toml
pytest crates/04_bindings/oxidize_py/tests/test_oxidize_py.py
```

### Rust Verification Example

```rust
use oxidize_py::{parse_boundary_condition, parse_fit_model};
use oxidizemath::engine_opt::fit::FitModel;
use oxidizemath::engine_pde::BoundaryCondition;

assert_eq!(parse_fit_model("linear").expect("linear model"), FitModel::Linear);
assert_eq!(
    parse_boundary_condition("periodic", 0.0).expect("periodic bc"),
    BoundaryCondition::Periodic
);
```
