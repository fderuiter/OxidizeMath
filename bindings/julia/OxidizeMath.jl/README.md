# OxidizeMath.jl

Thin Julia `ccall` wrapper package calling `liboxidize_ffi` directly with `GC.@preserve` zero-copy vector pointers and structured `OxidizeMathError` diagnostics.

## Usage

Build `liboxidize_ffi` from the workspace root and point `OXIDIZE_FFI_LIB` to the shared library:

```bash
cargo build --release -p oxidize_ffi
OXIDIZE_FFI_LIB="$(pwd)/target/release/liboxidize_ffi.so" julia --project=bindings/julia/OxidizeMath.jl -e 'using Pkg; Pkg.test()'
```

```julia
using OxidizeMath

A = [2.0 1.0; 5.0 3.0]
b = [3.0, 8.0]
x = OxidizeMath.lu_solve(A, b)
```
