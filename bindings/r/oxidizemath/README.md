# oxidizemath (R Package)

Thin R `.Call` binding package linked against `liboxidize_ffi` via `oxidizemath.h`.

## Building and Checking

```bash
cargo build --release -p oxidize_ffi
OXIDIZE_FFI_LIB_DIR="$(pwd)/target/release" \
OXIDIZE_FFI_INCLUDE_DIR="$(pwd)/crates/04_bindings/oxidize_ffi/include" \
  R CMD check --no-manual bindings/r/oxidizemath
```
