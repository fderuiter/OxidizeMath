# ADR 20261201: Slim `oxidize_wasm` SDK Dependencies, Release Symbol Stripping, and `wasm-opt` Budget Gate

## Status

Accepted

## Context

The standalone `@oxidizemath/wasm` WebAssembly SDK (`crates/04_bindings/oxidize_wasm`) is subject to a strict `256,000`-byte (`250 KB`) compressed ceiling enforced against both `brotli -9` and `gzip -9` by [scripts/verify_wasm_budget.sh](../../scripts/verify_wasm_budget.sh). Prior to this change, `oxidize_wasm.wasm` reached `238,412` gzipped bytes (`93.13%` of the ceiling) due to four compounding factors:

1. **Overridden release symbol stripping**: [.cargo/config.toml](../../.cargo/config.toml) passed `-C strip=debuginfo` globally on `wasm32-unknown-unknown`, overriding `[profile.release]` `strip = true` (inherited by `[profile.wasm-release]`) in root [Cargo.toml](../../Cargo.toml) and retaining a `235,591`-byte `Custom(name)` section in release `.wasm` outputs.
2. **Production `js-sys` glue overhead**: `oxidize_wasm` depended on `js-sys` in production solely to construct `Error`, `Object`, and call `Reflect.set` inside `error_to_js_value`, emitting `1,542` `js-sys` descriptor exports and JSPI glue.
3. **Mixed `std` / `alloc` engine features and dual math kernels**: `crates/04_bindings/oxidize_wasm/Cargo.toml` enabled `std` on `engine_diffeq`, `engine_pde`, and `math_diagnostics`, while `seed_schnakenberg_steady_state` in `crates/04_bindings/oxidize_wasm/src/pde.rs` invoked `f64::sin` and `f64::cos` via `std` instead of `math_scalars::RealField`, linking duplicate math kernels alongside `libm`.
4. **Missing `wasm-opt` pass and local SDK budget parity**: [.github/workflows/ci.yml](../../.github/workflows/ci.yml) packaged `oxidize_wasm_bg.wasm` directly from `wasm-bindgen` without running Binaryen `wasm-opt -Oz --enable-bulk-memory`, and local `cargo run -p xtask -- test-wasm` validated only the 5 MB GUI bundle without packaging or enforcing the `256,000`-byte `--sdk` budget.

## Decision

1. **Strip release WASM symbols via workspace profiles**: Remove `-C strip=debuginfo` from `[target.wasm32-unknown-unknown].rustflags` in [.cargo/config.toml](../../.cargo/config.toml) while retaining `-C target-feature=+bulk-memory`. Release and `wasm-release` builds now inherit `strip = true` from root [Cargo.toml](../../Cargo.toml), while `[profile.test]` remains unstripped for [scripts/wasm_test_runner.py](../../scripts/wasm_test_runner.py) test discovery and [apps/math_explorer_gui/Trunk.toml](../../apps/math_explorer_gui/Trunk.toml) retains its explicit GUI build flags.
2. **Inline minimal `#[wasm_bindgen]` JS error bindings**: Replace production `js-sys` usage in [crates/04_bindings/oxidize_wasm/src/lib.rs](../../crates/04_bindings/oxidize_wasm/src/lib.rs) with a private `wasm32`-only `js_bridge` module binding `Error`, `Object`, and `Reflect.set`. Move `js-sys` to `[target.'cfg(target_arch = "wasm32")'.dev-dependencies]` so browser tests in [crates/04_bindings/oxidize_wasm/src/wasm_tests.rs](../../crates/04_bindings/oxidize_wasm/src/wasm_tests.rs) keep their `js_sys::Error`, `Float64Array`, and `Reflect` assertions.
3. **Unify `alloc` / `no_std` engine features and `libm` trig calls**: Switch `engine_diffeq`, `engine_pde`, `math_commons`, and `math_diagnostics` in [crates/04_bindings/oxidize_wasm/Cargo.toml](../../crates/04_bindings/oxidize_wasm/Cargo.toml) to `alloc` / `no_std` features and route sinusoidal calls in [crates/04_bindings/oxidize_wasm/src/pde.rs](../../crates/04_bindings/oxidize_wasm/src/pde.rs) through `math_scalars::RealField`.
4. **Run pinned Binaryen `wasm-opt -Oz --enable-bulk-memory` and enforce local `--sdk` budget parity**: Optimize `target/wasm-sdk-pkg/oxidize_wasm_bg.wasm` with Binaryen `wasm-opt -Oz --enable-bulk-memory` (preferring Trunk's pinned `version_123` cache and falling back to `wasm-opt` on `PATH`) in both [.github/workflows/ci.yml](../../.github/workflows/ci.yml) and `cargo run -p xtask -- test-wasm` ([apps/xtask/src/wasm.rs](../../apps/xtask/src/wasm.rs)), enforce `scripts/verify_wasm_budget.sh --sdk target/wasm-sdk-pkg 256000` locally in `xtask test-wasm`, and probe `wasm-opt` in `xtask setup` ([apps/xtask/src/setup.rs](../../apps/xtask/src/setup.rs)).

## Consequences

- Release `oxidize_wasm.wasm` omits the `Custom(name)` section and `js-sys` descriptor exports, and `oxidize_wasm_bg.wasm` eliminates dead bytecode via `wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals`, reducing compressed payload size to `134,367` bytes (`brotli -9`) and `146,478` bytes (`gzip -9`, down from `238,412` bytes).
- All public Rust API signatures, `package.json` exports, zero-copy linear memory views, and `OxidizeDiagnosticError` properties (`name`, `code`, `errorType`, `severity`, `fields`) remain unchanged.
- Contributors running `cargo run -p xtask -- test-wasm` verify the same `256,000`-byte `--sdk` budget gate enforced in CI before pushing commits.
