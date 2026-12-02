# ADR 20261201: Dedicated `wasm-release` Cargo Profile and Native `opt-level = 3` Vectorization

## Status

Accepted (extends [ADR 20261123](20261123-tune-dev-profiles-and-inline-atomic-metrics.md) and [ADR 20261127](20261127-oxidize-wasm-sdk-worker-and-webgpu-compute.md))

## Context

1. **Native Solver Throughput Bottleneck Under Size-Optimized `[profile.release]`**:
   - Root [`Cargo.toml`](../../Cargo.toml) previously set `opt-level = "z"` inside `[profile.release]` across all 33 workspace crates while [`check-profiles`](../../apps/unified_verification/src/profile.rs) banned member-level profile overrides.
   - Although `opt-level = "z"` keeps WebAssembly bundles compact within the `5 MB` `math_explorer_gui` and `250 KB` `oxidize_wasm` compressed budgets in [`scripts/verify_wasm_budget.sh`](../../scripts/verify_wasm_budget.sh), compiling desktop installers (`cargo packager --release`), CLI tools (`oxidize-cli`), and Rust library builds at `opt-level = "z"` suppresses LLVM loop unrolling and SIMD vectorization, slowing 1,000,000-element RK4 stepping (`bench_rk4_alloc`) by `~1.51x` and L2-resident PDE stencil sweeps by up to `~2.20x`.

2. **WebAssembly Packaging and Cache Alignment**:
   - WebAssembly artifacts built by Trunk ([`apps/math_explorer_gui/Trunk.toml`](../../apps/math_explorer_gui/Trunk.toml) and [`scripts/finalize_web_dist.sh`](../../scripts/finalize_web_dist.sh)) and standalone `wasm-bindgen` SDK packaging ([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) and [`crates/04_bindings/oxidize_wasm/README.md`](../../crates/04_bindings/oxidize_wasm/README.md)) still require `opt-level = "z"` alongside `wasm-opt = "z"`, fat LTO, single codegen unit, symbol stripping, `overflow-checks = true`, and `panic = "abort"`.

## Decision

1. **Split Native `[profile.release]` (`opt-level = 3`) and WebAssembly `[profile.wasm-release]` (`opt-level = "z"`)**:
   - Update `[profile.release]` in root [`Cargo.toml`](../../Cargo.toml) to `opt-level = 3` while preserving `lto = true`, `codegen-units = 1`, `strip = true`, `overflow-checks = true`, and `panic = "abort"`.
   - Add `[profile.wasm-release]` in root [`Cargo.toml`](../../Cargo.toml) with `inherits = "release"` and `opt-level = "z"` so WebAssembly builds inherit all safety and link-time optimization invariants from `[profile.release]` while optimizing codegen for compact `.wasm` binary size.

2. **Trunk, Dist Staging, `oxidize_wasm` SDK, and CI Target Cache Wiring**:
   - Set `cargo_profile = "wasm-release"` alongside `wasm-opt = "z"` under `[build]` in [`apps/math_explorer_gui/Trunk.toml`](../../apps/math_explorer_gui/Trunk.toml).
   - Update [`scripts/finalize_web_dist.sh`](../../scripts/finalize_web_dist.sh) to resolve `traceability_manifest.json` from `wasm32-unknown-unknown/wasm-release` target directories first before falling back to `release` and `debug`.
   - Update `oxidize_wasm` packaging in [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) and [`crates/04_bindings/oxidize_wasm/README.md`](../../crates/04_bindings/oxidize_wasm/README.md) to compile with `--profile wasm-release` and bind `target/wasm32-unknown-unknown/wasm-release/oxidize_wasm.wasm`.
   - Extend [`.github/actions/cargo-cache/action.yml`](../../.github/actions/cargo-cache/action.yml) to include `target/wasm-release` and `target/<triple>/wasm-release` directory rules alongside `debug` and `release`.

3. **Profile Verification Gate & Modularization (`unified_verification`)**:
   - Extract workspace version and `README.md` parity helpers into [`apps/unified_verification/src/profile/version_sync.rs`](../../apps/unified_verification/src/profile/version_sync.rs) to keep [`apps/unified_verification/src/profile.rs`](../../apps/unified_verification/src/profile.rs) well below the 500-line ceiling.
   - Extend `check-profiles` to enforce `[profile.release]` (`opt-level = 3`, `overflow-checks = true`), require `[profile.wasm-release]` (`inherits = "release"`, `opt-level = "z"`, without disabling `overflow-checks`), and reject member-level `[profile.wasm-release]` overrides across all workspace crates.

## Verification Commands

```bash
cargo run -p xtask -- check-profiles
cargo run -p unified_verification -- lint-workflows
cargo run -p xtask -- test-wasm
cargo build --target wasm32-unknown-unknown --profile wasm-release -p oxidize_wasm
wasm-bindgen --target web --typescript --out-dir target/wasm-sdk-pkg --out-name oxidize_wasm \
  target/wasm32-unknown-unknown/wasm-release/oxidize_wasm.wasm
bash scripts/verify_wasm_budget.sh --sdk target/wasm-sdk-pkg 256000
cargo run --release -p oxidize-cli --features pure_math --example bench_rk4_alloc
```

## Consequences

- **Positive**: Standard `cargo build --release`, `cargo run --release`, and desktop installers (`cargo packager --release`) automatically receive full `opt-level = 3` CPU loop vectorization while retaining `overflow-checks = true`, fat LTO, and `panic = "abort"`.
- **Positive**: WebAssembly GUI (`math_explorer_gui`) and standalone SDK (`oxidize_wasm`) builds automatically use `wasm-release` (`opt-level = "z"`) and stay well within the `5 MB` and `250 KB` compressed size budgets without member manifest overrides.
- **Neutral**: Custom Cargo profile artifacts for WebAssembly release builds reside under `target/wasm32-unknown-unknown/wasm-release/`, cached in CI via `.github/actions/cargo-cache/action.yml`.
