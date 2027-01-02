# ADR 20270101: Forward `rand_chacha/std` from `math_rng/std` for Native AVX2 Dispatch

## Status

Accepted (2027-01-01).

## Context

After upgrading the workspace to `rand` 0.10 and `rand_chacha` 0.10 with `default-features = false` in root `Cargo.toml`, `crates/00_foundation/math_rng/Cargo.toml` declared `rand_chacha = { workspace = true, default-features = false }` without forwarding `rand_chacha/std` from its `std` feature. As a result, native `std` builds compiled `ppv-lite86` without its `std` feature, disabling runtime `is_x86_feature_detected!("avx2")` dispatch and forcing `ChaCha8Rng` onto an SSE2-only fallback across all dependent crates and benchmarks.

## Decision

1. **Forward `rand_chacha/std` from `math_rng`'s `std` feature.** Add `"rand_chacha/std"` to `[features].std` in `crates/00_foundation/math_rng/Cargo.toml` while keeping `default = []` and `rand_chacha = { workspace = true, default-features = false }` intact.
2. **Preserve `no_std`, bare-metal, and WebAssembly isolation.** Do not enable default features on `rand_chacha` in root `Cargo.toml`. All non-`std` legs (`no-default-features`, `alloc`, `serde`, `alloc,serde`) and `oxidize_wasm` remain free of `rand_chacha/std` and `ppv-lite86/std`.
3. **Guard the resolved feature graph in `xtask`.** Add a fast `cargo tree`-based regression test in `apps/xtask/src/no_std/tests.rs` asserting that `math_rng/std` activates `rand_chacha/std` and `ppv-lite86/std`, while non-`std` `math_rng` legs and `oxidize_wasm` do not.

## Consequences

- Native `std` builds of `oxidizemath`, `oxidize-cli`, benchmarks, and dependent crates automatically activate `rand_chacha/std` and `ppv-lite86/std`, restoring runtime AVX2 ChaCha8 dispatch on capable `x86_64` CPUs without changing PRNG algorithms or deterministic output streams.
- `no_std`, `thumbv7em-none-eabihf`, and `oxidize_wasm` builds incur zero `std` leaks and zero WASM bundle growth.
- Future RNG dependency upgrades fail fast in `cargo test -p xtask` if `rand_chacha/std` or `ppv-lite86/std` forwarding regresses.
