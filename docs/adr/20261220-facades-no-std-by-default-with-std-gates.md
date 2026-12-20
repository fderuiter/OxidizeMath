# ADR: Make Rust Facades `#![no_std]` by Default with Explicit `alloc`/`std` Gates

## Status

Accepted (2026-12-20)

## Context

The top-level Rust facades (`crates/04_bindings/oxidizemath` and `crates/04_bindings/math_explorer`) previously forced the Rust standard library unconditionally:

1. Neither crate declared `#![cfg_attr(not(feature = "std"), no_std)]`, and `oxidizemath/Cargo.toml` depended on `#![no_std]` lower-tier crates with default features enabled (pulling in `std` transitively) as well as unconditional `std`-only crates (`diagnostics`, `oxidize_core`).
2. `oxidizemath` did not expose `math_rng` (`rng`) at the facade surface, gated `diagnostics` through the `std`-only `diagnostics` crate instead of `#![no_std]` `math_diagnostics`, and coupled the `#![no_std]` `actuarial` feature to `pure_math` (which requires `std`).
3. `define_facade_error!` relied on `std::result::Result`, `std::fmt`, `std::error::Error`, and unconditional `Io(std::io::Error)` / `Diagnostic(DiagnosticError)` variants, preventing bare-metal `thumbv7em-none-eabihf` compilation.
4. `oxidizemath/README.md` and `math_explorer/README.md` lagged behind the 15 domain features, placed `win_ratio` under `epidemiology` rather than `medicine`, and lacked `#![no_std]` quick-start guidance; `xtask test-features` did not verify isolated per-domain facade doctests, and `xtask`'s `no_std` unit tests did not assert discovery of `FacadeRole::Facade` / `FacadeRole::CompatFacade`.

## Decision

1. **Make `oxidizemath` and `math_explorer` `#![no_std]` by default**:
   - Add `#![cfg_attr(not(feature = "std"), no_std)]` and `#[cfg(feature = "alloc")] extern crate alloc;` to `oxidizemath`, and `#![cfg_attr(not(feature = "std"), no_std)]` to `math_explorer`.
   - Keep `default = []` and expose explicit `alloc` and `std` features (with `std` implying `alloc` and enabling optional `diagnostics` and `oxidize_core` dependencies).
   - Set `default-features = false` on all `#![no_std]` lower-tier dependencies in `oxidizemath/Cargo.toml`, forward `alloc` and `std` cleanly, and prevent `serde` from leaking `std` or `alloc`.
   - Decouple `actuarial` from `pure_math` (`actuarial = ["dep:domain_actuarial"]` in `oxidizemath`, `actuarial = ["oxidizemath/actuarial"]` in `math_explorer`), while `pure_math` continues to imply `std`.
   - Update host downstream crates (`oxidize_ffi`, `oxidize_py`, `oxidize-cli`) to opt into `oxidizemath` with `features = ["std"]`, and gate `std`-only integration tests (`facade_exports`, `no_std_diagnostics_and_causal_wiring`) via `required-features = ["std"]`.
2. **Preserve `#![no_std]` facade ergonomics and API clarity**:
   - Unconditionally re-export `math_rng as rng` (and its core RNG types in `prelude`) and `math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity}` in `prelude`.
   - Refactor `define_facade_error!` and `error/*` to use `core::result::Result`, `core::fmt`, `core::error::Error`, and `math_diagnostics`, gating `Io(std::io::Error)` and `Diagnostic(DiagnosticError)` behind `#[cfg(feature = "std")]` and AST error variants behind `#[cfg(feature = "alloc")]`.
   - Gate `alloc`-backed convenience solvers in `oxidizemath/src/solvers.rs` behind `#[cfg(feature = "alloc")]` while keeping zero-alloc `fit_curve_f64` and `fft_1d_inplace_f64` available in bare `#![no_std]`.
   - Regenerate `apps/unified_verification/api_baseline/oxidizemath/{error,lib,prelude}.json` to reflect the intentional feature-gated facade surface.
3. **Align documentation, doctests, and `xtask` verification**:
   - Document all 15 domain features, `pure_math`, `applied`, `alloc`, `std`, `serde`, and `runtime-metrics` in `oxidizemath/README.md` and `math_explorer/README.md`, move `win_ratio` under `medicine`, and add `#![no_std]` Quick Start notes to `README.md` and `docs/README.md`.
   - Extend `apps/xtask/src/features.rs` to run isolated `cargo test --doc -p oxidizemath --no-default-features --features <feature>` for each feature selector, and add `FacadeRole::Facade` / `FacadeRole::CompatFacade` discovery and capability assertions in `apps/xtask/src/no_std/tests.rs`.

## Consequences

- `oxidizemath` and `math_explorer` compile cleanly on `thumbv7em-none-eabihf` under `--no-default-features` and `--no-default-features --features actuarial,serde` with zero `std` or `alloc` leaks in the dependency graph.
- All `xtask check-no-std` legs (default, no-default-features, `alloc`, `serde`, `alloc,serde`) pass for both facades, and all 17 individual facade feature doctests pass in isolation.
- Downstream host crates opting into `features = ["std"]` retain full access to `diagnostics`, `boundary`, `export`, `mesh`, `MathError::Io`, and `MathError::Diagnostic`.
