# ADR 20261207: Enforce Ratcheted Doctest Floors and Scoped Runner Gates

## Status

Accepted

## Context

Prior documentation verification checked Markdown guides, crate READMEs, and `#![doc = include_str!("../README.md")]` wiring, but left three structural coverage gaps:

1. **Zero `src/` doctest gaps in lower tiers and bindings**: Several `#![no_std]` Tier 0 substrates (`math_memory`, `math_rng`, `math_scalars`), Tier 2 numerical engines (`engine_linalg`, `engine_opt`, `engine_diffeq`, `engine_pde`, `engine_symbolic`), and Tier 4 binding/facade crates (`oxidizemath`, `oxidize_wasm`, `scientific_verification`) had zero executable `src/` doctests, while `oxidizemath` omitted `pub use math_rng;` and several single-domain README doctests.
2. **Unchecked `.rs` rustdoc fences and facade imports**: `static_gates.rs` and `facade_imports.rs` audited Markdown files for unapproved `ignore`/`no_run`/`allow_fail` fences and internal crate imports, but did not inspect `///` / `//!` doc-comment code fences in `.rs` files or enforce ratcheted per-crate `src/` executable doctest floors.
3. **Runner blind spots**: `xtask test-features` ran `math_explorer --benches` without `cargo test --doc -p math_explorer`, and `xtask lint-push` ran Clippy and traceability checks without executing scoped `cargo test --doc` on directly touched library crates.

## Decision

1. **Executable `#![no_std]` and Facade Doctests**:
   - Add `#![no_std]` executable `src/` doctests across Tier 0 substrates (`math_memory`, `math_rng`, `math_scalars`) and Tier 2 engines (`engine_linalg`, `engine_opt`, `engine_diffeq`, `engine_pde`, `engine_symbolic`), verified across all `xtask check-no-std` legs.
   - Add `src/` doctests to Tier 4 crates (`oxidizemath`, `oxidize_wasm`, `scientific_verification`), re-export `pub use math_rng;` from `oxidizemath`, and align `crates/04_bindings/oxidizemath/README.md` with `math_rng`, `applied::battery_degradation`/`engineering`, and feature-gated doctests across all eight domain features.
   - Regenerate `apps/unified_verification/api_baseline/oxidizemath.json` to record the new `math_rng` facade re-export.

2. **Ratcheted `src/` Doctest Floors & `.rs` Fence/Import Gates**:
   - Extend `[doc_verification]` in `verification_whitelist.toml` and `apps/unified_verification/src/whitelist.rs` with `doctest_floor_exempt_crates` (exempting only `egui_plot`, `markdown_tests`, and `math_explorer`) and `[doc_verification.min_src_doctests]` floors for all 28 non-exempt workspace library crates.
   - Add `apps/unified_verification/src/doc_audit/rs_fences.rs` and `doctest_floors.rs`, enforcing ratcheted per-crate `src/` executable doctest floors and string-literal-safe `.rs` `ignore`/`no_run`/`allow_fail` fence caps in both `check-docs` and `batch-staged`.
   - Extend `facade_imports.rs` and `staged_guides.rs` to audit `oxidizemath` and `math_explorer` `src/` rustdoc fences for internal crate imports while keeping pre-commit `lint-staged` purely static (zero `rustdoc` invocations).

3. **Scoped Runner Gates in `xtask`**:
   - Update `apps/xtask/src/features.rs` to execute `cargo test --doc -p math_explorer <feature-flags>` across `core-only`, single-domain, and `all-features` selectors.
   - Update `apps/xtask/src/staged/push.rs` to run scoped `cargo test --doc -p <crate>... --all-features` on directly touched library crates during `lint-push` while skipping binary-only packages under `apps/`.

## Consequences

- Every non-exempt library crate in the workspace is guaranteed to maintain at least its ratcheted floor of executable `src/` doctests, preventing silent regressions in both `check-docs` and pre-commit `batch-staged`.
- Unapproved `ignore`, `no_run`, or `allow_fail` fences in `.rs` doc comments and internal crate imports in facade `src/` rustdoc examples are blocked statically without slowing down pre-commit hooks.
- Both `math_explorer` feature-matrix doctests and pre-push scoped library doctests execute automatically before changes reach CI.
