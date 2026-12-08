# Declarative Facade Macro and Call-Graph Error Umbrellas

## Status

Accepted

## Context

Error plumbing across OxidizeMath previously suffered from five recurring maintenance hazards:

1. `crates/04_bindings/oxidizemath` duplicated an 88-variant list across `src/error.rs`, `src/error/impls.rs`, and `src/error/conversions.rs`, requiring three-way manual edits for every new error type.
2. `apps/unified_verification` enforced domain umbrella `From<E>` conversions against transitive Cargo dependencies on Tier 2 engines rather than actual AST usage, forcing domains (`domain_ai`, `domain_engineering`, `domain_or`) to wrap unreachable engine errors and forcing `engine_opt` to re-export `PdeError`.
3. `__doctest_facade` blocks in `pure_math` and `domain_*` crates manually listed every error identifier instead of glob-exporting `crate::error::*`.
4. `crates/04_bindings/oxidizemath/tests/facade_exports/umbrella_checks.rs` hardcoded variant counts (`74`, `80`) and manual prelude tuples.
5. `crates/01_pure/math_commons/src/error/math_serde.rs` drifted out of sync with production `MathError::NumericalError` and `MathError::ConversionError` literals while non-Certified domains constructed ad-hoc `MathError` literals instead of domain-specific errors.

## Decision

1. **Single-source declarative facade macro**: Introduce `define_facade_error!` in `crates/04_bindings/oxidizemath/src/error/impls.rs` and invoke it once in `crates/04_bindings/oxidizemath/src/error.rs` to generate `pub enum Error`, `From` conversions, `std::error::Error::source`, and zero-allocation `Diagnostic` delegation. Update `apps/unified_verification` (`api_drift/visitor.rs` and `api_drift/facade_umbrella.rs`) to inspect `define_facade_error!` directly.
2. **Call-graph / AST-scoped engine umbrella checks**: Replace transitive engine dependency checks in `apps/unified_verification/src/api_drift/facade_umbrella.rs` and `doc_audit/manifest_model.rs` with AST usage scanning over non-error crate sources. Remove the indirect `PdeError` re-export from `engine_opt` and prune unused engine variants from `domain_ai`, `domain_engineering`, and `domain_or` while preserving all `Certified` crate APIs (including `EpidemiologyDomainError`).
3. **Glob doctest facade error exports**: Replace manual error lists inside `__doctest_facade` with `pub use crate::error::*;` in `pure_math` and all `domain_*` crates.
4. **Dynamic facade export tests**: Replace hardcoded variant counts and prelude tuples in `umbrella_checks.rs` with slice-length checks and a declarative `assert_prelude_reexports!` macro.
5. **Enforced `MathError` serde registry**: Migrate non-Certified `domain_ai`, `domain_biology`, and `domain_physics` call sites off ad-hoc `MathError` literals onto domain errors, sync `KNOWN_NUMERICAL_REASONS` and `KNOWN_CONVERSION_REASONS` in `math_serde.rs`, and add an AST gate (`apps/unified_verification/src/error_contracts/math_serde_literals.rs`) rejecting unregistered production `MathError` literals.

## Consequences

- Adding or removing an error type in `oxidizemath` now edits a single table entry in `crates/04_bindings/oxidizemath/src/error.rs`.
- Domain umbrellas wrap only engine errors actually referenced in their non-error code or public signatures.
- `MathError` remains `Copy`, `Eq`, and `#![no_std]` without `alloc`, with CI-enforced deserialization fidelity for every production literal.
- Zero `Certified` crate public signatures are modified.
