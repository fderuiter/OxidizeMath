# Math Diagnostics Derive

Procedural derive macro implementing zero-allocation `math_diagnostics::Diagnostic` for leaf and umbrella error types.

## 1. Overview & Architecture

The `math_diagnostics_derive` crate provides `#[derive(Diagnostic)]`, a Tier 0 procedural macro that eliminates repetitive `Diagnostic` trait implementations, `as_diagnostic` match tables, and transitive `From` forwarding across `#![no_std]` and `std` error enums in OxidizeMath.

All generated code relies exclusively on `::core::` and `::math_diagnostics::` paths so downstream `#![no_std]` and `wasm32` crates compile without `std` or heap allocations.

### Supported Modes

- **Leaf mode (default)**: Generates `severity()` (defaulting to `Severity::Error`, overridable per type or per variant via `#[diagnostic(severity = "...")]`) and `visit_fields()` recording `"error_type"` and `"description"`. Supports `#[diagnostic(delegate)]` on wrapper variants, `#[diagnostic(record)]` on structured fields, `#[diagnostic(extra("key" = "value"))]` for static tags, and `#[diagnostic(forward(Variant => [ErrA, ErrB]))]` for transitive `From` impls.
- **Umbrella mode (`#[diagnostic(umbrella)]`)**: Enforces ADR 20261123 invariants at compile time by requiring `#[non_exhaustive]` on the enum and rejecting `#[error(transparent)]` on variants. Delegates `severity()` and `visit_fields()` to each variant's inner error, records `"umbrella_type"`, preserves variant `#[cfg(...)]` attributes, and generates transitive `From` impls from `#[diagnostic(forward(Variant => [ErrA, ErrB]))]`.

---

## 2. Developer Instructions

Enable the `derive` feature on `math_diagnostics` and annotate leaf or umbrella error types with `#[derive(Diagnostic)]`:

```rust
use core::fmt;
use math_diagnostics_derive::Diagnostic;

mod stub {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Severity { Info, Warning, Error, Fatal }
    pub trait DiagnosticVisitor {
        fn record_str(&mut self, _key: &str, _val: &str) {}
        fn record_display(&mut self, _key: &str, _val: &dyn core::fmt::Display) {}
    }
    pub trait Diagnostic: core::error::Error {
        fn severity(&self) -> Severity;
        fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor);
    }
}
use stub::{Diagnostic, Severity};

#[derive(Debug, Diagnostic)]
#[diagnostic(crate = stub, severity = "Warning")]
pub enum SampleLeafError {
    InvalidInput,
}

impl fmt::Display for SampleLeafError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid input")
    }
}

impl core::error::Error for SampleLeafError {}

assert_eq!(SampleLeafError::InvalidInput.severity(), Severity::Warning);
```

---

## 3. Ecosystem Integration

This crate is an internal Tier 0 proc-macro crate re-exported through `math_diagnostics` when the `derive` Cargo feature is enabled.
