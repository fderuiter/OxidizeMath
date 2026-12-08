# Oxidize Traceability

AST analysis, workspace traceability scanning, maturity registries, virtual filesystems, and Cargo workspace discovery utilities for OxidizeMath governance and tooling.

## 1. Overview & Architecture

The `oxidize_traceability` crate isolates governance, static analysis, and virtual asset I/O from the runtime mathematical primitives in `oxidize_core`. Host builds read `traceability.toml` from disk on demand (never recompiling downstream crates when `traceability.toml` changes), while `wasm32` builds stage `traceability.toml` and crate maturity metadata into `OUT_DIR` for offline browser tier lookups.

### Module Structure

- **`ast_visitor`** (feature `ast-analysis`): Single-pass `syn` syntax tree visitor (`AstVisitor`) counting functions, assertions, theorem bindings, and `#[verified]` coverage across Rust source files.
- **`path_utils`**: Cross-platform forward-slash path normalization helpers (`normalize_path`, `strip_and_normalize`, `join_and_normalize`).
- **`traceability`**: Literature citation scanner, shared `syn` AST cache (`AstCache`), `MaturityRegistry`, `TraceabilityEngine` / `TraceabilityReport`, Lean 4 proof digest helpers, and precomputed manifest schemas (`TraceabilityManifestPayload`, `VerificationCertificate`).
- **`vfs`**: Asynchronous virtual file system layer (`VirtualFileSystem`, `WasmVfs`, `DefaultVfs`) abstracting asset access across native and browser environments.
- **`workspace`**: Cargo workspace member discovery, metadata parsing, and transitive dependency graph utilities (`get_workspace_members`, `parse_workspace_members`, `discover_workspace_packages`).

---

## 2. Developer Instructions

### Normalizing Paths and Parsing Maturity Registries

```rust
use oxidize_traceability::path_utils::normalize_path;
use oxidize_traceability::traceability::{MaturityRegistry, MaturityTier};

assert_eq!(normalize_path("crates\\01_pure\\pure_math\\src"), "crates/01_pure/pure_math/src");

let registry = MaturityRegistry::parse_toml_str(
    "[modules]\npure_math = \"Certified\"\n[links]\npure_math = \"spec:pure_math_foundations_v1\"\n",
);
assert_eq!(registry.module_tier("pure_math"), Some(MaturityTier::Certified));
```

---

## 3. Ecosystem Integration

Developer verification gates in `unified_verification`, verification harnesses in `scientific_verification`, and traceability/maturity views in `math_explorer_gui` consume `oxidize_traceability`, while runtime mathematical crates (`oxidize_core`, `pure_math`, `math_commons`, `02_engines/*`, `03_domains/*`, and `oxidizemath`) remain free of parser, AST, and `traceability.toml` build-script dependencies.
