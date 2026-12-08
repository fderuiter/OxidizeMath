# `workspace_manifest`

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-1f6feb.svg)

> **Maturity Tier:** `Validated` — zero-dependency pure-`std` Cargo workspace manifest parser, `[package.metadata.oxidize]` schema, dependency closure graph, and root-escalation policy shared across `oxidize_core`, `xtask`, and `unified_verification`.

## 1. Overview & Architecture

`workspace_manifest` is a Tier 0 (`crates/00_foundation`) pure-`std` crate with zero external dependencies. It provides the single source of truth for:

- **Workspace Root & Member Discovery (`toml_lite`)**: Ancestor `[workspace]` lookup, `workspace.members` parsing, `[patch.crates-io]` detection, and `[package]` field extraction.
- **Declarative Metadata (`metadata`)**: `[package.metadata.oxidize]` schema (`TierKind`, `ReleaseRole`, `FacadeRole`, `MaturityLevel`, `OxidizeMetadata`, `WorkspacePackageMeta`) including `maturity`, `wasm_target`, `theory_verified`, and `security_required`.
- **Dependency Graph & Escalation (`graph`)**: Pure-`std` workspace dependency parsing (`normal`, `dev`, `build`), reverse-dependent closure expansion, web/GUI reachability closures, and the shared `is_root_escalation_path` rule.
- **WebAssembly Target Discovery (`wasm`)**: Metadata-driven `wasm32-unknown-unknown` crate discovery and `cargo test` invocation construction.

```rust
use workspace_manifest::{parse_oxidize_metadata_std, MaturityLevel, TierKind};

let manifest = r#"
[package]
name = "demo_domain"

[package.metadata.oxidize]
tier = "03_domains"
release_role = "release"
facade_role = "domain"
facade_module = "demo"
traceability = true
maturity = "Validated"
wasm_target = true
theory_verified = true
security_required = true
"#;

let meta = parse_oxidize_metadata_std(manifest);
assert_eq!(meta.tier, Some(TierKind::Domains03));
assert_eq!(meta.maturity, Some(MaturityLevel::Validated));
assert_eq!(meta.wasm_target, Some(true));
assert_eq!(meta.theory_verified, Some(true));
assert_eq!(meta.security_required, Some(true));
```

## 2. Developer Instructions

Run unit tests and WebAssembly compilation checks from the workspace root:

```bash
cargo test -p workspace_manifest --all-features
cargo check -p workspace_manifest --target wasm32-unknown-unknown
```
