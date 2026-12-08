# ADR 20261202: Canonical Five-Tier Crate Layout and Zero-Override DAG Gates

## Status

Accepted

## Context

Following [ADR 20261125](20261125-metadata-driven-tier-migration.md) and [ADR 20261127](20261127-enforce-tier-dag-and-kernel-promotion.md), six workspace crates still diverged physically from the canonical five-tier architecture (`00_foundation` -> `01_pure` -> `02_engines` -> `03_domains` -> `04_bindings` -> `apps`):

1. `diagnostics`, `federated_registry`, and `oxidize_core` lived under `crates/01_core/` with `TierKind::Core01` (`"01_core"`), while `docs/architecture/system_overview.md` and `DagTier::Pure01` referred to Tier 1 as `01_pure`.
2. `math_commons` resided in `crates/02_engines/math_commons` (`tier = "02_engines"`) and `pure_math` resided in `crates/03_domains/pure_math` (`tier = "03_domains"`), even though Tier 2 engines and Tier 3 domain crates depend downward on them as Tier 1 mathematical substrates.
3. Vendored `egui_plot` resided at the repository root (`egui_plot/`) without `[package.metadata.oxidize]` tier metadata.

To compensate for these transitional paths, `apps/unified_verification` carried hardcoded package-name overrides in `dag_gate::classify_package`, a `dep_pkg.name.starts_with("domain_")` filter and `ReleaseRole::Vendored` skips in `manifest_model::audit_tier_dependencies`, and normal-dependency-only cycle detection that missed `dev-dependencies` and `build-dependencies` cycles.

## Decision

1. **Canonical `TierKind::Pure01` (`"01_pure"`)**:
   - Replace `TierKind::Core01` (`"01_core"`) with `TierKind::Pure01` (`"01_pure"`) in [crates/01_pure/oxidize_traceability/src/workspace_meta.rs](../../crates/00_foundation/workspace_manifest/src/metadata.rs) and update path matchers in [crates/01_pure/oxidize_traceability/src/traceability/maturity.rs](../../crates/01_pure/oxidize_traceability/src/traceability/maturity.rs).
2. **Physical Crate Relocations**:
   - Relocate `diagnostics`, `federated_registry`, `oxidize_core`, `math_commons`, and `pure_math` into `crates/01_pure/<pkg>` with `[package.metadata.oxidize] tier = "01_pure"`, removing `crates/01_core/`.
   - Relocate `egui_plot` into [crates/04_bindings/egui_plot](../../crates/04_bindings/egui_plot/Cargo.toml) with `[package.metadata.oxidize] tier = "04_bindings"` and `release_role = "vendored"`, updating `[patch.crates-io]` in root [Cargo.toml](../../Cargo.toml).
   - Preserve all Cargo package names, facade re-exports, and `<pkg>:<rel_path>` keys so `traceability.toml` and `api_baseline.json` require zero signature breaks.
3. **Fail-Closed Zero-Override DAG & Profile Gates**:
   - Remove all runtime package-name overrides and prefix heuristics from [apps/unified_verification/src/dag_gate.rs](../../apps/unified_verification/src/dag_gate.rs) so `classify_package` derives strictly from `[package.metadata.oxidize]` verified against `TierKind::from_member_path`.
   - Enforce intra-tier ordering inside `01_pure` (`{diagnostics, federated_registry, oxidize_core} < math_commons < pure_math`) in both `check-dag` and `check-profiles`.
   - Remove the `starts_with("domain_")` filter and `ReleaseRole::Vendored` skips from [apps/unified_verification/src/doc_audit/manifest_dag_checks.rs](../../apps/unified_verification/src/doc_audit/manifest_dag_checks.rs) so all peer Tier 3 edges and vendored tier bounds (`dst <= 02_engines`, `src >= 04_bindings`) fail closed.
   - Expand cycle detection in both `dag_gate.rs` and `manifest_dag_checks.rs` across `dependencies`, `dev-dependencies`, and `build-dependencies`.

## Consequences

- Every workspace member resides physically under `crates/00_foundation..04_bindings` or `apps/` with 1-to-1 parity between directory tier, `[package.metadata.oxidize].tier`, and [docs/architecture/system_overview.md](../architecture/system_overview.md).
- Contributors adding new crates under `crates/01_pure` or `crates/03_domains` automatically receive tier and peer-isolation enforcement without modifying verification source code.
- Cyclic edges across normal, dev, or build dependencies and upward intra-`01_pure` or vendored edges fail closed during both `check-dag` and `check-profiles`.
