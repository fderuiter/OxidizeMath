# ADR 20261221: Enforce Fail-Closed Security Gate and Complete Tier 5 Suites

## Status

Accepted

## Context

Following ADR 20261207 (which moved `required_security_crates` from `verification_whitelist.toml` into per-crate `[package.metadata.oxidize].security_required` flags) and ADR 20261212 (which expanded batched Tier 5 security suites), `WorkspacePackageMeta::is_security_required` still defaulted to `false` and neither `ci_verification::security_gate` nor `unified_verification` enforced a tier/maturity invariant. As a result, seven of 23 `Validated` Tier 2 and Tier 3 crates declared `security_required = false`, allowing `domain_cs` to skip four existing passing `tests/security_*.rs` suites and leaving six crates (`engine_graph`, `engine_pde`, `engine_prob`, `engine_symbolic`, `domain_economics`, and `domain_or`) without Tier 5 security suites.

## Decision

1. **Default-On Security Policy & Mandatory Invariant (`workspace_manifest`)**: Update `WorkspacePackageMeta::is_security_required` to default to `true` for `FacadeRole::Engine` and `FacadeRole::Domain` (matching `has_math_contract`), and add `WorkspacePackageMeta::is_security_mandatory` returning `true` for crates in `TierKind::Engines02` or `TierKind::Domains03` (or with `FacadeRole::Engine` / `FacadeRole::Domain`) at `MaturityLevel::Validated` or `MaturityLevel::Certified` maturity while keeping `workspace_manifest` pure-`std`.
2. **Fail-Closed Gate & Orphaned Suite Detection (`ci_verification` & `unified_verification`)**: Update `load_security_policy` and `run_check_security_in_workspace` in `apps/ci_verification/src/security_gate.rs` to fail closed if any mandatory crate declares `security_required = false` or if any non-required crate contains orphaned `tests/security_*.rs` files, without reintroducing a manual crate list in `verification_whitelist.toml`. Mirror the mandatory `security_required` invariant in `apps/unified_verification/src/doc_audit/manifest_dag_checks.rs` so `batch-static` catches metadata violations before `check-security`.
3. **Complete Tier 5 Security Coverage**: Set `security_required = true` on `domain_cs` to execute its four existing `tests/security_*.rs` suites, and add `tests/security_boundaries.rs` (using `VerifiedAllocator` and `VerifiedEngine::run_verified` per ADR 20261212) plus `security_required = true` for `engine_graph`, `engine_pde`, `engine_prob`, `engine_symbolic`, `domain_economics`, and `domain_or`. Gate the four `#![no_std]` engine targets with `required-features = ["std"]` so bare-metal `--no-default-features` builds remain green.

## Consequences

- All 23 `Validated` and `Certified` Tier 2 and Tier 3 crates (plus `math_commons`, `pure_math`, and the four opted-in Tier 0 foundation crates) execute `tests/security_*.rs` in preflight `check-security`.
- Any attempt to self-exempt a `Validated` or `Certified` engine/domain crate or leave orphaned `tests/security_*.rs` files in a non-required crate fails closed in both `batch-static` and `check-security`.
- `Experimental` crates and non-math tiers (`apps`, `04_bindings`, `facade_role = "none"`) remain optional unless they contain `tests/security_*.rs` files.
- All `#![no_std]` engine builds and `Certified` public signatures remain intact.
