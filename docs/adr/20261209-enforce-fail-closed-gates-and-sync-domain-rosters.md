# ADR 20261209: Enforce Metadata-Driven Fail-Closed Gates and Sync Missing Domain Rosters

## Status

Accepted

## Context

Workspace verification previously allowed several blind spots to pass green:

1. `apps/unified_verification/src/dag_gate.rs` excluded `oxidize-cli` from `FEATURE_ISOLATED_PACKAGES`, silently skipped absent candidate domain features instead of failing closed, and only audited external dependency bans (`nalgebra`, `rustfft`, `statrs`) on `03_domains` and `apps`, skipping `01_pure` and `04_bindings`.
2. `apps/oxidize-cli/Cargo.toml` omitted the `actuarial` domain feature declared on `oxidizemath`.
3. `crates/04_bindings/scientific_verification/Cargo.toml` omitted four active Tier 3 domain crates (`domain_actuarial`, `domain_analytics`, `domain_cs`, `domain_or`), `solvers/neuro_applied_ai.rs` mislabeled `ReplicatorDynamics` and `FixedPointSolver` certificates as `"domain_applied"` instead of `"domain_economics"`, and `unified_verification` did not verify Tier 3 domain coverage against `WorkspaceManifestModel::domain_pkgs()`.
4. `traceability.toml` marked `engine_opt` as `Validated` against `spec:engine_opt_v1` without a `docs/math_specs/engine_opt.md` file, `docs/math_specs/README.md` carried a stale crate count and omitted `engine_opt.md`, `domain_actuarial.md`, `domain_economics.md`, and `game_theory.md`, and `doc_audit` did not enforce specification parity for `math_contract = true` crates.

## Decision

1. Add `actuarial = ["pure_math", "oxidizemath/actuarial"]` to `apps/oxidize-cli/Cargo.toml` and include `oxidize-cli` in `FEATURE_ISOLATED_PACKAGES`.
2. Fail closed in `dag_gate::collect_dag_violations` whenever any feature-isolated package lacks a candidate domain feature, and expand `audit_external_dependency_policy` to cover `01_pure` and `04_bindings` alongside `03_domains` and `apps` (banning direct `rustfft` and `statrs` across all four tiers and allowlisting only legacy `nalgebra` consumers `pure_math`, `oxidizemath`, `markdown_tests`, and `scientific_verification`).
3. Link `domain_actuarial`, `domain_analytics`, `domain_cs`, and `domain_or` in `scientific_verification/Cargo.toml`, correct the `domain_economics` labels in `solvers/neuro_applied_ai.rs`, add Tier 1 solver certificates covering all previously uncertified Tier 3 domain crates (`domain_actuarial`, `domain_analytics`, `domain_cs`, `domain_engineering`, `domain_finance`, `domain_medicine`, `domain_or`, raising `CERTIFIED_SOLVER_COUNT` from `55` to `62`), and add a metadata-driven `domain_coverage` gate in `unified_verification`.
4. Author `docs/math_specs/engine_opt.md`, update `docs/math_specs/README.md` to index all specifications on disk with the accurate crate count (`21`), and add a fail-closed `doc_audit::spec_parity` gate enforcing parity across `math_contract = true` engine/domain crates, `docs/math_specs/`, and `docs/math_specs/README.md`.

## Consequences

- Adding a new Tier 3 domain crate or `math_contract = true` engine crate now fails closed in `unified_verification` until its CLI feature, `scientific_verification` link, Tier 1 solver certificate, and mathematical specification are wired.
- Direct `rustfft`, `statrs`, or non-allowlisted `nalgebra` dependencies in `01_pure` and `04_bindings` are immediately rejected by `check-dag`.
- All Tier 1 solver certificates report accurate owning crate names without modifying `verification_trust.json`.
