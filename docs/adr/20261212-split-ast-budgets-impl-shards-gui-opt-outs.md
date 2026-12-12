# ADR 20261212: Split AST File-Length Budgets, Gate Inherent Impl Shards, and Scope GUI Opt-Outs

## Status

Accepted

## Context

`apps/unified_verification` previously enforced a single 500-line raw physical line ceiling across production Rust files, counting inline `#[cfg(test)]` modules against production code. To stay under 500 lines without refactoring, large GUI tool structs (`MathExplorerApp`, `AttractorPlotter`, `GeodesicPlaygroundTool`, `ChladniWaveTankTool`, `GraphEditorTool`, `MorphogenesisTool`) were split across 8–16 sibling `impl` files and wired with unguarded `#[path = "..."]` module attributes (14 in `attractors.rs` alone). Meanwhile, `verification_whitelist.toml` tracked `opt_out = "gui_tool"` via exact integer per-reason, per-crate, and per-file ceilings, causing unrelated GUI refactors to fail certificate gates whenever helper counts shifted.

## Decision

1. **Split AST File-Length Budgets**: Extend `apps/unified_verification/src/utils.rs` and its callers (`batch.rs`, `records.rs`, `report/certificate.rs`, `suite_cli.rs`) to measure non-test production Rust spans separately from inline `#[cfg(test)]` spans using `syn` AST spans (`500`-line production hard ceiling, `450`-line staged warning, `400`-line inline test ceiling, with raw-line fallback on syntax error). Dedicated test files and shell scripts retain the 500-line raw physical ceiling.
2. **Cohesion Visitor — Inherent `impl` Shard & Unguarded `#[path]` Gates**: Add `apps/unified_verification/src/policy_audit/cohesion.rs` to count distinct files per inherent `impl` base type (default limit `4` files) and reject new unguarded `#[path = "..."]` module attributes unless paired with `#[cfg(target_arch = ...)]`, `#[cfg(target_os = ...)]`, or `#[cfg(test)]`. Wire both gates into `test-policy-audit` and `staged_member` with downward-only ratchet tables (`[cohesion.impl_shard_caps]` and `[cohesion.unguarded_path_caps]`) in `verification_whitelist.toml`.
3. **Directory-Scoped `gui_tool` Opt-Outs**: Add `gui_tool_scopes` in `apps/unified_verification/src/whitelist/debt.rs` and `verification_whitelist.toml` so `opt_out = "gui_tool"` is authorized by directory prefix across GUI crates without brittle integer ceilings, while retaining strict integer caps on Tier 0–3 scientific crates and preserving `audit_headless_gui_opt_out_with_inherited`.
4. **Consolidate 6 GUI Structs & Remove Unguarded `#[path]` in `attractors.rs`**: Consolidate inherent `impl` blocks for `AttractorPlotter`, `GeodesicPlaygroundTool`, `ChladniWaveTankTool`, `GraphEditorTool`, `MorphogenesisTool`, and `MathExplorerApp` to `<= 4` files each by converting helper shards to module-level free functions with forwarding methods in the kept `impl` files, and replace the 14 unguarded `#[path]` attributes in `apps/gui_workbench_physics/src/tabs/physics/attractors.rs` with standard Rust module layout.

## Consequences

- Inline `#[cfg(test)]` tests no longer consume production file-length budget, while production code remains strictly bounded at 500 lines and inline tests at 400 lines.
- New inherent `impl` shards exceeding 4 files per type and new unguarded `#[path]` attributes fail `test-policy-audit` and pre-commit `staged_member` checks immediately.
- Adding or refactoring GUI helpers inside scoped GUI crates no longer requires editing integer `gui_tool` caps in `verification_whitelist.toml`, while scientific crates remain strictly ratcheted.
- All 6 target GUI structs are now at `<= 4` inherent `impl` files with zero public API drift (`check-api-drift`) and zero JSON preset or URL state schema changes.
