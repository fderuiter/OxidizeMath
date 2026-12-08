# 20261207 — Ratchet Opted-Out Functions and Decompose Sharded Structs

## Status

Accepted

## Context

`evaluate_opt_out_caps` previously ratcheted the count of file-level `#![cfg_attr(any(), verified(opt_out = "..."))]` attributes rather than opted-out production functions. As a result, splitting a 490-line opted-out file into two smaller modules incremented the workspace opt-out debt cap, creating structural pressure against modular decomposition and encouraging large structs with `impl` blocks sharded across dozens of files (`SimulationFramework` across 29 files, `OdeSolverTool` across 17 files, `MathExplorerApp`, and `ChladniWaveTankTool`), multi-hop `#[path]` chains in `async_sim/webgpu`, and inline test modules competing for the 500-line file budget.

Additionally, any edit to `verification_whitelist.toml` escalated `lint-staged` into full-workspace Clippy even when the staged diff only touched `[verification_debt]` caps.

## Decision

1. **Function-Level Opt-Out Ratchet (`oxidize_core` & `unified_verification`)**:
   - Extend `oxidize_core::ast_visitor::AstVisitor` with `with_scope(is_dedicated_test, inherited_opt_out)` and `file_level_opt_out_reason(&syn::File)` to count opted-out **production functions** (`opted_out_prod_funcs` and `opted_out_prod_reasons`) while excluding `#[cfg(test)]` items and `#[test]` functions.
   - Update `evaluate_opt_out_caps` to enforce `[verification_debt.opt_out_reasons]` and `[verification_debt.crate_opt_out_caps]` against opted-out production function counts, making module splitting debt-neutral.
2. **Scoped Module Opt-Out Inheritance & Dedicated Test Exemption**:
   - Propagate `[[verify_suite.opt_outs]]` parent-module opt-out scope to child submodules in `oxidize_core::traceability::analysis` and `unified_verification::staged_traceability`, while keeping `audit_headless_gui_opt_out` active on every explicit or inherited `gui_tool` file.
   - Exempt dedicated test modules matched by `is_dedicated_test_path` from requiring file-level `opt_out = "tests"` attributes or incrementing opt-out debt caps.
   - Endorse out-of-line `tests.rs` submodules under `#[cfg(test)]` in `CONTRIBUTING.md` and `AGENTS.md`.
3. **File-Length Soft Warning & Debt-Only Whitelist Routing**:
   - Emit a non-blocking warning at 450 lines in `check_file_lengths` during `lint-staged` while retaining the hard 500-line ceiling.
   - Narrow `is_root_config_escalation` (`xtask::staged::graph` and `unified_verification::batch`) so staged `verification_whitelist.toml` diffs touching only `[verification_debt]` run `check-certificate` without triggering full-workspace Clippy.
4. **Encapsulate Sharded GUI Structs & Remove `#[path]` Chains**:
   - Replace multi-hop `#[path]` chains in `apps/math_explorer_gui/src/async_sim/webgpu` with standard directory modules.
   - Encapsulate `ChladniWaveTankTool`, `MathExplorerApp`, `OdeSolverTool`, and `SimulationFramework` into private owned sub-structs (reducing non-private fields by >= 60% each) and consolidate `impl OdeSolverTool` and `impl SimulationFramework` into 4 files each while preserving all JSON preset and URL state schemas.

## Consequences

- Splitting opted-out modules into focused submodules is now strictly debt-neutral.
- Dedicated test modules (`tests.rs`, `*_tests.rs`, `tests_*.rs`, `tests/**`) receive a dedicated 500-line budget without boilerplate `opt_out = "tests"` headers.
- `oxidize_core` gains two additive public items (`AstVisitor::with_scope`, `file_level_opt_out_reason`); no `Certified` crate public APIs are modified, and the 15-key `Verification_Certificate.json` schema and all `[verify_suite]` assertion density floors remain unchanged.
