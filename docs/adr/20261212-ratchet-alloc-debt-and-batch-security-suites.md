# ADR 20261212: Ratchet Allocation Debt and Expand Batched Tier 5 Security Suites

## Status

Accepted

## Context

Static allocation auditing in `apps/unified_verification/src/alloc_audit/heap_scanner.rs` previously resolved explicit `#[path = "..."]` module attributes against `child_module_dir_for_file(&file_path)` rather than `file_path.parent()`, causing sibling `#[path]` modules to be skipped during NASA Power of 10 Rule 3 audits. `BlockHeapScanner` also missed `OwnedByteArena::from_layout`, `.collect()`, `.join()`, `.resize()`, non-generic `.reserve()`, and constructor paths passed as function values (such as `.map(DVector::from_column_slice)`). At the same time, `#[verified(alloc_ok = "...")]` accepted arbitrary non-empty strings without AST-level debt ratchets in `verification_whitelist.toml`, and `security_required` omitted `math_commons`, foundation `math_*` crates, and `engine_*` crates.

## Decision

1. **Fix `alloc_audit` Sibling `#[path]` Resolution & Extend `BlockHeapScanner`**: Pass `file_path.parent()` alongside `mod_dir` into `scan_non_test_module_items` so file-level `#[path]` attributes resolve sibling modules first, and extend `BlockHeapScanner` to detect `OwnedByteArena::from_layout`, `.collect()`, `.join()`, `.resize()`, non-generic `.reserve()`, and container/string constructor paths.
2. **Eliminate Hot-Path Allocations & Annotate Cold-Path Allocators**: Remove post-init `scratch_states.resize` from `NetworkEpidemicModel::step_with_rng` in `domain_epidemiology`, rewrite `check_braess_wardrop_fixed_point` in `domain_economics` to evaluate Smith fixed points on stack arrays without heap allocations, and annotate newly discovered cold-path constructors/formatters/wrappers with canonical `alloc_ok` tags.
3. **Canonical `alloc_ok` Reasons & Ratcheted Debt Caps**: Restrict `#[verified(alloc_ok = "...")]` in `verified_engine_macros` to the six canonical reasons (`batch_alloc`, `constructor`, `convenience_wrapper`, `formatter`, `output_container`, `workspace_init`), normalize existing workspace strings, track `alloc_ok_prod_reasons` in `oxidize_traceability` (`AstVisitor`, `FileAstSummary`, and `collect_ast_file_alloc_ok_reasons`), and enforce `[verification_debt.alloc_ok_reasons]` and `[verification_debt.crate_alloc_ok_caps]` in `unified_verification` certificate and runner gates.
4. **Expand Batched Tier 5 Security Suites**: Add `tests/security_boundaries.rs` (with `VerifiedAllocator`, `VerifiedEngine::run_verified`, and `required-features = ["std"]` for `#![no_std]` compatibility) and `security_required = true` across `math_commons`, `engine_diffeq`, `engine_linalg`, `engine_opt`, `engine_spectral`, `math_diagnostics`, `math_memory`, `math_rng`, and `math_scalars` (raising `security_required` coverage to 20 crates), and pass `--all-features` in `security_gate::build_batched_security_test_args` so all `security_*` suites execute in one batched `cargo test` pass.

## Consequences

- All sibling `#[path]` modules and extended heap-allocation patterns are audited on every `batch-ast` pass with zero unannotated `#[verified]` allocations.
- Unknown `alloc_ok` strings fail at compile time in `verified_engine_macros`, and any net increase in per-reason or per-crate `alloc_ok` counts fails `check-certificate` and `verify-suite`.
- All 20 `security_required` crates execute their `tests/security_*.rs` boundary suites in a single batched `cargo test --all-features` invocation while preserving `#![no_std]` bare-metal checks via `required-features = ["std"]`.
- All `Certified` public signatures remain unchanged with zero breaking SemVer changes.
