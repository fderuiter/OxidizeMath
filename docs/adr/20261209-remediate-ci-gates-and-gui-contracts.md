# ADR: Remediate Workspace Verification Gates and GUI Error Contracts

## Status

Accepted

## Context

Following the extraction of `gui_framework`, the six `gui_workbench_*` crates, and the pure `unified_verification` library in PR #2038 (`a99aaf74`), 16 of 26 workspace quality gates failed on `main`: formatting drift, host and WASM Clippy violations in `unified_verification` and `oxidize-cli`, `engine_prob` and `domain_finance` `#![no_std]`/clone/density/traceability regressions, missing README sections, doctest floors, API baseline shards, rustdoc warnings, maturity mismatches, 185 untyped `Result<_, String>` signatures, 14 uncompanioned panicking public functions, WASM path coverage below the 70.00% floor, missing ADR `## Status` headings, and 23 broken post-extraction architecture links.

## Decision

1. Restore workspace formatting (`cargo fmt --all`), refactor oversized functions and files across `unified_verification`, `xtask`, `oxidize_traceability`, `domain_biology`, and the extracted GUI crates to satisfy <= 500 line and <= 60 line limits, and guard host-only digest verification behind `#[cfg(not(target_arch = "wasm32"))]`.
2. Bring `engine_prob` and `domain_finance` back into full `#![no_std]`, clone-detector, rustdoc, assertion-density (>= 0.40), and Verified traceability compliance without weakening any thresholds in `verification_whitelist.toml`.
3. Introduce `gui_framework::GuiError` (re-exported across all six `gui_workbench_*` crates and `math_explorer_gui`) to replace all 185 `Result<_, String>` public signatures and add fallible `try_*` companions (or panic-free implementations) for all 14 panicking public functions.
4. Restore crate documentation, executable `src/` doctest floors, API baseline shards, maturity alignment (`OdeSolverTool`, `KnotBraidStudioTool`), WASM path coverage (>= 70.00%), ADR `## Status` headings, and post-extraction architecture links.
5. Enforce a serialized GitHub merge queue on `main` requiring `pre-flight`, `build-native` (`Linux Native`), and `build-wasm` using the existing `merge_group` trigger in `.github/workflows/ci.yml`.

## Consequences

- All static verification gates, documentation gates, rustdoc checks, and certificate invariants pass without lowering any quality floors.
- Future pull requests touching core crates, `Cargo.toml`, or API baselines remain subject to ADR governance and merge-queue serialization.
