# ADR: Phased Metadata Cleanup, Dry-Run Packaging CI, and Tagged Git-Install Parity

## Status

Accepted

## Context

`README.md` and `crates/04_bindings/oxidizemath/README.md` advertised crates.io installation for `oxidizemath` even though no crate is published on crates.io and `.github/workflows/ci-release.yml` publishes only GitHub Releases. At the same time, workspace manifests omitted shared discovery metadata (`repository`, `homepage`, `documentation`, `keywords`, `categories`), per-crate `description` and `readme` fields, and `version` constraints alongside `path` on internal dependencies. Polyglot manifests also drifted (`crates/04_bindings/oxidize_wasm/package.json` remained at `0.4.0`, `crates/04_bindings/oxidize_py/pyproject.toml` omitted PyPI URLs/keywords/classifiers, and `bindings/r/oxidizemath/DESCRIPTION` omitted `URL` and `BugReports`).

## Decision

1. Populate shared `repository`, `homepage`, `documentation`, `keywords`, and `categories` in root `[workspace.package]` and inherit them (alongside explicit per-crate `description` and `readme = "README.md"`) across all 40 `release_role = "release"` crates and the transitive internal crates in the `oxidizemath` closure (`diagnostics`, `math_diagnostics`, `math_diagnostics_derive`, `oxidize_core`, `verified_engine`, `verified_engine_macros`, `workspace_manifest`, and `oxidize_traceability`), while keeping `release_role = "internal"` crates at `version = "0.1.0"`.
2. Add matching `version` constraints alongside `path` on all non-dev internal path dependencies for those crates, and mark desktop GUI crates (`apps/gui_framework`, `apps/gui_workbench_*`, `apps/math_explorer_gui`) and vendored `crates/04_bindings/egui_plot` with `publish = false`.
3. Align polyglot manifests (`package.json` to `0.5.0`, PyPI metadata in `pyproject.toml`, and `URL`/`BugReports` in `DESCRIPTION`).
4. Update `README.md` and `crates/04_bindings/oxidizemath/README.md` to document tagged Git installation (`git = "https://github.com/fderuiter/OxidizeMath.git", tag = "v0.5.0"`) and remove the broken crates.io badge until Phase 2 live registry publishing ships.
5. Extend `apps/unified_verification/src/profile/version_sync.rs` and `manifest_policy.rs` to validate tagged Git README snippets, polyglot manifest version parity, discovery metadata completeness, and non-dev path dependency versions.
6. Add strictly read-only dry-run packaging checks (`cargo package --no-verify`, `npm pack --dry-run`, `twine check`) to `.github/workflows/ci-preflight.yml`, `.github/workflows/ci-wasm.yml`, and `.github/workflows/bindings.yml` without adding write permissions or `verification_whitelist.toml` exceptions.

## Consequences

- Downstream Rust developers copying Quick Start snippets from `README.md` or `crates/04_bindings/oxidizemath/README.md` get working tagged Git dependencies immediately.
- Every pull request continuously verifies Cargo, npm, and Python packaging metadata and polyglot version parity without requiring live registry credentials or workflow write scopes.
- Live crates.io, npm, and PyPI publication remains deferred to Phase 2 once package namespaces and OIDC Trusted Publishing are configured.
