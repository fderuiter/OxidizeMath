# CI Verification

Zero-AST internal CI verification library enforcing GitHub Actions workflow contracts, release tag SemVer/WiX parity, and supply-chain security gates for OxidizeMath.

## 1. Overview & Architecture

The `ci_verification` crate extracts the lightweight, zero-AST CI verification subsystems out of `apps/unified_verification` so workflow, release-tag, and supply-chain policy checks compile and test quickly without depending on `syn`, `quote`, `proc-macro2`, or `oxidize_traceability`.

### Module Structure

- **`config`**: Whitelist configuration schemas (`WorkflowLinterConfig`, `JobPermissionException`, `SecurityConfig`, `IgnoredAdvisoryEntry`) loaded from `verification_whitelist.toml` and shared with `unified_verification`.
- **`workflow_linter`**: Audits `.github/workflows` and `.github/actions` manifests for read-only permissions, event-scoped concurrency, job timeouts, 40-character commit SHA / local action pinning, safe `run` script expressions, line-count ceilings, Cargo cache hygiene, and structural modular CI workflow contracts via `serde-saphyr`.
- **`release_tag`**: Validates `[workspace.package].version` and `refs/tags/v*` / `RELEASE_TAG` parity, rejects `+build` metadata, maps `alpha.N`/`beta.N`/`rc.N` pre-release suffixes to Windows WiX numeric revisions, and emits `GITHUB_OUTPUT` metadata.
- **`security_gate` & `vulnerabilities`**: Audits `Cargo.lock` registry sources, crates.io SHA-256 checksums, duplicate crate family ceilings, SPDX license compatibility via `cargo metadata`, Tier 5 `tests/security_*.rs` suite discovery, and optional OSV advisory queries (`--features advisories`).

## 2. Developer Instructions

### Running Unit Tests

Run all workflow linter, structural CI contract, release-tag, and offline security gate tests without compiling AST verification modules:

```bash
cargo test -p ci_verification
cargo test -p ci_verification --features advisories
```

### Programmatic Usage

Validate a SemVer release version and its Windows WiX pre-release revision mapping directly through the library API:

```rust
let parsed = ci_verification::release_tag::parse_release_version("0.5.0-rc.1").unwrap();
assert_eq!((parsed.major, parsed.minor, parsed.patch), (0, 5, 0));
assert_eq!(parsed.prerelease.as_deref(), Some("rc.1"));
```

## 3. Ecosystem Integration

`apps/unified_verification` depends on `ci_verification` and delegates `lint-workflows`, `check-release-tag`, `check-security`, `check-vulnerabilities`, and `batch-static` Static Gate 4 directly to this crate while preserving all existing CLI subcommands and binary targets.
