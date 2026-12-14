# ADR 20261214: Align All Workspace Crates to AGPL-3.0-or-later and Enforce CI License Compatibility

## Status

Accepted (supersedes the permissive crate license exception in [ADR 20261207](20261207-align-manifest-features-and-harden-security-gates.md))

## Context

[ADR 20261207](20261207-align-manifest-features-and-harden-security-gates.md) centralized `[workspace.package].license = "AGPL-3.0-or-later"` in root [Cargo.toml](../../Cargo.toml) while retaining an explicit `license = "MIT OR Apache-2.0"` exception on six first-party crates (`math_memory`, `engine_linalg`, `engine_opt`, `engine_prob`, `engine_spectral`, and `engine_symbolic`) and on vendored `crates/04_bindings/egui_plot`.

Subsequent compliance auditing revealed three contradictions:

1. **Incompatible Permissive-to-Copyleft Dependency Edges**: Those seven crates declared `MIT OR Apache-2.0` while depending directly on `AGPL-3.0-or-later` workspace crates (for example `math_memory` depends on `math_diagnostics`, `engine_opt` depends on `engine_pde`, `math_diagnostics`, `math_scalars`, `scientific_metadata`, and `verified_engine`, and vendored `egui_plot` links `math_commons` and `engine_opt`).
2. **Missing License Files and Broken `package.include` Paths**: The repository ships only root [LICENSE](../../LICENSE) (`AGPL-3.0-or-later`) and documents only `AGPL-3.0-or-later` in [README.md](../../README.md), while `crates/04_bindings/egui_plot/Cargo.toml` referenced nonexistent `../../../LICENSE-APACHE` and `../../../LICENSE-MIT` paths in `package.include`.
3. **Unchecked Dependency Compatibility and License Text Presence in CI**: `check_metadata_licenses_json` in `apps/unified_verification/src/vulnerabilities/lockfile.rs` validated each package's SPDX expression in isolation without inspecting `resolve.nodes` dependency edges, and `check_member_license` in `apps/unified_verification/src/profile/manifest_policy.rs` verified only field presence without checking license files on disk.

## Decision

1. **Uniform Workspace License Inheritance**:
   - Replace explicit `license = "MIT OR Apache-2.0"` with `license.workspace = true` (`AGPL-3.0-or-later`) in all six first-party crates (`math_memory`, `engine_linalg`, `engine_opt`, `engine_prob`, `engine_spectral`, and `engine_symbolic`) so all 55 workspace crates consistently inherit `[workspace.package].license`.
2. **Vendored `egui_plot` Attribution Preservation**:
   - Update `crates/04_bindings/egui_plot/Cargo.toml` to inherit `license.workspace = true` for the combined derivative work while keeping `publish = false` and retaining all upstream author/copyright metadata.
   - Ship local upstream `LICENSE-MIT` and `LICENSE-APACHE` attribution files inside `crates/04_bindings/egui_plot/`, point `package.include` to those local paths, and document the upstream attribution notice in [README.md](../../README.md).
3. **CI Dependency-Edge License Compatibility Gate (`check-security`)**:
   - Extend `check_metadata_licenses_json` in `apps/unified_verification/src/vulnerabilities/lockfile.rs` to traverse `resolve.nodes` and fail closed on any normal or build dependency edge from a crate offering a permissive license to a crate requiring strong copyleft (`AGPL-*` or `GPL-*`), while keeping `dev-dependencies` exempt and leaving `allowed_licenses` in [verification_whitelist.toml](../../verification_whitelist.toml) unchanged for external crates.io dependencies.
4. **CI On-Disk License File Verification (`check-profiles`)**:
   - Extend `check_member_license` in `apps/unified_verification/src/profile/manifest_policy.rs` (backed by `apps/unified_verification/src/profile/license_files.rs`) to verify that every license path listed in `package.include` (and `package.license-file`, when set) exists on disk and that declared SPDX licenses have matching license text files in the crate directory or workspace root.

## Consequences

- **Positive**: Every workspace crate reports `AGPL-3.0-or-later` consistently with root [LICENSE](../../LICENSE) and [README.md](../../README.md), vendored `egui_plot` preserves upstream `MIT OR Apache-2.0` attribution with valid `package.include` paths, and CI blocks future permissive-to-copyleft metadata contradictions or missing license files.
- **Trade-offs**: Contributors introducing any new workspace crate must inherit `license.workspace = true` (or ship matching license text files and avoid normal/build dependencies on `AGPL-*`/`GPL-*` crates).
