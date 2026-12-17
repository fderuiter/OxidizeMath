# ADR: Split `domain_physics` into Classical, Quantum/Relativistic, and Medical Physics Crates

## Status

Accepted

- **Date**: 2026-12-16
- **Scope**: PR 12b (2 of 3) — Split `crates/03_domains/domain_physics` into `domain_physics`, `domain_quantum`, and `domain_medical_physics` while preserving `oxidizemath::physics` API & SemVer `0.5.0` compatibility

## Context

`crates/03_domains/domain_physics` previously housed 12 distinct physics subfields (`astrophysics`, `chaos`, `fluid_dynamics`, `optics`, `stat_mech`, `high_energy`, `nuclear`, `quantum`, `solid_state`, `standard_model`, `medical`, and `mri`) in a single monolithic Tier 3 crate. This created three structural issues:

1. **Coarse Compilation & Feature Boundaries**: Callers needing only classical continuum/astrophysical models or clinical medical physics (IMRT/MRI) had to compile the entire quantum, nuclear, solid-state, and general-relativity stack.
2. **Hidden Cross-Subfield Coupling**: Three internal cross-dependencies existed inside the monolith:
   - `stat_mech` imported `ElectronVolts`, `Kelvin`, `KB`, and `ELEMENTARY_CHARGE_C` from `solid_state`.
   - `astrophysics` (`accretion_disk`, `lensing`, `paczynski_wiita`) imported `SchwarzschildBlackHole` and `HighEnergyError` from `high_energy`.
   - `mri::proton::boltzmann_ratio` returned `StatMechError` from `stat_mech`.
3. **Verification Debt Aggregation**: All 12 subfields shared a single `verification_debt.toml` cap (`alloc_ok = 67`), obscuring per-domain debt accountability.

## Decision

1. **Split `domain_physics` into Three Focused Tier 3 Crates**:
   - `crates/03_domains/domain_physics`: Classical & continuum physics (`astrophysics`, `chaos`, `fluid_dynamics`, `optics`, `stat_mech`).
   - `crates/03_domains/domain_quantum`: Quantum, relativistic, nuclear, and condensed-matter physics (`high_energy`, `nuclear`, `quantum`, `solid_state`, `standard_model`).
   - `crates/03_domains/domain_medical_physics`: Clinical radiotherapy and MRI physics (`medical`, `mri`).
   - Strictly limit new workspace crates in this PR to `domain_quantum` and `domain_medical_physics`.

2. **Decouple Cross-Subfield Dependencies via Shared Primitives**:
   - Promote `#![no_std]` `ElectronVolts`, `Kelvin`, `KB`, and `ELEMENTARY_CHARGE_C` into `math_commons::{units, constants}`, with `domain_quantum::quantum::solid_state::types` re-exporting them for source compatibility.
   - Decouple `domain_physics::physics::astrophysics` from `high_energy::SchwarzschildBlackHole` by introducing explicit Schwarzschild-radius (`*_rs`) scalar helpers in `domain_physics` and keeping the `SchwarzschildBlackHole` convenience wrappers on `oxidizemath::physics::astrophysics` behind `#[cfg(all(feature = "physics", feature = "quantum"))]`.
   - Introduce `domain_medical_physics::error::MriError` for `mri::proton::boltzmann_ratio`, wrapped into `MedicalPhysicsError::Mri` and `oxidizemath::error::Error::Mri`.

3. **Preserve `oxidizemath::physics` API & SemVer `0.5.0` Compatibility**:
   - Add independent `quantum` and `medical_physics` Cargo features (included in `default`) with full feature-key parity across `oxidizemath`, `math_explorer`, `oxidize-cli`, `gui_framework`, `gui_workbench_physics`, `gui_workbench_pure_math`, `gui_workbench_ai`, and `math_explorer_gui`.
   - Re-export all three crates seamlessly under `oxidizemath::physics` (including an aggregated `oxidizemath::physics::error` module) so downstream callers retain `0.5.0` compatibility without breaking `Certified` APIs.
   - Keep `pure_math` dependencies in all three physics crates on `default-features = false` with explicit minimal subfield features.
   - Split `verification_debt.toml` `alloc_ok` caps cleanly across the three crates (`27 + 34 + 6 = 67`) and maintain per-crate `security_numerical_boundaries.rs` integration suites.

## Consequences

- **Positive**: Enables independent single-domain builds for `physics`, `quantum`, and `medical_physics` across bindings, CLI, and GUI; eliminates cross-domain coupling inside `03_domains`; improves verification debt granularity; preserves `0.5.0` SemVer lock and identical GUI layouts/tabs.
- **Follow-up (Out of Scope for PR 12b)**: Removing `nalgebra` / direct `rand` & `num-complex` edges from `03_domains` and `apps`, migrating `scientific_verification` off `nalgebra`, and tightening `FORBIDDEN_DOMAIN_AND_APP_DEPS` / `max_duplicate_crate_families` remain scoped to PR 12c (3 of 3).
