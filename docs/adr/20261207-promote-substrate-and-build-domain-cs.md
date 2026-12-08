# Promote Shared Geometry, Spectral, and Queueing Substrates and Build `domain_cs`

## Status

Accepted (2026-12-07)

## Context

OxidizeMath lacked a dedicated Computer Science domain crate for 3D computational geometry, multi-view computer vision, digital signal processing, sublinear streaming sketches, and distributed systems / queueing networks. Meanwhile, `isosurface` (Marching Cubes volumetric extraction) lived inside `domain_applied`, forcing `math_explorer_gui`'s `VolumetricFieldStudioTool` to depend on `applied`, and reusable spatial (`FlatBvh`), windowed spectral (`Hamming`, `BlackmanHarris`, `Kaiser`, slice-backed `forward_into`/`inverse_into`), and queueing (`ErlangBTrunk`, `Mg1Queue`) primitives were needed at Tier 1/2 to keep `domain_cs` completely free of peer `domain_*` edges and direct `nalgebra` dependencies.

## Decision

1. **Promote Tier 1 & Tier 2 Substrates**:
   - Added iterative SAH `FlatBvh` over `OwnedByteArena` SoA regions to `crates/01_pure/oxidize_core/src/mesh/`.
   - Extended `crates/02_engines/engine_spectral` with `Hamming`, `HammingPeriodic`, `BlackmanHarris`, `BlackmanHarrisPeriodic`, `KaiserBetaMilli`, and slice-backed `FastFourierTransform::{with_capacity, ensure_capacity, forward_into, inverse_into}`.
   - Added overflow-safe `ErlangBTrunk` and Pollaczek-Khinchine `Mg1Queue` strictly additively to `crates/01_pure/pure_math` (`Certified` `0.5.0`).
2. **Create Tier 3 `crates/03_domains/domain_cs`**:
   - Relocated `isosurface` from `domain_applied` to `domain_cs::cs::geometry::isosurface` with a backward-compatible `#[cfg(feature = "cs")]` re-export under `oxidizemath::applied::isosurface`.
   - Implemented `cs::vision`, `cs::dsp`, `cs::streaming`, and `cs::systems` using `engine_linalg`, `engine_spectral`, `oxidize_core`, `math_memory`, `math_rng`, and `pure_math` exclusively (zero peer `domain_*` edges, zero direct `nalgebra`).
3. **Wire Feature `cs` & Governance**:
   - Exposed feature `cs` across `oxidizemath`, `math_explorer`, `markdown_tests`, `math_explorer_gui` (replacing `applied` with `cs` on `volumetric_scene` and `volumetric_studio`), and `oxidize-cli` (`isosurface_torus`, `profile_isosurface`).
   - Registered `domain_cs` in `oxidize_traceability`, `unified_verification`, `xtask`, `traceability.toml`, `verification_whitelist.toml`, and `docs/math_specs/domain_cs.md`.

## Consequences

- `domain_cs` compiles cleanly on native and `wasm32-unknown-unknown` targets, satisfies the DAG tier gate with zero peer domain dependencies, and proves zero heap allocations in hot loops via `VerifiedEngine::run_verified`.
- `math_explorer_gui`'s `VolumetricFieldStudioTool` compiles with `cs` without requiring `applied`.
- Downstream callers using `oxidizemath::applied::isosurface` continue to work when feature `cs` is enabled, while new callers import `oxidizemath::cs::geometry::isosurface`.
