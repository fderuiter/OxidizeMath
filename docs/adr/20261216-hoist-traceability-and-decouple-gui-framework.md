# Hoist Traceability Registration and Decouple `gui_framework` from Domain Features

## Status

Accepted

## Context

`apps/gui_framework` was designed to be the shared, domain-agnostic GUI runtime crate beneath the
six `apps/gui_workbench_*` crates and `apps/math_explorer_gui`. However, `gui_framework` still
re-exported all 14 `oxidizemath/*` domain features (plus `pure_math`), emitted
`OXIDIZE_GUI_ENABLED_FEATURES` from its own `build.rs`, hosted 11 domain-specific audio
sonification mapping modules, gated generic UI helpers and starter packs on domain features, and
imported domain crates directly in `async_sim/web_worker.rs` and `volumetric_scene*.rs`.

Because every `gui_workbench_*` crate and `math_explorer_gui` forwarded domain features down into
`gui_framework`, changing any domain feature or adding a domain module forced `gui_framework` to
recompile and blurred the tier boundary between the shared framework and domain workbenches.

## Decision

1. **Hoist traceability enabled-feature registration**: Remove `OXIDIZE_GUI_ENABLED_FEATURES`
   emission from `apps/gui_framework/build.rs`. Extend `TraceabilityManifestProvider` in
   `apps/gui_framework/src/tabs/traceability/web_snapshot.rs` with `enabled_features_csv` (plus
   `OnceLock` registration) populated by `apps/math_explorer_gui/src/lib.rs`, and read it from
   `apps/gui_framework/src/tabs/traceability/scanner.rs`.
2. **Relocate domain sonification mappings**: Move all 11 domain sonification modules and their
   unit tests out of `apps/gui_framework/src/audio/mappings/` into `audio_mappings/` inside their
   owning workbenches (`gui_workbench_pure_math`, `gui_workbench_biology`, `gui_workbench_physics`,
   and `gui_workbench_ai`), leaving shared `SonificationFrame` and Web Audio primitives in
   `gui_framework::audio`.
3. **Remove domain feature gates from generic UI helpers and relocate starter packs**: Remove
   domain `#[cfg(feature = "...")]` gates from `reflective_ui`, `framework`, `webgpu`, and
   `test_alloc`, and move domain-coupled starter packs from `gui_framework::starter_gallery` into
   `starter_packs.rs` inside their owning workbenches via `inventory::submit!`.
4. **Decouple `web_worker` and `volumetric_scene`**: Inject the 3D Schnakenberg volumetric stepper
   into `VolumetricWorkerBridge` via `VolumetricStepProvider` (`inventory` + explicit constructor),
   registered by `gui_workbench_physics`. Keep only domain-agnostic volumetric primitives in
   `apps/gui_framework/src/volumetric_scene.rs`, moving `lensing`, `presets`, and `accretion_preset`
   to `gui_workbench_ai::volumetric_scene` (re-exported by `math_explorer_gui`) and a thin splat
   workspace adapter to `gui_workbench_physics`.
5. **Strip domain features from `gui_framework/Cargo.toml`**: Remove all 14 `oxidizemath/*` domain
   features and `pure_math` from `apps/gui_framework/Cargo.toml`, and remove all corresponding
   `gui_framework/<domain>` forwards from `apps/gui_workbench_*/Cargo.toml` and
   `apps/math_explorer_gui/Cargo.toml`.

## Consequences

- `gui_framework` now compiles once with zero domain features (`default = []`, `test-support`),
  eliminating feature-driven recompilation across single-domain and full-feature builds.
- Single-domain feature isolation (`check-dag`) and all public `math_explorer_gui::tabs` and
  `math_explorer_gui::volumetric_scene` re-exports remain intact.
- Native and WASM traceability snapshots (`embedded_traceability_report()`) continue to report
  compiled features from `math_explorer_gui`.
