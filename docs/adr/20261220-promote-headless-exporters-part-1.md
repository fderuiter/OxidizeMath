# ADR: Promote Headless Exporters, Shader Emitters, Audio Synthesis, and Geometry/IO Utilities (Part 1 of 2)

## Status
Accepted (2026-12-20)

## Context
Headless export capabilities, code artifact validation, WebGPU compute WGSL kernels, deterministic stereo PCM/WAV synthesis, AST fragment/compute shader emitters, watertight manifold mesh builders, point-cloud/Markov IO parsers, and volumetric WGSL/mesh utilities previously lived inside GUI crates (`apps/gui_framework`, `apps/gui_workbench_pure_math`, `apps/gui_workbench_applied`, `apps/gui_workbench_physics`). Because those crates depend on `eframe`/`egui`/`rfd`/`web-sys`, headless library consumers, CLI tools, and cross-language bindings could not reuse these deterministic kernels without pulling in UI dependencies.

This ADR covers **Part 1 of 2** of the promotion effort (core exporters, AST shader emitters, `pure_math` geometry/IO, `domain_physics` volumetric WGSL/mesh utilities, `oxidizemath` facade re-exports, and GUI thin `pub use` shims). **Part 2 of 2** will promote the 9 empirical CSV/JSON calibrators across domain crates and wire `oxidize-cli`, `oxidize_wasm`, `oxidize_py`, and `oxidize_ffi`.

## Decision
1. **`crates/01_pure/oxidize_core`**:
   - Promote `ExportCapabilities`, `ShaderExportFormat`, `ShaderDialect`, `DEFAULT_AUDIO_DISABLED_REASON`, `CodeArtifact`, and `CodeArtifactError` into `oxidize_core::export`.
   - Promote `PULSE_COMPUTE_WGSL`, `EXTRACT_DOWNSAMPLE_WGSL`, `WebGpuDispatcherState`, `WebGpuDispatchSpec`, `GpuPulseSpec`, `GpuExtractSpec`, `WebGpuTuringStepSpec`, `WebGpuQuantumStepSpec`, `WebGpuFormulaStepSpec`, and `compute_workgroup_counts` into `oxidize_core::webgpu`.
   - Promote `OfflinePcmSynthesizer`, `encode_wav_stereo_pcm16`, `synthesize_wav_16bit`, `synthesize_frames_to_wav`, `write_wav_header`, `SonificationFrame`, `AcousticSettings`, `AudioError`, `MuteReason`, and `PresetHarmonicBank` into `oxidize_core::audio`, using a self-contained periodic trapezoidal Fourier integrator so `oxidize_core` retains zero upward dependencies.
   - Add an optional `serde = ["dep:serde"]` feature to `oxidize_core` while keeping zero `serde_json`, `eframe`, `egui`, `rfd`, `arboard`, or `web-sys` runtime dependencies.
2. **`crates/01_pure/math_commons/src/ast/`**:
   - Promote `shader_params` (`bind_complex_shader_params`, `validate_complex_shader_vars`), `shader_foundry` (`ShaderUniformDefaults`, `emit_domain_coloring_shader`, `emit_fractal_shader`, gated behind `#[cfg(feature = "std")]` due to `math_kernel::colormap`), and `shader_foundry_compute` (`emit_pde_stencil_compute_wgsl`, `emit_quantum_wave_compute_wgsl`, `emit_ode_rollout_compute_wgsl`, `emit_monte_carlo_compute_wgsl`, compatible with `no_std + alloc`).
3. **`crates/01_pure/pure_math`**:
   - Promote watertight parametric mesh builders (`differential_geometry::mesh_export`), discretized manifold builders (`differential_geometry::manifold_mesh`), buckled morphogenesis mesh builders (`differential_geometry::buckled_export`), bounded TDA point-cloud CSV/TSV/JSON import & interval export (`statistics::tda::io`), and bounded Markov CSV/JSON observation/matrix parsers (`statistics::markov::io`) with typed `thiserror` errors and zero `serde_json` runtime dependency.
4. **`crates/03_domains/domain_physics`**:
   - Add `engine_symbolic` (Tier 2) to `domain_physics` (preserving the strict DAG with zero peer `domain_* -> domain_*` edges) and promote `physics::volumetric::{wgsl, mesh_ops}` (`build_volumetric_compute_wgsl`, `build_volumetric_fragment_wgsl`, `emit_*_3d_compute_wgsl`, `append_mesh_component`, `append_colored_mesh_component`, `scale_volumetric_mesh_mm`, `count_radial_nodes_1d`).
5. **`crates/04_bindings/oxidizemath`**:
   - Re-export `oxidize_core::{audio, webgpu}` under `#[cfg(feature = "std")]` and forward `oxidize_core?/serde` under `serde`, preserving `#![no_std]`-by-default (`default = []`).
6. **GUI Crates**:
   - Replace promoted definitions in `gui_framework`, `gui_workbench_pure_math`, `gui_workbench_applied`, and `gui_workbench_physics` with thin `pub use` / delegating shims while keeping UI widgets, dialogs, clipboard integration, and `web-sys` audio backends in the GUI layer.

## Consequences
- All promoted exporters, shader emitters, audio synthesizers, mesh builders, and parsers are now reusable from headless Rust libraries, `wasm32-unknown-unknown`, and (in Part 2) `oxidize-cli` and language bindings without pulling in GUI dependencies.
- Strict workspace DAG invariants, `no_std`-by-default facade compatibility, `<= 500` lines/file limits, and typed error contracts are preserved.
