# ADR 20261207: 16x16 CPU Tile Binning and Recycled Texture Buffers for Gaussian Splatting

## Status

Accepted

## Context

`domain_ai::ai::gaussian_splatting::rendering` previously exposed only per-pixel `blend_gaussians` and `blend_gaussians_rgba`, causing `apps/oxidize-cli/examples/bench_gaussian.rs` and the GUI volumetric splat viewports (`GaussianSplattingTool` and `VolumetricFieldStudioTool`) to scan every 2D splat against every pixel ($O(W \cdot H \cdot N)$). In addition, `GaussianSplattingTool::refresh_projection_and_raster` recomputed `sync_density_counts` before checking its render cache, and both GUI viewports cloned their `pixel_buffer` vectors on every texture upload.

## Decision

1. **Single-Arena Tile Rasterizer Workspace (`domain_ai`)**:
   - Add `SPLAT_TILE_DIM` (`16`), `SplatRasterGrid`, and `OwnedByteArena`-backed `SplatRasterWorkspace` in [`raster_workspace.rs`](../../crates/03_domains/domain_ai/src/ai/gaussian_splatting/raster_workspace.rs) using `bytemuck::Pod` regions for packed conic records, CSR tile bins, and premultiplied `f64` RGBA outputs.
   - Add `#[verified_engine::verified]` `rasterize_gaussians_into` in [`rasterizer.rs`](../../crates/03_domains/domain_ai/src/ai/gaussian_splatting/rasterizer.rs) with tight `-16.0` conic bounding boxes, signed-step viewport culling, 16x16 CSR tile binning, Schur scanline recurrence, and `< 1e-4` early-ray termination while preserving `blend_gaussians` and `evaluate_gaussian_opacity` signatures.
2. **CLI Benchmark & GUI Viewport Integration**:
   - Wire `SplatRasterWorkspace` and `rasterize_gaussians_into` into [`bench_gaussian.rs`](../../apps/oxidize-cli/examples/bench_gaussian.rs), [`volumetric_scene.rs`](../../apps/math_explorer_gui/src/volumetric_scene.rs), [`volumetric_scene_lensing.rs`](../../apps/math_explorer_gui/src/volumetric_scene_lensing.rs), [`gaussian_splatting_scene.rs`](../../apps/math_explorer_gui/src/tabs/ai/gaussian_splatting_scene.rs), and [`gaussian_splatting_export.rs`](../../apps/math_explorer_gui/src/tabs/ai/gaussian_splatting_export.rs).
   - Remove redundant `sync_density_counts` calls prior to `cached_key` hits in [`gaussian_splatting.rs`](../../apps/math_explorer_gui/src/tabs/ai/gaussian_splatting.rs).
   - Recycle double-buffered `Arc<egui::ColorImage>` slots via `RecycledColorImagePair` (`Arc::make_mut` + `egui::ImageData::Color`) in [`gaussian_splatting.rs`](../../apps/math_explorer_gui/src/tabs/ai/gaussian_splatting.rs) and [`render.rs`](../../apps/math_explorer_gui/src/tabs/quantum/volumetric_studio/render.rs).

## Consequences

- **Positive**: Eliminates out-of-tile pair evaluations and per-frame texture buffer clones, keeps `rasterize_gaussians_into` allocation-free inside `VerifiedEngine::run_verified` for up to 768 lensed splats, and maintains `1e-7` numerical parity with `blend_gaussians`.
- **Neutral**: Additive public exports in `domain_ai::ai::gaussian_splatting` (`Experimental` tier) are recorded in [`api_baseline/domain_ai.json`](../../apps/unified_verification/api_baseline/domain_ai.json); GUI rasterization helpers are unified in [`volumetric_scene.rs`](../../apps/math_explorer_gui/src/volumetric_scene.rs) to stay within the `gui_tool` opt-out ceiling, and post-merge `main` CI regressions in [`vulnerabilities.rs`](../../apps/unified_verification/src/vulnerabilities.rs) (`wasm32` dead stub) and [`domain_analytics/Cargo.toml`](../../crates/03_domains/domain_analytics/Cargo.toml) (`license.workspace` / `serde` feature parity) are resolved.
