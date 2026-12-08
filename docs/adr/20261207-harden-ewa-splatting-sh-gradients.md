# ADR 20261207: Harden EWA Splatting with Spherical Harmonics and Backward Gradients

## Status

Accepted

## Context

An audit of `domain_ai::ai::gaussian_splatting` and GUI volumetric rasterizers identified numerical, contract, and feature gaps relative to [Kerbl et al. (2023)](../../papers/gaussian_splatting.tex) and [`docs/math_specs/domain_ai.md`](../math_specs/domain_ai.md):

1. **Projection & EWA Filtering**: `compute_jacobian` divided by `z` and `z^2` without guarding non-finite inputs, `z <= 1e-6`, or non-positive focal lengths; `project_scene_into` and `project_scene_lensed_into` clamped behind-camera splats to `0.25`, truncated capacity before depth sorting, added only `1e-4` diagonal covariance instead of `0.3` EWA low-pass variance, and inverted covariances without checking positive trace and determinant bounds.
2. **Alpha Clamping & RGBA Compositing**: `evaluate_gaussian_opacity` omitted `[0.0, 0.99]` clamping and invalid-input guards, `blend_gaussians` did not clamp transmittance or expose accumulated alpha, and GUI rasterizers fabricated pixel alpha via `r.max(g).max(b)`.
3. **Spherical Harmonics, Density Mutators & Analytical Gradients**: `gaussian_splatting` lacked degree-0 to degree-3 Spherical Harmonics evaluation/projection, `determine_density_action` returned `Keep` on `NaN`, `Scene` lacked adaptive `Clone`/`1.6x Split`/`Prune` mutators, and no analytical 2D-to-3D backward gradient kernels existed.

## Decision

1. **Hardened Projection & Pixel-Scaled EWA Filtering**:
   - Guard `compute_jacobian`, enforce `p_cam.z <= 0.2` near-plane culling, add `ewa_low_pass_covariance` (`0.3` variance scaled by viewport pixel spacing) and `invert_covariance_2d` (`det > 1e-12`, finite, positive trace), and maintain an in-place depth max-heap in `out_splats` at capacity in [`projection.rs`](../../crates/03_domains/domain_ai/src/ai/gaussian_splatting/projection.rs).
   - Expose `project_scene_with_pixel_spacing_into` and `project_scene_lensed_with_pixel_spacing_into` for normalized viewports while preserving existing `Gaussian3D`, `Scene`, and `project_scene_into` signatures.
2. **Bounded RGBA Blending & GUI Alignment**:
   - Clamp `evaluate_gaussian_opacity` to `[0.0, 0.99]`, add `blend_gaussians_rgba` with `[0.0, 1.0]` transmittance clamping, and delegate `blend_gaussians` in [`rendering.rs`](../../crates/03_domains/domain_ai/src/ai/gaussian_splatting/rendering.rs).
   - Update [`gaussian_splatting_scene.rs`](../../apps/math_explorer_gui/src/tabs/ai/gaussian_splatting_scene.rs) and [`volumetric_scene.rs`](../../apps/math_explorer_gui/src/volumetric_scene.rs) to cull perspective `dist - vz <= 0.2`, scale `0.3` EWA dilation by pixel size, and composite premultiplied RGBA via `blend_gaussians_rgba`.
3. **Spherical Harmonics, Density Control & Analytical Gradients**:
   - Add [`sh.rs`](../../crates/03_domains/domain_ai/src/ai/gaussian_splatting/sh.rs) with 16-band degree-0..3 `SphericalHarmonics` evaluation, analytical gradients, and `project_scene_sh_into`.
   - Harden `determine_density_action` to `Prune` on `NaN`/non-positive scale or opacity and add `Scene::apply_density_control` (`Clone`, `1.6x Split`, `Prune`) with `AIError` validation in [`optimization.rs`](../../crates/03_domains/domain_ai/src/ai/gaussian_splatting/optimization.rs).
   - Add [`backward.rs`](../../crates/03_domains/domain_ai/src/ai/gaussian_splatting/backward.rs) with zero-allocation `blend_gaussians_backward_into`, `blend_gaussians_backward`, and `project_splat_backward`, verified against central finite differences within `1e-6`.

## Consequences

- **Positive**: Enforces the `domain_ai` math specification, prevents behind-camera depth artifacts and `NaN` conics, preserves dark opaque splat alpha in GUI viewports, and enables end-to-end differentiable 3D Gaussian splatting with zero-allocation hot paths.
- **Neutral**: Additive public API additions in `domain_ai::ai::gaussian_splatting` (`Experimental` tier) are recorded in [`api_baseline.json`](../../apps/unified_verification/api_baseline).
