# 20261207 — Promote GUI Solvers into Verified Crates and Enforce Strict UI Opt-Out Gates

## Status

Accepted

## Context

A workspace-wide audit of `apps/math_explorer_gui/src/` revealed two systemic verification gaps:

1. **Duplicate & Unverified Solvers in `math_explorer_gui`**: Standalone numerical implementations—including a 48-point Bessel quadrature and `J_n` zero table (Chladni wave tank), spectral peak detection (radar gating), hand-rolled Hodgkin-Huxley RK4 stepping, 3D `f32` Schnakenberg reaction-diffusion, 2x2 eigenvalue and bisection helpers, compiled fractal iteration, sensitivity perturbation and elasticity math, Monte Carlo SNIS benchmarks, binomial bankroll growth, 4-beam IMRT inverse planning and 4D respiratory accumulation, synthetic cortical MRI/Potts MRF/cohort GLM evaluation, and volumetric splat/relativistic accretion disk kernels—lived directly in the GUI binary crate rather than in verified Tier 1–3 library crates.
2. **Permissive UI Opt-Out Gates**:
   - `apps/unified_verification/src/policy_audit/gui_opt_out.rs` permitted `opt_out = "gui_tool"` on any file importing internal `GUI_FRAMEWORK_MODULES` (`crate::camera`, `crate::framework`, `crate::presets`, `crate::volumetric_scene`, etc.) even without any direct UI crate (`egui`, `eframe`, `egui_plot`, `web_sys`, `wasm_bindgen`) or tab trait (`ExplorerTab`, `TabDescriptor`, `InteractiveTool`) reference.
   - `apps/math_explorer_gui/Cargo.toml` restricted traceability scanning via `traceability_subdir = "src/tabs"`, and unannotated production files with `[cite:...]` comments bypassed both `policy_audit` and `oxidize_traceability`.

## Decision

1. **Promote All Standalone Solvers into Verified Tier 1–3 Crates (Additive APIs Only)**:
   - **`math_commons` (Tier 1, `#![no_std]`)**: Added `poi::count_prominent_peaks` (`alloc`) and `geometry::{covariance_ellipse_ring_points, splat_grid_steps}`; re-exported `geometry` through `oxidizemath`/`math_explorer`.
   - **`pure_math` (Tier 1, `Certified`)**: Extended `bessel_jn_zero` internally for $n \in \{5, 6\}, m \in \{0..=5\}$ (preserving the `0.5.0` `BESSEL_JN_ZEROS` signature) and added `statistics::monte_carlo::benchmarks` (`MonteCarloBenchmarkKind`, `evaluate_benchmark_iid`, `evaluate_benchmark_control`, `evaluate_benchmark_snis`).
   - **`engine_spectral` (Tier 2)**: Added zero-allocation `FastFourierTransform::forward_in_place`.
   - **`engine_opt` (Tier 2, `#![no_std]`)**: Added `sensitivity` (`PerturbationEstimate`, `canonical_f64_bits`, `perturbation_delta`, `central_difference_estimate`, `max_params_for_eval_cost`, `scale_steps_for_budget`).
   - **`domain_biology` (Tier 3)**: Added `biology::morphogenesis::schnakenberg_3d` (`VolumetricStepJob`, `step_schnakenberg_3d_f32`).
   - **`domain_finance` (Tier 3)**: Added `finance::kelly::homogeneous_slate_growth_rate` backed by `pure_math::special_functions::gamma_beta::ln_gamma`.
   - **`domain_physics` (Tier 3)**: Added `physics::chaos::compiled_fractal` (`CompiledFractalKernel`, `MAX_FRACTAL_PARAMS`), `physics::medical::imrt_plan` (4-beam dose evaluation, summary metrics, zero-alloc weight hint, bilinear sampling, 4D tissue-shift stepping; re-exported via `oxidizemath::physics::medical::imrt_plan`), and `physics::astrophysics::accretion_disk` (`ACCRETION_WORLD_RS`, `AccretionSplatSpec`, `build_relativistic_accretion_disk_specs`, `compute_splat_beaming_weight`).
   - **`domain_medicine` (Tier 3)**: Added `medicine::freesurfer::cohort_glm` (synthetic T1 MRI volume, Potts MRF gray-matter posterior sampling, and 8-subject cohort GLM contrast evaluation).
   - **`domain_ai` (Tier 3)**: Added `ai::gaussian_splatting::volumetric` (`VolumeCutFilter`, `VoxelGridView`, `VolumetricExtractParams`, `rotation_from_normal`, `map_volumetric_splat_color`, `extract_voxel_splats_into`) with zero peer Tier 3 dependencies.
   - Rewired all corresponding `math_explorer_gui` modules to delegate to these verified Tier 1–4 APIs (and existing `RungeKutta4`, `CompanionMatrix`, `eigen::try_matrix_eigenvalues`, and `Bisection`), keeping visual layouts and widgets unchanged.
2. **Close Both UI Opt-Out Loopholes & Scan All of `math_explorer_gui/src/`**:
   - Removed `GUI_FRAMEWORK_MODULES` from `apps/unified_verification/src/policy_audit/gui_opt_out.rs`; `opt_out = "gui_tool"` now requires direct imports of `UI_CRATE_ROOTS` or `crate::tabs::{ExplorerTab, TabDescriptor}` / `crate::framework::InteractiveTool`.
   - Failed closed on unannotated non-test production files inside `apps/math_explorer_gui/src/` in both `policy_audit/gui_opt_out.rs` and `oxidize_traceability/src/traceability/analysis.rs` (preventing `[cite:...]` comments alone from suppressing unverified modules in `math_explorer_gui/src/`).
   - Removed `traceability_subdir = "src/tabs"` from `apps/math_explorer_gui/Cargo.toml`.
   - Ratcheted `[verification_debt]` in `verification_whitelist.toml` down to exact post-migration counts: `"gui_tool"` from `10534` to `9687`, `"math_explorer_gui"` from `10601` to `9782`, and `"infrastructure"` unchanged at `47`.
   - Regenerated `apps/unified_verification/api_baseline/*.json` shards for all additive public APIs.

## Consequences

- Strict 5-tier DAG invariants (`04_bindings -> 03_domains -> 02_engines -> 01_pure -> 00_foundation`) and isolated single-domain feature closures remain intact with zero peer `domain_* -> domain_*` edges.
- All `0.5.0` `Certified` crate APIs (`pure_math`, `math_commons`, `domain_epidemiology`) remain strictly SemVer-compatible (additive only).
- Future headless mathematical code placed in `apps/math_explorer_gui/src/` is statically rejected at AST verification time regardless of internal framework imports or `[cite:...]` tags.
