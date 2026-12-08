//! Host and headless Chromium (`wasm32`) tests for [`super::WebGpuVolumetricRunner`] and
//! [`super::super::compute_wgsl`].

use super::webgpu_buffers::{
    build_extract_spec, map_nearest_index_wgsl, simulate_wgsl_extract_into,
};
use super::webgpu_dispatch::{interleave_uv_into, step_and_origin};
use super::*;
use crate::framework::recovery::FiniteStateGuard;
use crate::framework::InteractiveTool;
use crate::framework::ToolChallengeHost as _;
use crate::framework::ToolExporter as _;
use crate::framework::ToolPersistence as _;
use crate::tabs::quantum::volumetric_studio::compute_wgsl::{
    build_volumetric_compute_wgsl, build_volumetric_fragment_wgsl,
};
use crate::tabs::quantum::volumetric_studio::presets::PRESET_3D_TURING_GYROID_JSON;
use crate::tabs::quantum::volumetric_studio::state::STUDIO_VIEWPORT_EXTENT;
use crate::tabs::quantum::volumetric_studio::VolumetricFieldStudioTool;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

#[test]
fn test_webgpu_compute_128_cubed_allocates_two_million_voxels_and_extracts_meshes() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.config.grid_resolution = 128;
    assert!(tool.config.validate().is_ok());
    tool.refresh_zero_alloc();
    assert_eq!(tool.active_voxel_dimension(), 128);
    let obs = tool.observables();
    assert!(obs.contains(&("grid_resolution", 128.0)));
    let hi = tool
        .webgpu_runner
        .high_res_grid
        .as_ref()
        .expect("128^3 high_res_grid allocated");
    assert_eq!(hi.data().len(), 128 * 128 * 128);
    assert!(hi.data().iter().all(|v| v.is_finite()));
    assert!(!tool.engine.pos_mesh.vertices.is_empty());

    // Switching back to CpuZeroAlloc must clamp grid_resolution back to <= 48.
    tool.config.compute_backend = ComputeBackend::CpuZeroAlloc;
    tool.config.clamp_in_place();
    assert_eq!(tool.config.grid_resolution, 48);
    assert!(tool.config.validate().is_ok());
}

#[test]
fn test_compute_and_fragment_wgsl_emission_across_all_four_volumetric_modes() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.import_preset_json(PRESET_3D_TURING_GYROID_JSON)
        .expect("legacy preset without compute_backend loads cleanly");
    assert_eq!(tool.config.compute_backend, ComputeBackend::CpuZeroAlloc);

    for mode in [
        FieldSourceMode::QuantumSuperposition,
        FieldSourceMode::TuringMorphogenesis,
        FieldSourceMode::CustomImplicit,
        FieldSourceMode::CustomImplicitAst,
    ] {
        tool.config.source = mode;
        let compute_wgsl = build_volumetric_compute_wgsl(&tool.config)
            .unwrap_or_else(|e| panic!("compute wgsl failed for {mode:?}: {e}"));
        assert!(
            compute_wgsl.contains("@compute @workgroup_size(4, 4, 4)")
                && compute_wgsl
                    .contains("fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>)")
                && compute_wgsl.contains("@group(0) @binding(0)"),
            "missing @compute contract in {mode:?}: {compute_wgsl}"
        );
        let via_trait = tool.export_compute_shader_wgsl().expect("trait hook");
        assert_eq!(via_trait, compute_wgsl);

        let frag_wgsl = build_volumetric_fragment_wgsl(&tool.config).expect("fragment wgsl");
        assert!(frag_wgsl.contains("@fragment") && frag_wgsl.contains("fn fs_main("));
    }
}

#[test]
fn test_missing_navigator_gpu_clamps_to_48_cubed_cpu_and_keeps_wgsl_export_enabled() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.webgpu_runner.adapter_status = WebGpuAdapterStatus::BrowserWorkerFallback;
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.grid_resolution = 128;
    assert!(tool
        .webgpu_runner
        .enforce_navigator_gpu_fallback(&mut tool.config));
    assert_eq!(tool.config.compute_backend, ComputeBackend::CpuZeroAlloc);
    assert_eq!(tool.config.grid_resolution, 48);
    assert!(tool.export_capabilities().compute_shader);
    let wgsl = tool
        .export_compute_shader_wgsl()
        .expect("wgsl still exports");
    assert!(wgsl.contains("@compute @workgroup_size(4, 4, 4)"));
}

#[test]
fn test_webgpu_uniform_packing_and_interleaved_uv_staging_roundtrip() {
    use super::webgpu_dispatch::{
        deinterleave_uv_into, interleave_uv_into, pack_orbital_uniform_bytes,
        pack_turing_uniform_bytes, pack_volume_ast_uniform_bytes,
    };
    let cfg = VolumetricStudioConfig {
        compute_backend: ComputeBackend::WebGpuCompute,
        grid_resolution: 128,
        ..Default::default()
    };
    let turing_u = pack_turing_uniform_bytes(128, &cfg);
    assert_eq!(u32::from_le_bytes(turing_u[0..4].try_into().unwrap()), 128);
    assert_eq!(turing_u.len(), 32);
    let orbital_u = pack_orbital_uniform_bytes(96, 1.25, &cfg);
    assert_eq!(u32::from_le_bytes(orbital_u[0..4].try_into().unwrap()), 96);
    assert_eq!(orbital_u.len(), 32);
    let ast_u = pack_volume_ast_uniform_bytes(64);
    assert_eq!(u32::from_le_bytes(ast_u[0..4].try_into().unwrap()), 64);
    assert_eq!(ast_u.len(), 48);

    let u_in = [0.25_f32, 0.5, 0.75, 1.0];
    let v_in = [2.0_f32, 3.0, 4.0, 5.0];
    let mut staged = [0.0_f32; 8];
    interleave_uv_into(&u_in, &v_in, &mut staged);
    assert_eq!(staged, [0.25, 2.0, 0.5, 3.0, 0.75, 4.0, 1.0, 5.0]);
    let mut u_out = [0.0_f32; 4];
    let mut v_out = [0.0_f32; 4];
    deinterleave_uv_into(&staged, &mut u_out, &mut v_out);
    assert_eq!(u_out, u_in);
    assert_eq!(v_out, v_in);
}

#[test]
fn test_seed_revision_and_quantum_basis_key_caching_lifecycle() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.config.grid_resolution = 64;
    assert_eq!(tool.webgpu_runner.seed_revision(), 0);

    tool.refresh_zero_alloc();
    let r_seed = tool.webgpu_runner.seed_revision();
    assert_eq!(r_seed, 1);
    tool.step_zero_alloc();
    assert_eq!(tool.webgpu_runner.seed_revision(), r_seed);

    tool.webgpu_runner.reset();
    assert_eq!(tool.webgpu_runner.seed_revision(), 2);
    tool.refresh_zero_alloc();
    assert_eq!(tool.webgpu_runner.seed_revision(), 2);

    tool.config.grid_resolution = 80;
    tool.refresh_zero_alloc();
    assert_eq!(tool.webgpu_runner.seed_revision(), 3);

    tool.config.source = FieldSourceMode::QuantumSuperposition;
    tool.refresh_zero_alloc();
    assert_eq!(tool.webgpu_runner.seed_revision(), 4);
    let q_key = tool.webgpu_runner.cached_quantum_basis_key();
    assert_ne!(q_key, 0);
    tool.step_zero_alloc();
    assert_eq!(tool.webgpu_runner.cached_quantum_basis_key(), q_key);
}

#[test]
fn test_wgsl_nearest_neighbor_rounding_and_four_mode_128_to_48_parity() {
    for s_dim in [16usize, 28, 43, 48, 64, 96, 128] {
        for d_dim in [16usize, 19, 20, 29, 36, 48] {
            let ratio = ((s_dim - 1) as f64) / ((d_dim - 1) as f64);
            for coord in 0..d_dim {
                let cpu = (((coord as f64) * ratio).round() as usize).min(s_dim - 1);
                let gpu = map_nearest_index_wgsl(coord as u32, s_dim as u32, d_dim as u32) as usize;
                assert_eq!(gpu, cpu, "mismatch at s={s_dim}, d={d_dim}, c={coord}");
            }
        }
    }
    assert_turing_and_quantum_128_to_48_parity();
    assert_implicit_and_ast_128_to_48_parity();
}

fn assert_turing_and_quantum_128_to_48_parity() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.grid_resolution = 128;

    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.refresh_zero_alloc();
    let total = 128 * 128 * 128;
    let mut uv = vec![0.0_f32; total * 2];
    interleave_uv_into(
        &tool.webgpu_runner.u_buf,
        &tool.webgpu_runner.v_buf,
        &mut uv,
    );
    let mut gpu_ext = vec![0.0_f32; 48 * 48 * 48];
    let t_spec = build_extract_spec(FieldSourceMode::TuringMorphogenesis, 128, 48, &tool.config);
    simulate_wgsl_extract_into(&uv, t_spec, &mut gpu_ext);
    assert_max_abs_diff_below(&gpu_ext, tool.engine.voxel_grid.data(), 1e-5, "Turing");

    tool.config.source = FieldSourceMode::QuantumSuperposition;
    tool.config.relative_phase = 0.65;
    tool.refresh_zero_alloc();
    tool.step_zero_alloc();
    let elapsed = tool
        .webgpu_runner
        .quantum_hi
        .as_ref()
        .unwrap()
        .elapsed_time() as f32;
    let gpu_q_hi =
        eval_wgsl_quantum_f32(&tool.config, &tool.webgpu_runner.quantum_basis_uv, elapsed);
    let q_spec = build_extract_spec(FieldSourceMode::QuantumSuperposition, 128, 48, &tool.config);
    simulate_wgsl_extract_into(&gpu_q_hi, q_spec, &mut gpu_ext);
    assert_max_abs_diff_below(&gpu_ext, tool.engine.voxel_grid.data(), 1e-5, "Quantum");
}

fn eval_wgsl_quantum_f32(cfg: &VolumetricStudioConfig, basis_uv: &[f32], time: f32) -> Vec<f32> {
    let w2 = (cfg.superposition_mix as f32).clamp(0.0, 1.0);
    let (c1, c2) = ((1.0 - w2).sqrt(), w2.sqrt());
    let e1 = -0.5_f32 / ((cfg.n1 * cfg.n1).max(1) as f32);
    let e2 = -0.5_f32 / ((cfg.n2 * cfg.n2).max(1) as f32);
    let (p1, p2) = (-e1 * time, -e2 * time + (cfg.relative_phase as f32));
    let mut out = vec![0.0_f32; basis_uv.len() / 2];
    for (idx, dst) in out.iter_mut().enumerate() {
        let (bx, by) = (basis_uv[2 * idx], basis_uv[2 * idx + 1]);
        let re = c1 * bx * p1.cos() + c2 * by * p2.cos();
        let im = c1 * bx * p1.sin() + c2 * by * p2.sin();
        *dst = if cfg.observable == super::super::state::QuantumObservableChoice::ProbabilityDensity
        {
            re * re + im * im
        } else {
            re
        };
    }
    out
}

fn assert_implicit_and_ast_128_to_48_parity() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.grid_resolution = 128;
    let mut gpu_ext = vec![0.0_f32; 48 * 48 * 48];

    tool.config.source = FieldSourceMode::CustomImplicit;
    tool.refresh_zero_alloc();
    let wgsl_imp = build_volumetric_compute_wgsl(&tool.config).expect("implicit wgsl");
    assert!(wgsl_imp.contains("sin(x) * cos(y)"));
    let imp_hi = eval_wgsl_gyroid_or_schwarz_f32(128, tool.config.x_bounds, true, 1.0);
    let imp_spec = build_extract_spec(FieldSourceMode::CustomImplicit, 128, 48, &tool.config);
    simulate_wgsl_extract_into(&imp_hi, imp_spec, &mut gpu_ext);
    assert_max_abs_diff_below(
        &gpu_ext,
        tool.engine.voxel_grid.data(),
        1e-5,
        "CustomImplicit",
    );

    tool.config.source = FieldSourceMode::CustomImplicitAst;
    tool.refresh_zero_alloc();
    let wgsl_ast = build_volumetric_compute_wgsl(&tool.config).expect("custom ast wgsl");
    assert!(
        wgsl_ast.contains("const k: f32 = 2.5"),
        "default k=2.5 must match CPU: {wgsl_ast}"
    );
    let ast_bounds = [-STUDIO_VIEWPORT_EXTENT, STUDIO_VIEWPORT_EXTENT];
    let ast_hi = eval_wgsl_gyroid_or_schwarz_f32(128, ast_bounds, false, 2.5);
    let ast_spec = build_extract_spec(FieldSourceMode::CustomImplicitAst, 128, 48, &tool.config);
    simulate_wgsl_extract_into(&ast_hi, ast_spec, &mut gpu_ext);
    assert_max_abs_diff_below(
        &gpu_ext,
        tool.engine.voxel_grid.data(),
        1e-5,
        "CustomImplicitAst",
    );
}

fn eval_wgsl_gyroid_or_schwarz_f32(
    dim: usize,
    bounds: [f64; 2],
    negated_gyroid: bool,
    k: f32,
) -> Vec<f32> {
    let (bmin, bmax) = (bounds[0] as f32, bounds[1] as f32);
    let denom = (dim - 1) as f32;
    let mut out = vec![0.0_f32; dim * dim * dim];
    for gz in 0..dim {
        let z = bmin + (bmax - bmin) * ((gz as f32) / denom);
        for gy in 0..dim {
            let y = bmin + (bmax - bmin) * ((gy as f32) / denom);
            for gx in 0..dim {
                let x = bmin + (bmax - bmin) * ((gx as f32) / denom);
                let val = if negated_gyroid {
                    -(x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos())
                } else {
                    (k * x).cos() + (k * y).cos() + (k * z).cos()
                };
                out[(gz * dim + gy) * dim + gx] = val;
            }
        }
    }
    out
}

fn assert_max_abs_diff_below(lhs: &[f32], rhs: &[f32], tol: f32, label: &str) {
    assert_eq!(lhs.len(), rhs.len(), "{label} length mismatch");
    let max_diff = lhs
        .iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= tol,
        "{label} max_diff={max_diff} exceeded tolerance {tol}"
    );
}

#[test]
fn test_reset_resize_and_activator_pulse_keep_48_cubed_mesh_finite() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.config.grid_resolution = 128;
    tool.refresh_zero_alloc();
    assert_eq!(tool.engine.voxel_grid.width(), 48);
    let mid = 24;
    let before = tool.engine.voxel_grid.get(mid, mid, mid);

    let readout = tool.apply_viewport_probe_or_pulse([0.0, 0.0, 0.0]);
    let after = tool.engine.voxel_grid.get(mid, mid, mid);
    assert!(after > before, "128^3 pulse must elevate 48^3 center voxel");
    assert!(readout.scalar_value.is_finite() && readout.legendre_polar.is_finite());
    assert!(FiniteStateGuard::is_finite_state(&tool));
    assert!(!tool.engine.pos_mesh.vertices.is_empty());

    tool.config.grid_resolution = 96;
    tool.refresh_zero_alloc();
    assert_eq!(tool.active_voxel_dimension(), 96);
    assert_eq!(tool.engine.voxel_grid.width(), 48);
    assert!(FiniteStateGuard::is_finite_state(&tool));

    let (step, orig) = step_and_origin(48, tool.config.viewport_half_extents());
    assert!(step.x.is_finite() && orig.x.is_finite());
    tool.webgpu_runner.reset();
    tool.refresh_zero_alloc();
    assert!(FiniteStateGuard::is_finite_state(&tool));
    assert!(!tool.engine.pos_mesh.vertices.is_empty());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_render_128_cubed_turing_pulse_and_quantum_ui_frames() {
    use crate::app::theme::ThemeMode;
    let tmp = std::env::temp_dir();

    let mut turing_tool = VolumetricFieldStudioTool::default();
    turing_tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    turing_tool.config.source = FieldSourceMode::TuringMorphogenesis;
    turing_tool.config.grid_resolution = 128;
    turing_tool.config.cut_enabled = true;
    turing_tool.refresh_zero_alloc();
    let _ = turing_tool.apply_viewport_probe_or_pulse([0.0, 0.0, 0.0]);
    crate::test_rasterizer::render_ui_to_png(
        ThemeMode::Dark,
        [1280, 800],
        tmp.join("volumetric_128_turing_pulsed.png"),
        |ui| turing_tool.show_inside(ui),
    );
    assert!(FiniteStateGuard::is_finite_state(&turing_tool));

    let mut quantum_tool = VolumetricFieldStudioTool::default();
    quantum_tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    quantum_tool.config.source = FieldSourceMode::QuantumSuperposition;
    quantum_tool.config.grid_resolution = 128;
    quantum_tool.config.relative_phase = 0.65;
    quantum_tool.refresh_zero_alloc();
    quantum_tool.step_zero_alloc();
    crate::test_rasterizer::render_ui_to_png(
        ThemeMode::Dark,
        [1280, 800],
        tmp.join("volumetric_128_quantum_orbital.png"),
        |ui| quantum_tool.show_inside(ui),
    );
    assert!(FiniteStateGuard::is_finite_state(&quantum_tool));
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn wasm_probe_webgpu_and_run_64_cubed_volumetric_step() {
    let status = probe_webgpu_adapter_status();
    assert!(matches!(
        status,
        WebGpuAdapterStatus::NavigatorGpuAvailable | WebGpuAdapterStatus::BrowserWorkerFallback
    ));
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.config.grid_resolution = 64;
    tool.refresh_zero_alloc();
    assert_eq!(tool.active_voxel_dimension(), 64);
    assert!(tool.webgpu_runner.is_finite());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn wasm_resident_modes_and_pulse_avoid_uninitialized_staging_panic() {
    let mut tool = VolumetricFieldStudioTool::default();
    tool.config.compute_backend = ComputeBackend::WebGpuCompute;
    tool.config.grid_resolution = 56;
    for mode in [
        FieldSourceMode::TuringMorphogenesis,
        FieldSourceMode::QuantumSuperposition,
        FieldSourceMode::CustomImplicit,
        FieldSourceMode::CustomImplicitAst,
    ] {
        tool.config.source = mode;
        tool.refresh_zero_alloc();
        assert_eq!(tool.active_voxel_dimension(), 56);
        assert_eq!(tool.engine.voxel_grid.width(), 48);
        assert!(tool.webgpu_runner.is_finite());
    }
    tool.config.source = FieldSourceMode::TuringMorphogenesis;
    tool.refresh_zero_alloc();
    tool.step_zero_alloc();
    let readout = tool.apply_viewport_probe_or_pulse([0.0, 0.0, 0.0]);
    assert!(readout.scalar_value.is_finite());
    assert!(tool.webgpu_runner.is_finite());
}
