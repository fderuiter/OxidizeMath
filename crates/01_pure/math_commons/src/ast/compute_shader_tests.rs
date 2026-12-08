//! Unit tests for 3D spatial AST WGSL validation and WebGPU `@compute` kernel emission.
// [cite:math_commons]

use super::compiled::CompiledExpr;
use super::compute_shader::{
    ComputeKernelConfig, DEFAULT_COMPUTE_WORKGROUP_3D, emit_wgsl_3d_compute_kernel,
};
use super::parser::parse;
use super::shader::ShaderEmitError;
use alloc::string::ToString;

#[test]
fn test_emit_3d_gyroid_compute_kernel_structure_and_params() {
    let expr = parse("sin(k * x) * cos(k * y) + sin(k * y) * cos(k * z) + sin(k * z) * cos(k * x)")
        .expect("valid gyroid expression");
    let cfg = ComputeKernelConfig::new_3d(128, core::f64::consts::PI).with_param("k", 1.5);
    let wgsl = emit_wgsl_3d_compute_kernel(&expr, &cfg).expect("compute WGSL should emit");

    assert_eq!(DEFAULT_COMPUTE_WORKGROUP_3D, [4, 4, 4]);
    assert!(wgsl.contains("@compute @workgroup_size(4, 4, 4)"));
    assert!(wgsl.contains("fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>)"));
    assert!(wgsl.contains("@group(0) @binding(0) var<uniform> u_vol: VolumeComputeUniforms;"));
    assert!(wgsl.contains("@group(0) @binding(1) var<storage, read> field_in: array<f32>;"));
    assert!(wgsl.contains("@group(0) @binding(2) var<storage, read_write> field_out: array<f32>;"));
    assert!(wgsl.contains("const DEFAULT_DIMS: vec3<u32> = vec3<u32>(128u, 128u, 128u);"));
    assert!(wgsl.contains("const k: f32 = 1.5;"));
    assert!(wgsl.contains("let x: f32 = pos.x; let y: f32 = pos.y; let z: f32 = pos.z;"));
}

#[test]
fn test_to_wgsl_3d_rejects_undeclared_or_reserved_variables() {
    let undeclared = parse("x^2 + y^2 + z^2 + omega").expect("valid syntax");
    let err = undeclared
        .to_wgsl_3d_with_vars(&["x", "y", "z", "t"])
        .expect_err("undeclared identifier must fail");
    assert_eq!(err, ShaderEmitError::InvalidIdentifier("omega".to_string()));

    let invalid_cfg = ComputeKernelConfig::new_3d(64, 2.5).with_param("x", 1.0);
    let valid_expr = parse("x + y + z").expect("valid syntax");
    let res = emit_wgsl_3d_compute_kernel(&valid_expr, &invalid_cfg);
    assert!(matches!(res, Err(ShaderEmitError::InvalidIdentifier(_))));

    let ode_expr = parse("-k * y * sin(t)").expect("valid ode syntax");
    let lowered = ode_expr
        .to_wgsl_with_vars(&["t", "y", "k"])
        .expect("allowed ode identifiers");
    assert!(lowered.contains("sin("));
    assert_eq!(
        ode_expr.to_wgsl_with_vars(&["t", "y"]),
        Err(ShaderEmitError::InvalidIdentifier("k".to_string()))
    );
}

#[test]
fn test_reserved_and_prefixed_params_lower_to_collision_free_consts_matching_eval_3d() {
    let formula = "c_1 * sin(om_scale * x) + gl_offset * cos(y) + pos * z - field_out";
    let expr = parse(formula).expect("valid expression with reserved/prefixed params");
    let cfg = ComputeKernelConfig::new_3d(32, 2.5)
        .with_param("c_1", 1.25)
        .with_param("om_scale", 2.0)
        .with_param("gl_offset", -0.75)
        .with_param("pos", 0.5)
        .with_param("field_out", 0.125);
    let wgsl = emit_wgsl_3d_compute_kernel(&expr, &cfg)
        .expect("reserved and c_/om_/gl_ params must compile cleanly");

    assert!(wgsl.contains("const user_param_0: f32 = 1.25;"));
    assert!(wgsl.contains("const user_param_1: f32 = 2.0;"));
    assert!(wgsl.contains("const user_param_2: f32 = -0.75;"));
    assert!(wgsl.contains("const user_param_3: f32 = 0.5;"));
    assert!(wgsl.contains("const user_param_4: f32 = 0.125;"));
    assert!(
        wgsl.contains("user_param_0")
            && wgsl.contains("user_param_1")
            && wgsl.contains("user_param_2")
            && wgsl.contains("user_param_3")
            && wgsl.contains("user_param_4")
    );
    assert!(
        !wgsl.contains("const c_1:")
            && !wgsl.contains("const om_scale:")
            && !wgsl.contains("const gl_offset:")
            && !wgsl.contains("const pos:")
            && !wgsl.contains("const field_out:")
    );

    let compiled =
        CompiledExpr::compile_with_vars(&expr, &["x", "y", "z"]).expect("compiled 3d expr");
    let mut ordered_params = alloc::vec::Vec::with_capacity(compiled.param_names().len());
    for name in compiled.param_names() {
        let val = cfg
            .params
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v)
            .expect("param present");
        ordered_params.push(val);
    }
    for (x, y, z) in [
        (0.0_f32, 0.0_f32, 0.0_f32),
        (0.5, -1.0, 1.5),
        (-1.2, 0.8, -0.4),
    ] {
        let cpu =
            compiled.eval_3d(f64::from(x), f64::from(y), f64::from(z), &ordered_params) as f32;
        let gpu_f32 =
            1.25_f32 * (2.0_f32 * x).sin() + (-0.75_f32) * y.cos() + 0.5_f32 * z - 0.125_f32;
        assert!(
            (cpu - gpu_f32).abs() <= 1e-5,
            "CPU/WGSL mismatch at ({x}, {y}, {z}): cpu={cpu}, gpu={gpu_f32}"
        );
    }
}

#[test]
fn test_compute_kernel_rejects_oversized_workgroup_and_invalid_bounds() {
    let expr = parse("sin(x) + cos(y) + sin(z * t)").expect("valid syntax");
    let mut bad_wg = ComputeKernelConfig::new_3d(64, 2.5);
    bad_wg.workgroup_size = [8, 8, 8]; // 512 > 256 WebGPU baseline limit
    assert!(matches!(
        emit_wgsl_3d_compute_kernel(&expr, &bad_wg),
        Err(ShaderEmitError::InvalidIdentifier(_))
    ));

    let mut bad_bounds = ComputeKernelConfig::new_3d(64, 2.5);
    bad_bounds.x_bounds = [2.0, -2.0];
    assert_eq!(
        emit_wgsl_3d_compute_kernel(&expr, &bad_bounds),
        Err(ShaderEmitError::NonFiniteLiteral)
    );
}
