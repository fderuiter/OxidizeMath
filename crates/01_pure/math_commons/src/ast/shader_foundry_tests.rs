use super::*;
use alloc::collections::BTreeMap;
use alloc::string::ToString;
use alloc::vec;

#[cfg(feature = "std")]
use crate::math_kernel::colormap::ShaderPalette;

#[cfg(feature = "std")]
fn sample_defaults() -> ShaderUniformDefaults {
    ShaderUniformDefaults {
        resolution: [800, 600],
        viewport: [-2.0, -1.5, 1.0, 1.5],
        max_iter: 200,
        julia_c: [-0.7, 0.27015],
        palette: ShaderPalette::CyclicCosine,
        high_contrast: false,
        smooth_coloring: true,
    }
}

#[cfg(feature = "std")]
#[test]
fn test_emit_fractal_and_domain_coloring_shaders() {
    let expr = parse("z^2 + c").expect("parse");
    let wgsl = emit_fractal_shader(ShaderTarget::Wgsl, &expr, false, &sample_defaults())
        .expect("wgsl fractal");
    assert!(wgsl.contains("@fragment"));
    assert!(wgsl.contains("om_eval_palette"));

    let glsl = emit_domain_coloring_shader(ShaderTarget::Glsl, &expr, &sample_defaults())
        .expect("glsl domain");
    assert!(glsl.contains("mainImage"));
    assert!(glsl.contains("om_domain_color"));
}

#[test]
fn test_emit_all_four_compute_wgsl_kernels() {
    let pde = emit_pde_stencil_compute_wgsl(&PdeStencilComputeSpec {
        grid_dims: [64, 64],
        dt: 0.01,
        d_u: 0.16,
        d_v: 0.08,
        rate_primary: 0.04,
        rate_secondary: 0.06,
        kinetics: PdeComputeKinetics::GrayScott,
    })
    .expect("pde");
    assert!(pde.contains("@compute @workgroup_size(8, 8, 1)"));

    let pot = parse("0.5 * k * x^2").expect("pot");
    let qm = emit_quantum_wave_compute_wgsl(&QuantumWaveComputeSpec {
        grid_points: 128,
        domain: [-5.0, 5.0],
        dt: 0.005,
        v0: 2.0,
        width: 1.0,
        potential_expr: Some(&pot),
        params: vec![("k".to_string(), 1.5)],
    })
    .expect("quantum");
    assert!(qm.contains("@compute @workgroup_size(64, 1, 1)"));

    let dy = parse("v").expect("dy");
    let dv = parse("-y").expect("dv");
    let ode = emit_ode_rollout_compute_wgsl(&OdeRolloutComputeSpec {
        dy_expr: &dy,
        dv_expr: Some(&dv),
        state_vars: ["y", "v"],
        dt: 0.02,
        steps: 100,
        initial_state: [1.0, 0.0],
        params: vec![],
    })
    .expect("ode");
    assert!(ode.contains("fn om_rhs"));

    let mc = emit_monte_carlo_compute_wgsl(&MonteCarloComputeSpec {
        num_samples: 1024,
        importance_tilt: 0.5,
        seed: 42,
        payoff: MonteCarloPayoffKind::BasketCall4D,
    })
    .expect("mc");
    assert!(mc.contains("pcg_hash"));
}

#[test]
fn test_bind_complex_shader_params_substitutes_scalars() {
    let expr = parse("a * z^2 + c").expect("parse");
    let mut params = BTreeMap::new();
    params.insert("a".to_string(), 2.5);
    let bound = bind_complex_shader_params(&expr, &params, &["z", "c"]).expect("bind");
    assert!(validate_complex_shader_vars(&bound).is_ok());
}
