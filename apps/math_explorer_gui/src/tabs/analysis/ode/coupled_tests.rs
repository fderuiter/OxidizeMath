#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::systems::CustomOdeSpec;
use super::*;
use crate::framework::InteractiveTool;
use crate::framework::ToolExporter as _;
use crate::framework::ToolPersistence as _;
use math_explorer::pure_math::analysis::ode::{OdeModel, RungeKutta4, TimeStepper, VecState};

#[test]
fn test_coupled_ode_lotka_volterra_solvers_comparison_and_zero_alloc() {
    let mut tool = {
        let mut __ode = OdeSolverTool::default();
        __ode.params.preset = OdePreset::Custom;
        __ode.custom.custom_coupled = true;
        __ode.params.ic_y0 = 2.0;
        __ode.params.ic_v0 = 1.0;
        __ode.params.dt = 0.05;
        __ode.params.total_time = 4.0;
        __ode
    };
    tool.custom
        .coupled_bank
        .set_expressions(&["a * y - b * y * v", "d * y * v - g * v"]);
    tool.custom.coupled_bank.set_param("a", 1.1);
    tool.custom.coupled_bank.set_param("b", 0.4);
    tool.custom.coupled_bank.set_param("d", 0.1);
    tool.custom.coupled_bank.set_param("g", 0.4);
    tool.set_comparison_mode(true);

    assert!(!tool.diverged());
    assert_eq!(tool.y_series.len(), tool.v_series.len());
    assert!(!tool.v_series.is_empty());

    // Comparison snapshots include both y(t) and v(t) across RK4, Euler, and Heun
    for snap in tool.comparison_manager().snapshots() {
        assert_eq!(snap.series.len(), 2);
        assert_eq!(snap.series[0].name, "y(t)");
        assert_eq!(snap.series[1].name, "v(t)");
    }
    assert!(tool.discrepancy_euler_rk4().max_error > tool.discrepancy_heun_rk4().max_error);

    // Transient syntax edit retains last valid CompiledExpr without FiniteStateGuard rollback
    let y_last_valid = *tool.y_series.last().expect("last y");
    tool.custom.coupled_bank.set_expression(0, "a * y -");
    tool.recalculate();
    assert!(!tool.custom.coupled_bank.is_valid());
    assert!(!tool.diverged());
    assert_eq!(*tool.y_series.last().expect("retained y"), y_last_valid);

    // Restore valid expression and verify zero heap allocations in RK4 step loop
    tool.custom
        .coupled_bank
        .set_expression(0, "a * y - b * y * v");
    let code_art = tool.export_code_artifact().expect("coupled code artifact");
    assert!(code_art.validate().is_ok());
    assert!(code_art.calibrated_latex.contains("1.1"));
    assert!(code_art.rust_source.contains("pub fn dy_rhs("));
    assert!(code_art.python_source.contains("solve_ivp"));

    let spec = tool.build_custom_ode_spec().expect("coupled spec");
    let init = VecState(vec![2.0, 1.0]);
    let mut model = OdeModel::new(init.clone(), spec, RungeKutta4::new(&init));
    let _alloc_guard = crate::VERIFIED_ALLOC_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (out, _) = crate::verified_engine::engine::VerifiedEngine::run_verified(|| {
        for _ in 0..64 {
            model.step(0.01);
        }
        model.state.0[0] + model.state.0[1]
    });
    assert!(out.is_finite());
}

#[test]
fn test_coupled_ode_persistence_and_url_roundtrip() {
    let mut tool = {
        let mut __ode = OdeSolverTool::default();
        __ode.params.preset = OdePreset::Custom;
        __ode.custom.custom_coupled = true;
        __ode.params.ic_y0 = 1.5;
        __ode.params.ic_v0 = -0.5;
        __ode.params.method = IntegrationMethod::Heun;
        __ode.analysis.comparison_mode = true;
        __ode
    };
    tool.custom
        .coupled_bank
        .set_expressions(&["v", "-k * y - c * v"]);
    tool.custom.coupled_bank.set_param("k", 2.25);
    tool.custom.coupled_bank.set_param("c", 0.35);
    tool.recalculate();

    let json = tool.save_state().expect("save state");
    assert!(json.len() < 4096);
    let mut restored = OdeSolverTool::default();
    restored.try_load_state(&json).expect("load state");
    assert_eq!(restored.params.preset, OdePreset::Custom);
    assert!(restored.custom.custom_coupled);
    assert_eq!(restored.custom.coupled_bank.raw_text(1), "-k * y - c * v");
    assert_eq!(
        restored.custom.coupled_bank.params_map().get("k"),
        Some(&2.25)
    );
    assert_eq!(restored.y_series, tool.y_series);
    assert_eq!(restored.v_series, tool.v_series);

    // Unknown field must be rejected
    let bad = json.replacen('{', r#"{"bogus":1,"#, 1);
    assert!(restored.try_load_state(&bad).is_err());

    // CustomOdeSpec scalar fallback check
    let scalar_tool = OdeSolverTool::default();
    assert!(
        CustomOdeSpec::from_scalar_bar(&scalar_tool.custom.math_input, 1.0, 1.0, 10.0).is_some()
    );
}

#[test]
fn test_linear_2d_and_planar_custom_code_exports_validate_and_compile() {
    let mut lin = {
        let mut __ode = OdeSolverTool::default();
        __ode.params.preset = OdePreset::LinearSystem2D;
        __ode.params.matrix_a = [[-0.25, 1.0], [-1.0, -0.25]];
        __ode.params.ic_y0 = 1.0;
        __ode.params.ic_v0 = 0.0;
        __ode
    };
    lin.recalculate();
    let lin_art = lin.export_code_artifact().expect("linear 2d code artifact");
    assert!(lin_art.validate().is_ok());
    assert!(lin_art.calibrated_latex.contains("-0.25"));
    assert!(lin_art.python_source.contains("x, y = float(state[0])"));

    let mut planar = {
        let mut __ode = OdeSolverTool::default();
        __ode.params.preset = OdePreset::PlanarCustom;
        __ode.params.param_k = 1.5;
        __ode.params.ic_y0 = 1.2;
        __ode.params.ic_v0 = 0.0;
        __ode
    };
    planar.recalculate();
    let pl_art = planar
        .export_code_artifact()
        .expect("planar custom code artifact");
    assert!(pl_art.validate().is_ok());
    assert!(pl_art.calibrated_latex.contains("1.5"));
    assert!(pl_art.rust_source.contains("pub fn dx_rhs("));
    assert!(pl_art.python_source.contains("x, y = float(state[0])"));

    #[cfg(not(target_arch = "wasm32"))]
    compile_planar_rust_snippets(&[
        ("lin2d", &lin_art.rust_source),
        ("planar", &pl_art.rust_source),
    ]);
}

#[cfg(not(target_arch = "wasm32"))]
fn compile_planar_rust_snippets(items: &[(&str, &str)]) {
    let dir = std::env::temp_dir().join(format!("oxidize_planar_rs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    for (slug, src) in items {
        let rs = dir.join(format!("{slug}.rs"));
        let bin = dir.join(format!("{slug}{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(&rs, src).unwrap();
        let out = std::process::Command::new(&rustc)
            .args(["--edition", "2024", "-D", "warnings"])
            .arg(&rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
