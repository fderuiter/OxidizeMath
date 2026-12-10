#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::recovery::*;
use super::{InteractiveTool, SimulationFramework};
use crate::framework::InteractiveToolExt;
use oxidizemath::scientific_metadata::theory::TheoryDescribable;

fn latest_auto_scale_telemetry_details() -> Option<String> {
    federated_registry::global_registry()
        .try_recv_all()
        .into_iter()
        .rev()
        .find(|ev| {
            ev.source == "SimulationFramework"
                && ev.metadata.get("action").map(String::as_str)
                    == Some("Auto-scale Step Size (dt)")
        })
        .and_then(|ev| ev.metadata.get("details").cloned())
}

#[derive(Default)]
struct MockJsonTool {
    state: String,
    accept_only: Option<String>,
}

impl TheoryDescribable for MockJsonTool {
    fn theory_description(&self) -> String {
        "Mock tool for testing generic JSON rollback paths.".to_string()
    }
    fn phonetic_description(&self) -> String {
        "Mock tool".to_string()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
    fn theory_citation(&self) -> String {
        String::new()
    }
}

impl InteractiveTool for MockJsonTool {
    fn theory(&self) -> &dyn TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "MockJsonTool"
    }
    fn domain(&self) -> &'static str {
        "test"
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for MockJsonTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for MockJsonTool {
    fn save_state(&self) -> Option<String> {
        Some(self.state.clone())
    }
    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        if let Some(ref allowed) = self.accept_only {
            if state != allowed {
                return Err(crate::GuiError::from("rejected snapshot"));
            }
        }
        self.state = state.to_string();
        Ok(())
    }
}

#[test]
fn test_auto_scale_state_json_nested_ui_skip_and_key_filtering() {
    let input = r#"{
        "solver": {"dt": 0.04, "inner": [{"time_step": 0.02}]},
        "camera": {"dt": 0.1},
        "plot_states": {"step_size": 0.2},
        "viscosity": 0.02,
        "num_levels": 10
    }"#;
    let scaled = auto_scale_state_json(input).expect("nested dt and time_step must scale");
    let v: serde_json::Value = serde_json::from_str(&scaled).unwrap();
    assert!((v["solver"]["dt"].as_f64().unwrap() - 0.02).abs() < 1e-12);
    assert!((v["solver"]["inner"][0]["time_step"].as_f64().unwrap() - 0.01).abs() < 1e-12);
    assert!((v["camera"]["dt"].as_f64().unwrap() - 0.1).abs() < 1e-12);
    assert!((v["plot_states"]["step_size"].as_f64().unwrap() - 0.2).abs() < 1e-12);
    assert!((v["viscosity"].as_f64().unwrap() - 0.02).abs() < 1e-12);
    assert_eq!(v["num_levels"].as_i64(), Some(10));

    assert!(auto_scale_state_json(r#"{"viscosity": 0.02, "num_levels": 10}"#).is_none());
    assert!(auto_scale_state_json(r#"{"camera": {"dt": 0.1}}"#).is_none());
    assert!(auto_scale_state_json(r#"{"dt": 1e-6}"#).is_none());
    assert!(auto_scale_state_json(r#"{"dt": 0.0}"#).is_none());

    let floored = auto_scale_state_json(r#"{"dt": 1.5e-6}"#).expect("above floor must clamp");
    let vf: serde_json::Value = serde_json::from_str(&floored).unwrap();
    assert!((vf["dt"].as_f64().unwrap() - 1e-6).abs() < 1e-15);
}

#[test]
fn test_rollback_auto_scale_telemetry_distinguishes_json_unscaled_and_baseline_paths() {
    let _guard = crate::test_isolation::lock_telemetry_registry_test();
    let _ = federated_registry::global_registry().try_recv_all();

    // 1. Generic JSON nested step-size halving
    let mut fw = SimulationFramework::new("__nonexistent_domain__");
    fw.active_tool = Some(Box::new(MockJsonTool {
        state: r#"{"solver":{"dt":0.08},"camera":{"dt":0.5}}"#.to_string(),
        accept_only: None,
    }));
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;
    assert!(fw.rollback_auto_scale_step_size());
    let post: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    assert!((post["solver"]["dt"].as_f64().unwrap() - 0.04).abs() < 1e-12);
    assert!((post["camera"]["dt"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    let details = latest_auto_scale_telemetry_details().expect("JSON scaling telemetry expected");
    assert!(
        details.contains("Halved step size in snapshot JSON"),
        "{details}"
    );

    // 2. Unscaled snapshot restoration when no step key exists
    fw.active_tool = Some(Box::new(MockJsonTool {
        state: r#"{"viscosity":0.02,"num_levels":10}"#.to_string(),
        accept_only: None,
    }));
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;
    assert!(fw.rollback_auto_scale_step_size());
    let details = latest_auto_scale_telemetry_details().expect("unscaled telemetry expected");
    assert!(
        details.contains("restored unscaled pre-divergence snapshot"),
        "{details}"
    );
    assert!(!details.contains("Halved step size"), "{details}");

    // 3. Baseline fallback restoration when snapshot validation fails
    let bad_snap = r#"{"alpha":1.0}"#.to_string();
    let base = r#"{"alpha":0.5}"#.to_string();
    fw.persistence.baseline_tool_state = Some(base.clone());
    fw.active_tool = Some(Box::new(MockJsonTool {
        state: bad_snap,
        accept_only: Some(base.clone()),
    }));
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;
    assert!(fw.rollback_auto_scale_step_size());
    assert_eq!(fw.active_tool.as_ref().unwrap().save_state(), Some(base));
    let details = latest_auto_scale_telemetry_details().expect("baseline telemetry expected");
    assert!(details.contains("Snapshot validation failed"), "{details}");
}

#[cfg(feature = "biology")]
#[test]
fn test_rollback_auto_scale_morphogenesis_preserves_viscosity_and_halves_dt() {
    let _guard = crate::test_isolation::lock_telemetry_registry_test();
    let _ = federated_registry::global_registry().try_recv_all();

    let mut fw = SimulationFramework::new("morphogenesis");
    assert!(fw.select_tool_by_name("MorphogenesisTool"));

    let initial = fw.active_tool.as_ref().unwrap().save_state().unwrap();
    let mut val: serde_json::Value = serde_json::from_str(&initial).unwrap();
    let orig_dt = val["dt"].as_f64().unwrap();
    // Choose a non-default viscosity just above MIN_MORPHO_VISCOSITY (0.005); halving it to 0.003 would fail validation.
    let target_visc = 0.006;
    val["viscosity"] = serde_json::json!(target_visc);
    let configured = serde_json::to_string(&val).unwrap();
    assert!(fw
        .active_tool
        .as_mut()
        .unwrap()
        .try_load_state(&configured)
        .is_ok());
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;

    assert!(fw.rollback_auto_scale_step_size());
    assert!(!fw.is_diverged());

    let post: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    assert!((post["dt"].as_f64().unwrap() - orig_dt * 0.5).abs() < 1e-9);
    assert!((post["viscosity"].as_f64().unwrap() - target_visc).abs() < 1e-12);
    assert!(post["viscosity"].as_f64().unwrap() >= 0.005);

    let details = latest_auto_scale_telemetry_details().expect("domain hook telemetry expected");
    assert!(details.contains("domain recovery hook"), "{details}");
}

#[cfg(feature = "pure_math")]
#[test]
fn test_rollback_auto_scale_ode_clamps_total_time_to_max_ode_steps() {
    let mut fw = SimulationFramework::new("analysis");
    assert!(fw.select_tool_by_name("OdeSolverTool"));

    let initial = fw.active_tool.as_ref().unwrap().save_state().unwrap();
    let mut val: serde_json::Value = serde_json::from_str(&initial).unwrap();
    val["dt"] = serde_json::json!(0.0005);
    val["total_time"] = serde_json::json!(90.0);
    let configured = serde_json::to_string(&val).unwrap();
    assert!(fw
        .active_tool
        .as_mut()
        .unwrap()
        .try_load_state(&configured)
        .is_ok());
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;

    assert!(fw.rollback_auto_scale_step_size());
    let post: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    let post_dt = post["dt"].as_f64().unwrap();
    let post_total_time = post["total_time"].as_f64().unwrap();
    assert!((post_dt - 0.00025).abs() < 1e-9);
    let max_horizon = post_dt * crate::presets::MAX_ODE_STEPS as f64;
    assert!(
        post_total_time <= max_horizon + 1e-9,
        "total_time {post_total_time} must be clamped to max_horizon {max_horizon}"
    );
}

#[cfg(feature = "climate")]
#[test]
fn test_rollback_auto_scale_cera_runs_domain_hook_and_clears_persisted_model() {
    let mut fw = SimulationFramework::new("climate");
    assert!(fw.select_tool_by_name("CeraTool"));

    {
        let cera = fw
            .active_tool
            .as_mut()
            .unwrap()
            .as_any_mut()
            .and_then(|a| a.downcast_mut::<crate::tabs::climate::cera::CeraTool>())
            .expect("active tool must be CeraTool");
        cera.train_epochs(1);
        assert!(cera.epochs_trained > 0);
    }
    let pre_state: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    let pre_levels = pre_state["num_levels"].as_u64().unwrap();
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;

    assert!(fw.rollback_auto_scale_step_size());
    let post_state: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    assert_eq!(
        post_state["num_levels"].as_u64().unwrap(),
        (pre_levels / 2).max(1)
    );
    let cera = fw
        .active_tool
        .as_ref()
        .unwrap()
        .as_any()
        .and_then(|a| a.downcast_ref::<crate::tabs::climate::cera::CeraTool>())
        .expect("active tool must be CeraTool");
    assert_eq!(cera.epochs_trained, 0);
}

#[cfg(feature = "physics")]
#[test]
fn test_rollback_auto_scale_lbm_raises_viscosity_and_keeps_tau_away_from_half() {
    let _guard = crate::test_isolation::lock_telemetry_registry_test();
    let _ = federated_registry::global_registry().try_recv_all();

    let mut fw = SimulationFramework::new("fluid_dynamics");
    assert!(fw.select_tool_by_name("LatticeBoltzmannTool"));

    let pre: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    let pre_visc = pre["viscosity"].as_f64().unwrap();
    let pre_tau = 3.0 * pre_visc + 0.5;
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;

    assert!(fw.rollback_auto_scale_step_size());
    let post: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    let post_visc = post["viscosity"].as_f64().unwrap();
    let post_tau = 3.0 * post_visc + 0.5;
    assert!(post_visc > pre_visc, "viscosity must increase, not halve");
    assert!(post_tau > pre_tau && post_tau > 0.5);

    // When viscosity is already at max (0.5), inlet_velocity must decrease instead
    let mut at_max = post.clone();
    at_max["viscosity"] = serde_json::json!(0.5);
    at_max["inlet_velocity"] = serde_json::json!(0.1);
    assert!(fw
        .active_tool
        .as_mut()
        .unwrap()
        .try_load_state(&serde_json::to_string(&at_max).unwrap())
        .is_ok());
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;

    assert!(fw.rollback_auto_scale_step_size());
    let after_vel: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    assert!((after_vel["viscosity"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    assert!(after_vel["inlet_velocity"].as_f64().unwrap() < 0.1);

    // When both viscosity (max) and inlet_velocity (min) are at bounds, apply_runtime_recovery returns false
    let mut saturated = after_vel;
    saturated["viscosity"] = serde_json::json!(0.5);
    saturated["inlet_velocity"] = serde_json::json!(0.015);
    assert!(fw
        .active_tool
        .as_mut()
        .unwrap()
        .try_load_state(&serde_json::to_string(&saturated).unwrap())
        .is_ok());
    fw.cache_valid_snapshot();
    fw.recovery.is_diverged = true;

    assert!(fw.rollback_auto_scale_step_size());
    let details = latest_auto_scale_telemetry_details().expect("unscaled telemetry expected");
    assert!(
        details.contains("restored unscaled pre-divergence snapshot"),
        "{details}"
    );
}
