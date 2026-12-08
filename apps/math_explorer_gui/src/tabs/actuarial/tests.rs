#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::io::{format_actuarial_csv, format_actuarial_json, parse_loss_triangle_payload};
use super::state::{ActuarialState, ActuarialView, MAX_IMPORT_BYTES};
use super::ActuarialWorkbenchTool;
use crate::framework::InteractiveTool;

#[test]
fn test_actuarial_workbench_default_benchmarks() {
    let tool = ActuarialWorkbenchTool::default();
    assert!((tool.cache.life.a_x - 96_534.59).abs() < 0.05);
    assert!((tool.cache.life.discrete_reserve_t - 153_530.90).abs() < 0.05);
    assert!((tool.cache.life.thiele_reserve_t - 157_728.30).abs() < 0.10);
    assert!((tool.cache.ruin.pareto_ruin_at_u - 0.0051).abs() < 4e-4);
    assert!((tool.cache.reserving.total_ibnr - 5_563.0).abs() < 0.05);
    assert!((tool.cache.reserving.credibility_premium - 833.33).abs() < 0.02);
    assert!((tool.cache.evt.scr_995 - 77.47).abs() < 0.05);
    assert!((tool.cache.evt.pml_996 - 85.64).abs() < 0.05);
    assert!((tool.cache.evt.clayton_amp - 38.81).abs() < 0.5);
}

#[test]
fn test_actuarial_state_serialization_and_security_bounds() {
    let mut tool = ActuarialWorkbenchTool::default();
    tool.state.view = ActuarialView::GpdAndTailCopulas;
    tool.recalculate();
    let saved = tool.save_state().expect("serializes state");

    let mut restored = ActuarialWorkbenchTool::default();
    restored.try_load_state(&saved).expect("loads saved state");
    assert_eq!(restored.state.view, ActuarialView::GpdAndTailCopulas);

    let bad = ActuarialState {
        gm_a: f64::NAN,
        ..ActuarialState::default()
    };
    assert!(bad.validate().is_err());

    let oversized = "1,2\n".repeat(MAX_IMPORT_BYTES / 3);
    assert!(parse_loss_triangle_payload("huge.csv", &oversized).is_err());

    let tri = parse_loss_triangle_payload("ok.csv", "100,150\n120\n").unwrap();
    assert_eq!(tri.size, 2);

    let csv = format_actuarial_csv(&tool.state, &tool.cache);
    assert!(csv.contains("Whole-Life NSP A_x"));
    let json = format_actuarial_json(&tool.state, &tool.cache);
    assert!(json.contains("\"gpd_scr_995\""));
}
