#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::io::{format_actuarial_csv, format_actuarial_json, parse_loss_triangle_payload};
use super::state::{ActuarialState, ActuarialView, MAX_IMPORT_BYTES};
use super::ActuarialWorkbenchTool;
use crate::framework::InteractiveTool;
use crate::framework::InteractiveToolExt;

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

#[test]
fn test_actuarial_try_load_state_enforces_bounds_and_observables() {
    let mut tool = ActuarialWorkbenchTool::default();
    let obs = tool.observables();
    assert!(!obs.is_empty());
    for key in [
        "thiele_reserve_t",
        "pareto_ruin_at_u",
        "total_ibnr",
        "scr_995",
    ] {
        let (_, val) = obs
            .iter()
            .find(|(k, _)| *k == key)
            .unwrap_or_else(|| panic!("missing observable {key}"));
        assert!(val.is_finite(), "observable {key} must be finite");
    }

    let saved = tool.save_state().expect("serializes state");
    let padded = format!("{}{}", " ".repeat(tool.state_bounds().max_bytes + 1), saved);
    assert!(tool.try_load_state(&padded).is_err());

    let deeply_nested = format!("{}{}", "[".repeat(64), "]".repeat(64));
    assert!(tool.try_load_state(&deeply_nested).is_err());
}

#[test]
fn test_actuarial_triangle_import_channel_csv_json_and_errors() {
    let mut tool = ActuarialWorkbenchTool::default();
    let default_ibnr = tool.cache.reserving.total_ibnr;

    let (tx, rx) = std::sync::mpsc::channel();
    tool.triangle_import_rx.attach(rx);
    tx.send(Ok((
        "custom.csv".into(),
        "100,150,180\n120,180\n140\n".into(),
    )))
    .unwrap();
    assert!(tool.poll_triangle_import());
    assert!(tool.custom_triangle.is_some());
    assert!((tool.cache.reserving.total_ibnr - default_ibnr).abs() > 1.0);
    assert!(matches!(tool.status_msg, Some((_, false))));

    let (tx, rx) = std::sync::mpsc::channel();
    tool.triangle_import_rx.attach(rx);
    tx.send(Ok(("custom.json".into(), "[[200,300],[250]]".into())))
        .unwrap();
    assert!(tool.poll_triangle_import());
    assert_eq!(tool.custom_triangle.as_ref().unwrap().size, 2);

    let (tx, rx) = std::sync::mpsc::channel();
    tool.triangle_import_rx.attach(rx);
    tx.send(Ok(("bad.csv".into(), "not_a_number,10\n".into())))
        .unwrap();
    assert!(!tool.poll_triangle_import());
    assert!(matches!(tool.status_msg, Some((_, true))));
}

#[test]
fn test_actuarial_all_four_plots_expose_accesskit_labels() {
    let expected = [
        (
            ActuarialView::LifeAndThiele,
            "Life Contingencies and Thiele Reserve Trajectory Plot",
        ),
        (
            ActuarialView::PanjerAndRuin,
            "Pollaczek-Khinchine Heavy-Tailed vs Exponential Ruin Probability Plot",
        ),
        (
            ActuarialView::ChainLadderCredibility,
            "Mack Chain-Ladder Paid Losses and Projected IBNR Plot",
        ),
        (
            ActuarialView::GpdAndTailCopulas,
            "Solvency II Tail Copula Joint Crash Probability Plot",
        ),
    ];
    for (view, expected_label) in expected {
        let mut tool = ActuarialWorkbenchTool::default();
        tool.state.view = view;
        let ctx = eframe::egui::Context::default();
        ctx.enable_accesskit();
        let out = gui_framework::headless::run(&ctx, eframe::egui::RawInput::default(), |ctx| {
            ctx.root_ui(|root_ui| {
                eframe::egui::CentralPanel::default().show(root_ui, |ui| {
                    tool.show_inside(ui);
                })
            });
        });
        let ak = out
            .platform_output
            .accesskit_update
            .expect("AccessKit update expected");
        let found = ak.nodes.iter().any(|(_, node)| {
            node.role() == eframe::egui::accesskit::Role::GraphicsDocument
                && node.label() == Some(expected_label)
        });
        assert!(
            found,
            "Missing AccessKit plot label '{expected_label}' for {view:?}"
        );
    }
}
