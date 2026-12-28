#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use crate::async_sim::SimulationRunner;
use crate::framework::InteractiveToolExt;
use crate::framework::{
    BranchControlAction, ExportFormat, ExportStatusSeverity, SimulationFramework,
};

fn run_framework_export(fw: &mut SimulationFramework, domain: &str, format: ExportFormat) {
    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        ..Default::default()
    };
    let _ = gui_framework::headless::run(&ctx, raw, |ctx| {
        fw.export.show_modal = true;
        fw.queue_export(format);
        fw.show(ctx, domain);
    });
}

#[test]
fn test_attractor_1000_step_zero_perturbation_parity_and_positive_lyapunov_slope() {
    let mut parity_tool = AttractorPlotter {
        simulation_speed: 1,
        ..Default::default()
    };
    for _ in 0..40 {
        parity_tool.step_simulation();
    }
    assert!(parity_tool.apply_counterfactual_action(BranchControlAction::SetPerturbation(0.0)));
    assert!(parity_tool.apply_counterfactual_action(BranchControlAction::ForkHere));
    for _ in 0..1_000 {
        parity_tool.step_simulation();
    }
    let parity_snap = parity_tool
        .counterfactual_snapshot()
        .expect("forked snapshot");
    assert_eq!(parity_snap.l2_separation, 0.0);
    assert_eq!(parity_snap.peak_separation, 0.0);

    let mut butterfly = AttractorPlotter {
        simulation_speed: 1,
        ..Default::default()
    };
    for _ in 0..150 {
        butterfly.step_simulation();
    }
    assert!(butterfly.apply_counterfactual_action(BranchControlAction::SetPerturbation(1e-5)));
    assert!(butterfly.apply_counterfactual_action(BranchControlAction::ForkHere));
    for _ in 0..2_600 {
        butterfly.step_simulation();
    }
    let div = butterfly
        .counterfactual_snapshot()
        .expect("butterfly snapshot");
    assert!(
        div.l2_separation > 1.0,
        "Expected macroscopic lobe separation, got {}",
        div.l2_separation
    );
    assert!(
        div.log_separation_slope > 0.2,
        "Expected positive Lyapunov slope, got {}",
        div.log_separation_slope
    );
    assert!(div.peak_separation >= div.l2_separation);
}

#[test]
fn test_attractor_swap_clear_reset_zero_alloc_and_twin_exports() {
    let mut fw = SimulationFramework::new("chaos");
    fw.apply_starter_card(
        "Lorenz Butterfly Perturbation",
        Some("AttractorPlotter"),
        Some(crate::starter_gallery::PRESET_LORENZ_BUTTERFLY_PERTURBATION),
    )
    .expect("starter preset applies");

    let snap_before = fw
        .active_tool
        .as_ref()
        .and_then(|t| t.counterfactual_snapshot())
        .expect("preset starts forked");
    assert_eq!(snap_before.fork_step, 150);
    assert!(snap_before.l2_separation > 0.5);

    run_framework_export(&mut fw, "chaos", ExportFormat::Csv);
    assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
    let csv = fw.export.queue.last_exported_content.as_deref().unwrap();
    assert!(csv.contains("Branch B") && csv.contains("Branch A"));

    run_framework_export(&mut fw, "chaos", ExportFormat::Png);
    assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
    let png = fw.export.queue.last_exported_bytes.as_deref().unwrap();
    assert!(png.len() > 1_000);

    assert!(fw.dispatch_branch_action(BranchControlAction::SwapBranches));
    assert!(fw.dispatch_branch_action(BranchControlAction::ClearFork));
    assert!(fw
        .active_tool
        .as_ref()
        .and_then(|t| t.counterfactual_snapshot())
        .is_none());
}

#[test]
fn test_attractor_zero_allocation_verified_twin_step() {
    let plotter = AttractorPlotter::default();
    let mut runner = AttractorRunner {
        system: oxidizemath::physics::chaos::lorenz::LorenzBuilder::new().build(
            oxidizemath::physics::chaos::lorenz::LorenzState::new(1.0, 1.0, 1.0),
        ),
        params: std::sync::Arc::clone(&plotter.params),
        history: std::collections::VecDeque::with_capacity(ATTRACTOR_RING_CAPACITY),
        twin_state: TwinRunnerState::default(),
        step_count: 0,
        execution_state: SolverExecutionState::Running,
        twin: None,
        rng: crate::oxidize_core::rng::OxidizeRng::default(),
    };
    runner.step_once();
    runner.process_command(crate::async_sim::SimCommand::Custom("fork:0.00001".into()));
    assert!(runner.has_counterfactual_twin());
    runner.step();

    oxidizemath::verified_engine::engine::VerifiedEngine::run_verified(|| {
        runner.step_branch_a();
        runner.step_branch_b();
    });
}

#[test]
fn test_attractor_custom_flow_counterfactual_fork_and_roundtrip() {
    let mut plotter = AttractorPlotter {
        mode: AttractorMode::Custom,
        simulation_speed: 1,
        ..Default::default()
    };
    plotter.on_slider_changed();
    for _ in 0..25 {
        plotter.step_simulation();
    }
    assert!(plotter.apply_counterfactual_action(BranchControlAction::SetPerturbation(0.0)));
    assert!(plotter.apply_counterfactual_action(BranchControlAction::ForkHere));
    for _ in 0..100 {
        plotter.step_simulation();
    }
    let parity = plotter.counterfactual_snapshot().expect("custom twin");
    assert_eq!(parity.l2_separation, 0.0);

    let saved = plotter.save_state().expect("forked custom state saves");
    let mut restored = AttractorPlotter::default();
    restored
        .try_load_state(&saved)
        .expect("forked custom state loads");
    assert_eq!(restored.mode, AttractorMode::Custom);
    assert_eq!(
        restored
            .counterfactual_snapshot()
            .expect("restored custom twin")
            .fork_step,
        25
    );
}
