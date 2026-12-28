#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::SimulationFramework;
use crate::async_sim::{
    BackgroundWorker, SimCommand, SimWorkerState, SimulationRunner, StateSnapshot,
};
use crate::framework::InteractiveToolExt;
use crate::tabs::morphogenesis::lenia::LeniaTool;
use crate::tabs::quantum::volumetric_studio::state::FieldSourceMode;
use crate::tabs::quantum::volumetric_studio::VolumetricFieldStudioTool;
use eframe::egui;
use std::sync::{Arc, RwLock};

fn run_frame(ctx: &egui::Context, fw: &mut SimulationFramework, domain: &str) {
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        ..Default::default()
    };
    let _ = gui_framework::headless::run(ctx, raw, |c| fw.show(c, domain));
}

struct FaultingTestRunner {
    fail_on_step: bool,
    steps: usize,
    speed: usize,
}

impl SimulationRunner for FaultingTestRunner {
    fn step(&mut self) {
        self.steps += 1;
    }

    fn process_command(&mut self, cmd: SimCommand) {
        match cmd {
            SimCommand::SetSpeed(s) => self.speed = s,
            SimCommand::Reset => {
                self.fail_on_step = false;
                self.steps = 0;
            }
            _ => {}
        }
    }

    fn get_snapshot(&self) -> StateSnapshot {
        StateSnapshot {
            width: 1,
            height: 1,
            pixels: Arc::new(RwLock::new(Vec::new())),
            custom_data: if self.fail_on_step && self.steps > 0 {
                vec![f64::NAN]
            } else {
                vec![self.steps as f64]
            },
            structured_data: None,
            sonification: crate::audio::SonificationFrame::silent(),
        }
    }

    fn get_steps_per_frame(&self) -> usize {
        self.speed.max(1)
    }

    fn is_finite_state(&self) -> bool {
        !(self.fail_on_step && self.steps > 0)
    }

    fn diagnostic_report(&self) -> Option<crate::framework::DiagnosticReport> {
        (self.fail_on_step && self.steps > 0).then(|| {
            crate::framework::DiagnosticReport::new(
                self.steps as f64,
                self.steps,
                "u",
                "Injected NaN worker fault",
            )
        })
    }
}

fn volumetric_mut(fw: &mut SimulationFramework) -> &mut VolumetricFieldStudioTool {
    fw.active_tool
        .as_mut()
        .unwrap()
        .as_any_mut()
        .unwrap()
        .downcast_mut::<VolumetricFieldStudioTool>()
        .unwrap()
}

#[test]
fn test_volumetric_ast_in_tool_recovery_clears_framework_and_refreshes_snapshot() {
    let ctx = egui::Context::default();
    let mut fw = SimulationFramework::new("quantum");
    assert!(fw.select_tool_by_name("VolumetricFieldStudioTool"));
    let tool = volumetric_mut(&mut fw);
    tool.config.source = FieldSourceMode::CustomImplicitAst;
    tool.set_custom_expression("x^2 + y^2 + z^2 - 0.5").unwrap();
    run_frame(&ctx, &mut fw, "quantum");
    assert!(!fw.is_diverged());

    // Trigger divergence with singular formula; input params remain valid/decoupled.
    let tool = volumetric_mut(&mut fw);
    tool.engine.diverged = true;
    tool.engine.diagnostic_report = Some(crate::framework::DiagnosticReport::new(
        0.0,
        1,
        "ast_field",
        "Singular 1/x evaluation",
    ));
    assert!(tool.has_finite_parameters());
    assert!(tool.runtime_divergence_status().is_some());
    run_frame(&ctx, &mut fw, "quantum");
    assert!(fw.is_diverged());
    assert!(fw.diagnostic_report().is_some());

    // Recover in-tool with a DIFFERENT valid expression; framework clears on the SAME frame.
    let tool = volumetric_mut(&mut fw);
    tool.set_custom_expression("x^2 + y^2 + z^2 - 0.35")
        .unwrap();
    assert!(!tool.engine.diverged && tool.engine.diagnostic_report.is_none());
    run_frame(&ctx, &mut fw, "quantum");
    assert!(!fw.is_diverged() && fw.diagnostic_report().is_none());

    // A subsequent divergence + Step Back must restore the post-recovery formula (0.35), not 0.5.
    volumetric_mut(&mut fw).engine.diverged = true;
    run_frame(&ctx, &mut fw, "quantum");
    assert!(fw.is_diverged());
    assert!(fw.rollback_step_back());
    assert!(!fw.is_diverged());
    assert_eq!(
        volumetric_mut(&mut fw).config.custom_expr,
        "x^2 + y^2 + z^2 - 0.35"
    );
}

#[test]
fn test_lenia_reseed_clears_diagnostic_and_framework_divergence() {
    let ctx = egui::Context::default();
    let mut fw = SimulationFramework::new("morphogenesis");
    assert!(fw.select_tool_by_name("LeniaTool"));
    run_frame(&ctx, &mut fw, "morphogenesis");
    assert!(!fw.is_diverged());

    {
        let tool = fw
            .active_tool
            .as_mut()
            .unwrap()
            .as_any_mut()
            .unwrap()
            .downcast_mut::<LeniaTool>()
            .unwrap();
        tool.diagnostic = Some(crate::framework::DiagnosticReport::new(
            1.0,
            10,
            "lenia_field",
            "Injected non-finite Lenia diagnostic",
        ));
        assert!(tool.has_finite_parameters());
        assert!(tool.runtime_divergence_status().is_some());
    }
    run_frame(&ctx, &mut fw, "morphogenesis");
    assert!(fw.is_diverged());

    {
        let tool = fw
            .active_tool
            .as_mut()
            .unwrap()
            .as_any_mut()
            .unwrap()
            .downcast_mut::<LeniaTool>()
            .unwrap();
        tool.reseed_current_genome();
        assert!(tool.diagnostic.is_none());
    }
    run_frame(&ctx, &mut fw, "morphogenesis");
    assert!(!fw.is_diverged());
    assert!(fw.diagnostic_report().is_none());
}

#[test]
fn test_simulation_controller_sync_or_recover_recovers_faulted_worker() {
    let mut worker = BackgroundWorker::new(FaultingTestRunner {
        fail_on_step: true,
        steps: 0,
        speed: 1,
    });
    let _ = worker.send_command(SimCommand::Step(1));
    for _ in 0..80 {
        let _ = worker.update();
        if worker.state() == SimWorkerState::Faulted {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(worker.state(), SimWorkerState::Faulted);

    let recovered = worker
        .sync_or_recover(Some(SimCommand::SetSpeed(3)), || FaultingTestRunner {
            fail_on_step: false,
            steps: 0,
            speed: 1,
        })
        .expect("sync_or_recover should succeed");
    assert!(recovered);
    assert_ne!(worker.state(), SimWorkerState::Faulted);
}

#[test]
fn test_recovery_unblocks_audio_and_resumes_challenge_evaluation() {
    let ctx = egui::Context::default();
    let mut fw = SimulationFramework::new("mri");
    assert!(fw.select_tool_by_name("MriTool"));
    run_frame(&ctx, &mut fw, "mri");
    assert!(!fw.is_diverged());

    fw.recovery.is_diverged = true;
    fw.recovery.diagnostic_report = Some(crate::framework::DiagnosticReport::new(
        0.0,
        1,
        "bloch",
        "Injected divergence",
    ));
    assert!(fw.is_diverged());

    run_frame(&ctx, &mut fw, "mri");
    assert!(!fw.is_diverged());
    assert!(fw.diagnostic_report().is_none());
    let frames = fw
        .active_tool
        .as_mut()
        .unwrap()
        .sample_sonification_frames(4);
    assert_eq!(frames.len(), 4);
}
