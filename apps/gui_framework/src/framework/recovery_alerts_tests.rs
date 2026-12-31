#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::framework::InteractiveToolExt;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use eframe::egui;
use oxidizemath::scientific_metadata::theory::TheoryDescribable;

use super::recovery::{
    render_recovery_banner, render_state_guard_banner, DiagnosticReport, RecoveryAction,
};
use super::{InteractiveTool, SimulationFramework};

struct MockFaultState {
    report: Option<DiagnosticReport>,
    recovered_count: usize,
}

struct MockDivergingTool {
    state: Arc<Mutex<MockFaultState>>,
}

impl MockDivergingTool {
    fn new(state: Arc<Mutex<MockFaultState>>) -> Self {
        Self { state }
    }
}

impl TheoryDescribable for MockDivergingTool {
    fn theory_description(&self) -> String {
        "Mock diverging simulation tool".to_string()
    }

    fn phonetic_description(&self) -> String {
        "Mock diverging simulation tool".to_string()
    }

    fn theory_citation(&self) -> String {
        "Test fixture (2026)".to_string()
    }

    fn available_descriptions(&self) -> HashMap<String, String> {
        HashMap::from([("default".to_string(), "Mock tool".to_string())])
    }
}

impl InteractiveTool for MockDivergingTool {
    fn name(&self) -> &'static str {
        "MockDivergingTool"
    }

    fn theory(&self) -> &dyn TheoryDescribable {
        self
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

impl crate::framework::ToolCapabilitiesMut for MockDivergingTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for MockDivergingTool {
    fn runtime_divergence_status(&self) -> Option<DiagnosticReport> {
        self.state.lock().unwrap().report.clone()
    }

    fn apply_runtime_recovery(&mut self, _action: RecoveryAction) -> bool {
        let mut guard = self.state.lock().unwrap();
        guard.report = None;
        guard.recovered_count += 1;
        true
    }

    fn save_state(&self) -> Option<String> {
        Some(r#"{"dt": 0.01}"#.to_string())
    }

    fn try_load_state(&mut self, _state: &str) -> Result<(), crate::GuiError> {
        self.state.lock().unwrap().report = None;
        Ok(())
    }

    fn clamp_parameters(&mut self) -> bool {
        self.state.lock().unwrap().report = None;
        true
    }
}

fn test_screen_input(events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        events,
        ..Default::default()
    }
}

fn find_alert_node(
    out: &egui::FullOutput,
    needle: &str,
) -> Option<(egui::accesskit::Role, egui::accesskit::Live, bool, String)> {
    let ak = out.platform_output.accesskit_update.as_ref()?;
    for (_, node) in &ak.nodes {
        let label = node.label().unwrap_or_default();
        if node.role() == egui::accesskit::Role::Alert && label.contains(needle) {
            return Some((
                node.role(),
                node.live().unwrap_or(egui::accesskit::Live::Off),
                node.is_live_atomic(),
                label.to_string(),
            ));
        }
    }
    None
}

fn find_button_center(out: &egui::FullOutput, label_needle: &str) -> Option<egui::Pos2> {
    let ak = out.platform_output.accesskit_update.as_ref()?;
    for (_, node) in &ak.nodes {
        if node.role() == egui::accesskit::Role::Button
            && node.label().unwrap_or_default().contains(label_needle)
        {
            if let Some(bounds) = node.bounds() {
                return Some(egui::pos2(
                    ((bounds.x0 + bounds.x1) * 0.5) as f32,
                    ((bounds.y0 + bounds.y1) * 0.5) as f32,
                ));
            }
        }
    }
    None
}

fn click_events(pos: egui::Pos2) -> Vec<egui::Event> {
    vec![
        egui::Event::PointerMoved(pos),
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ]
}

fn make_mock_framework(state: Arc<Mutex<MockFaultState>>) -> SimulationFramework {
    let mut fw = SimulationFramework::new("test_alerts");
    let tool = MockDivergingTool::new(state);
    *fw.baseline_tool_state_mut() = tool.save_state();
    fw.active_tool = Some(Box::new(tool));
    fw.cache_valid_snapshot();
    fw
}

#[test]
fn test_recovery_banners_expose_accesskit_alert_role_and_context() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let report = DiagnosticReport::new(1.25, 42, "velocity_x", "Velocity diverged to NaN.");

    let out_guard = crate::headless::run_central(&ctx, test_screen_input(Vec::new()), |ui| {
        let _ = render_state_guard_banner(ui, Some(&report), true);
    });
    let (role, live, atomic, label) =
        find_alert_node(&out_guard, "Solver Divergence Warning").expect("state guard alert node");
    assert_eq!(role, egui::accesskit::Role::Alert);
    assert_eq!(live, egui::accesskit::Live::Assertive);
    assert!(atomic);
    assert!(label.contains("velocity_x"));
    assert!(label.contains("42"));

    let out_recovery = crate::headless::run_central(&ctx, test_screen_input(Vec::new()), |ui| {
        let _ = render_recovery_banner(ui, Some(&report));
    });
    let (role, live, atomic, label) =
        find_alert_node(&out_recovery, "Solver Divergence Warning").expect("recovery alert node");
    assert_eq!(role, egui::accesskit::Role::Alert);
    assert_eq!(live, egui::accesskit::Live::Assertive);
    assert!(atomic);
    assert!(label.contains("1.2500s"));
    assert!(label.contains("velocity_x"));
}

#[test]
fn test_framework_divergence_dedup_report_change_and_passive_recovery() {
    crate::audio::reset_audio_controller_for_test();
    crate::accessibility::clear_test_announcements();
    let ctx = egui::Context::default();
    let shared = Arc::new(Mutex::new(MockFaultState {
        report: None,
        recovered_count: 0,
    }));
    let mut fw = make_mock_framework(Arc::clone(&shared));

    let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
    assert!(crate::accessibility::all_announcements().is_empty());

    // Healthy -> diverged emits exactly one assertive announcement (no muted audio polite duplicate).
    shared.lock().unwrap().report = Some(DiagnosticReport::new(
        2.5,
        17,
        "pressure",
        "Pressure exploded to Inf.",
    ));
    let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
    assert!(fw.is_diverged());
    let msgs = crate::accessibility::all_announcements();
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].1, "assertive");
    assert!(msgs[0].0.contains("pressure"));
    assert!(msgs[0].0.contains("17"));

    // Steady-state diverged frames emit zero duplicates.
    let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
    let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
    assert_eq!(crate::accessibility::all_announcements().len(), 1);

    // Changing DiagnosticReport to a worker fault emits a new assertive alert distinguishing worker fault.
    shared.lock().unwrap().report = Some(DiagnosticReport::new(
        0.0,
        0,
        "worker",
        "Background simulation worker faulted or disconnected.",
    ));
    let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
    let msgs = crate::accessibility::all_announcements();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[1].1, "assertive");
    assert!(msgs[1].0.to_lowercase().contains("worker"));

    // Passive recovery via valid edit emits one polite recovery confirmation.
    shared.lock().unwrap().report = None;
    let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
    assert!(!fw.is_diverged());
    let msgs = crate::accessibility::all_announcements();
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[2].1, "polite");
    assert!(msgs[2].0.to_lowercase().contains("recovered"));
}

#[test]
fn test_framework_banner_recovery_actions_announce_politely() {
    crate::audio::reset_audio_controller_for_test();
    let cases = [
        ("Step Back", "stepped back"),
        ("Auto-scale Step Size", "auto-scaled"),
        ("Clamp Instability", "clamped"),
        ("Reset All Parameters", "reset"),
    ];
    for (button_label, expected_substr) in cases {
        crate::accessibility::clear_test_announcements();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let shared = Arc::new(Mutex::new(MockFaultState {
            report: None,
            recovered_count: 0,
        }));
        let mut fw = make_mock_framework(Arc::clone(&shared));
        let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));

        shared.lock().unwrap().report =
            Some(DiagnosticReport::new(0.5, 5, "phi", "Diverged phi field."));
        let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
        let _ = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
        let out = crate::headless::run(&ctx, test_screen_input(Vec::new()), |c| fw.show(c, "test"));
        let center = find_button_center(&out, button_label)
            .unwrap_or_else(|| panic!("expected button {button_label}"));

        crate::accessibility::clear_test_announcements();
        let _ = crate::headless::run(&ctx, test_screen_input(click_events(center)), |c| {
            fw.show(c, "test");
        });
        assert!(!fw.is_diverged(), "action {button_label} should recover");
        let msgs = crate::accessibility::all_announcements();
        assert_eq!(
            msgs.len(),
            1,
            "expected 1 polite recovery for {button_label}"
        );
        assert_eq!(msgs[0].1, "polite");
        assert!(
            msgs[0].0.to_lowercase().contains(expected_substr),
            "unexpected recovery text {:?} for {button_label}",
            msgs[0].0
        );
    }
}

#[test]
fn test_audio_notify_solver_diverged_skips_polite_notice_when_already_muted() {
    crate::audio::reset_audio_controller_for_test();
    crate::accessibility::clear_test_announcements();

    // Audio starts muted: notify_solver_diverged must not emit a polite notice.
    assert!(crate::audio::snapshot_ui_state().muted);
    crate::audio::notify_solver_diverged();
    assert!(crate::accessibility::all_announcements().is_empty());

    // When audio is active, notify_solver_diverged mutes and announces suspension politely.
    crate::audio::toggle_mute_from_user_gesture();
    assert!(!crate::audio::snapshot_ui_state().muted);
    crate::accessibility::clear_test_announcements();
    crate::audio::notify_solver_diverged();
    assert!(crate::audio::snapshot_ui_state().muted);
    let msgs = crate::accessibility::all_announcements();
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].1, "polite");
    assert!(msgs[0].0.contains("suspended cleanly"));
}
