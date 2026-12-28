use crate::accessibility::{
    all_announcements, clear_test_announcements, sync_context_live_messages, with_live_region,
};
#[cfg(feature = "pure_math")]
use crate::framework::InteractiveToolExt;
use crate::framework::{InteractiveTool, PlaybackAction, PlaybackTransport, SimulationFramework};
use crate::reflective_ui::AnimatedSlider;
use eframe::egui;
use oxidizemath::scientific_metadata::theory::TheoryDescribable;

struct MockStatusTheory;

impl TheoryDescribable for MockStatusTheory {
    fn theory_description(&self) -> String {
        "Mock status theory".to_string()
    }

    fn phonetic_description(&self) -> String {
        "Mock status theory".to_string()
    }

    fn theory_citation(&self) -> String {
        "Test (2026)".to_string()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

struct MockResetTool {
    theory: MockStatusTheory,
}

impl InteractiveTool for MockResetTool {
    fn name(&self) -> &'static str {
        "Mock Reset Solver"
    }

    fn theory(&self) -> &dyn TheoryDescribable {
        &self.theory
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for MockResetTool {
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolExporter for MockResetTool {
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![("Series".to_string(), vec![[0.0, 1.0], [1.0, 2.0]])]
    }
}

fn active_polite_slot() -> String {
    with_live_region(|r| r.slots[r.active_slot].clone())
}

fn input_with(hover: Option<egui::Pos2>, events: Vec<egui::Event>, dt: f32) -> egui::RawInput {
    let mut evs = events;
    if let Some(pos) = hover {
        evs.insert(0, egui::Event::PointerMoved(pos));
    }
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        focused: true,
        predicted_dt: dt,
        events: evs,
        ..Default::default()
    }
}

fn key_press(key: egui::Key, modifiers: egui::Modifiers) -> Vec<egui::Event> {
    vec![egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }]
}

fn find_ak_node_by_role(
    output: &egui::FullOutput,
    role: egui::accesskit::Role,
    label_substr: &str,
) -> (egui::accesskit::NodeId, egui::Pos2) {
    let ak = output
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit update expected");
    ak.nodes
        .iter()
        .find_map(|(id, node)| {
            let label = node.label().unwrap_or("");
            (node.role() == role && label.contains(label_substr))
                .then(|| {
                    node.bounds().map(|b| {
                        (
                            *id,
                            egui::pos2(((b.x0 + b.x1) * 0.5) as f32, ((b.y0 + b.y1) * 0.5) as f32),
                        )
                    })
                })
                .flatten()
        })
        .unwrap_or_else(|| panic!("Node '{label_substr}' must exist"))
}

fn focus_ak_node_events(target: egui::accesskit::NodeId) -> Vec<egui::Event> {
    vec![egui::Event::AccessKitActionRequest(
        egui::accesskit::ActionRequest {
            action: egui::accesskit::Action::Focus,
            target_tree: eframe::egui::accesskit::TreeId::ROOT,
            target_node: target,
            data: None,
        },
    )]
}

fn run_reset_fw_frame(
    ctx: &egui::Context,
    fw: &mut SimulationFramework,
    hover: Option<egui::Pos2>,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    gui_framework::headless::run(ctx, input_with(hover, events, 1.0 / 60.0), |ctx| {
        sync_context_live_messages(ctx, true);
        fw.show(ctx, "reset_status_fw");
        sync_context_live_messages(ctx, false);
    })
}

#[test]
fn test_reset_parameters_preserves_status_across_hovered_and_focused_repaints() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    clear_test_announcements();

    let mut fw = SimulationFramework::new("__a11y_reset_status_test__");
    fw.active_tool = Some(Box::new(MockResetTool {
        theory: MockStatusTheory,
    }));

    let out0 = run_reset_fw_frame(&ctx, &mut fw, None, Vec::new());
    let (ak_id, center) =
        find_ak_node_by_role(&out0, egui::accesskit::Role::Button, "Reset Parameters");
    let _ = run_reset_fw_frame(&ctx, &mut fw, Some(center), focus_ak_node_events(ak_id));

    clear_test_announcements();
    let _ = run_reset_fw_frame(
        &ctx,
        &mut fw,
        Some(center),
        key_press(egui::Key::Enter, egui::Modifiers::NONE),
    );
    assert_eq!(
        active_polite_slot(),
        "Parameters reset to baseline defaults"
    );

    for _ in 0..15 {
        let _ = run_reset_fw_frame(&ctx, &mut fw, Some(center), Vec::new());
        assert_eq!(
            active_polite_slot(),
            "Parameters reset to baseline defaults",
            "Reset Parameters status must survive 60 Hz repaints while focused and hovered"
        );
    }
    assert_eq!(
        all_announcements(),
        vec![(
            "Parameters reset to baseline defaults".to_string(),
            "polite".to_string()
        )]
    );
}

fn run_transport_ui(
    ctx: &egui::Context,
    is_playing: &mut bool,
    hover: Option<egui::Pos2>,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    gui_framework::headless::run(ctx, input_with(hover, events, 1.0 / 60.0), |ctx| {
        sync_context_live_messages(ctx, true);
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                let action = PlaybackTransport::in_thread("a11y_transport", "SIR", *is_playing)
                    .can_step(true)
                    .can_reset(true)
                    .show(ui);
                match action {
                    Some(PlaybackAction::Play) => *is_playing = true,
                    Some(PlaybackAction::Pause) => *is_playing = false,
                    _ => {}
                }
            })
        });
        sync_context_live_messages(ctx, false);
    })
}

fn activate_and_assert_transport_status(
    ctx: &egui::Context,
    is_playing: &mut bool,
    target: (egui::accesskit::NodeId, egui::Pos2),
    expected_status: &str,
) {
    let (ak_id, pos) = target;
    let _ = run_transport_ui(ctx, is_playing, Some(pos), focus_ak_node_events(ak_id));
    let _ = run_transport_ui(
        ctx,
        is_playing,
        Some(pos),
        key_press(egui::Key::Enter, egui::Modifiers::NONE),
    );
    for _ in 0..12 {
        let _ = run_transport_ui(ctx, is_playing, Some(pos), Vec::new());
        assert_eq!(active_polite_slot(), expected_status);
    }
}

#[test]
fn test_playback_transport_preserves_play_pause_step_reset_across_repaints() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    clear_test_announcements();
    let mut is_playing = false;

    let out0 = run_transport_ui(&ctx, &mut is_playing, None, Vec::new());
    let play = find_ak_node_by_role(&out0, egui::accesskit::Role::Button, "Play SIR simulation");
    let step = find_ak_node_by_role(
        &out0,
        egui::accesskit::Role::Button,
        "Step SIR simulation forward",
    );
    let reset = find_ak_node_by_role(&out0, egui::accesskit::Role::Button, "Reset SIR simulation");

    activate_and_assert_transport_status(&ctx, &mut is_playing, play, "Playing SIR simulation");
    assert!(is_playing);
    activate_and_assert_transport_status(&ctx, &mut is_playing, play, "Paused SIR simulation");
    assert!(!is_playing);
    activate_and_assert_transport_status(
        &ctx,
        &mut is_playing,
        step,
        "Stepped SIR simulation — step completed",
    );
    activate_and_assert_transport_status(&ctx, &mut is_playing, reset, "Reset SIR simulation");
}

fn run_animated_slider_ui(
    ctx: &egui::Context,
    val: &mut f64,
    hover: Option<egui::Pos2>,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    gui_framework::headless::run(ctx, input_with(hover, events, 1.0 / 60.0), |ctx| {
        crate::reflective_ui::slider::reset_frame_sweep_flags(ctx);
        sync_context_live_messages(ctx, true);
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                ui.add(AnimatedSlider::new(val, 0.0..=10.0).text("damping"));
            })
        });
        sync_context_live_messages(ctx, false);
    })
}

#[test]
fn test_animated_slider_preserves_play_status_across_sweep_repaints() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    clear_test_announcements();
    let mut val = 2.0_f64;

    let out0 = run_animated_slider_ui(&ctx, &mut val, None, Vec::new());
    let (play_ak, play_pos) = find_ak_node_by_role(
        &out0,
        egui::accesskit::Role::Button,
        "Play animation for damping",
    );
    let _ = run_animated_slider_ui(
        &ctx,
        &mut val,
        Some(play_pos),
        focus_ak_node_events(play_ak),
    );

    clear_test_announcements();
    let _ = run_animated_slider_ui(
        &ctx,
        &mut val,
        Some(play_pos),
        key_press(egui::Key::Enter, egui::Modifiers::NONE),
    );
    assert_eq!(active_polite_slot(), "Play animation for damping");

    for _ in 0..15 {
        let _ = run_animated_slider_ui(&ctx, &mut val, Some(play_pos), Vec::new());
        assert_eq!(active_polite_slot(), "Play animation for damping");
    }
    assert!(val > 2.0, "Sweep animation should advance slider value");
    assert_eq!(
        all_announcements(),
        vec![(
            "Play animation for damping".to_string(),
            "polite".to_string()
        )]
    );
}

#[cfg(feature = "pure_math")]
fn run_algo_canvas_frame(
    ctx: &egui::Context,
    tool: &mut crate::tabs::graph_theory::algorithm_visualizer::AlgorithmVisualizerTool,
    hover: Option<egui::Pos2>,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    gui_framework::headless::run(ctx, input_with(hover, events, 1.0 / 60.0), |ctx| {
        sync_context_live_messages(ctx, true);
        tool.show(ctx);
        sync_context_live_messages(ctx, false);
    })
}

#[cfg(feature = "pure_math")]
#[test]
fn test_algorithm_visualizer_canvas_preserves_node_announcements_across_repaints() {
    use crate::tabs::graph_theory::algorithm_visualizer::AlgorithmVisualizerTool;

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    clear_test_announcements();
    let mut tool = AlgorithmVisualizerTool::default();

    let out0 = run_algo_canvas_frame(&ctx, &mut tool, None, Vec::new());
    let (canvas_ak, canvas_pos) = find_ak_node_by_role(
        &out0,
        egui::accesskit::Role::GraphicsDocument,
        "Graph Theory Algorithm Visualization",
    );
    let _ = run_algo_canvas_frame(
        &ctx,
        &mut tool,
        Some(canvas_pos),
        focus_ak_node_events(canvas_ak),
    );
    let _ = run_algo_canvas_frame(&ctx, &mut tool, Some(canvas_pos), Vec::new());

    clear_test_announcements();
    let _ = run_algo_canvas_frame(
        &ctx,
        &mut tool,
        Some(canvas_pos),
        key_press(egui::Key::ArrowRight, egui::Modifiers::NONE),
    );
    let expected_focus = active_polite_slot();
    assert!(expected_focus.starts_with("Focused Node "));
    for _ in 0..10 {
        let _ = run_algo_canvas_frame(&ctx, &mut tool, Some(canvas_pos), Vec::new());
        assert_eq!(active_polite_slot(), expected_focus);
    }

    let _ = run_algo_canvas_frame(
        &ctx,
        &mut tool,
        Some(canvas_pos),
        key_press(egui::Key::Enter, egui::Modifiers::NONE),
    );
    let expected_start = active_polite_slot();
    assert!(expected_start.starts_with("Start node set to Node "));
    for _ in 0..10 {
        let _ = run_algo_canvas_frame(&ctx, &mut tool, Some(canvas_pos), Vec::new());
        assert_eq!(active_polite_slot(), expected_start);
    }
}

fn run_app_shortcut_frame(
    ctx: &egui::Context,
    app: &mut crate::app::MathExplorerApp,
    frame: &mut eframe::Frame,
    hover: Option<egui::Pos2>,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    use eframe::App as _;
    gui_framework::headless::run(ctx, input_with(hover, events, 1.0 / 60.0), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, frame));
    })
}

#[test]
fn test_global_shortcuts_ctrl_z_f6_and_ctrl_shift_d_preserve_status_under_active_tooltips() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    clear_test_announcements();

    let mut app = crate::app::MathExplorerApp::default();
    app.set_layout(crate::app::ViewportLayout::SplitHorizontal);
    let mut frame = eframe::Frame::_new_kittest();
    let cmd = if cfg!(target_os = "macos") {
        egui::Modifiers::MAC_CMD
    } else {
        egui::Modifiers::CTRL
    };

    let _ = run_app_shortcut_frame(&ctx, &mut app, &mut frame, None, Vec::new());
    app.split_ratio = 0.52;
    let out_ready = run_app_shortcut_frame(&ctx, &mut app, &mut frame, None, Vec::new());
    assert!(app.can_undo());

    let (_, probe_pos) = find_ak_node_by_role(&out_ready, egui::accesskit::Role::Button, "Undo");
    let _ = run_app_shortcut_frame(&ctx, &mut app, &mut frame, Some(probe_pos), Vec::new());

    let _ = run_app_shortcut_frame(
        &ctx,
        &mut app,
        &mut frame,
        Some(probe_pos),
        key_press(egui::Key::F6, egui::Modifiers::NONE),
    );
    let f6_msg = active_polite_slot();
    assert!(
        f6_msg.starts_with("Focused ") && f6_msg.contains("(Pane 2 of 2)"),
        "Unexpected F6 announcement: {f6_msg}"
    );
    for _ in 0..5 {
        let _ = run_app_shortcut_frame(&ctx, &mut app, &mut frame, Some(probe_pos), Vec::new());
        assert_eq!(active_polite_slot(), f6_msg);
    }

    let _ = run_app_shortcut_frame(
        &ctx,
        &mut app,
        &mut frame,
        Some(probe_pos),
        key_press(egui::Key::D, cmd | egui::Modifiers::SHIFT),
    );
    for _ in 0..5 {
        let _ = run_app_shortcut_frame(&ctx, &mut app, &mut frame, Some(probe_pos), Vec::new());
        assert_eq!(active_polite_slot(), "Issues & Diagnostics panel opened");
    }

    let _ = run_app_shortcut_frame(
        &ctx,
        &mut app,
        &mut frame,
        Some(probe_pos),
        key_press(egui::Key::Z, cmd),
    );
    for _ in 0..5 {
        let _ = run_app_shortcut_frame(&ctx, &mut app, &mut frame, Some(probe_pos), Vec::new());
        assert_eq!(active_polite_slot(), "Action executed: Undo");
    }
}
