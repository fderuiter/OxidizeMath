#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::*;
use crate::accessibility::{all_announcements, clear_test_announcements};
use crate::framework::PlaybackTransport;
use eframe::egui;
use eframe::App;
use egui_plot::commands::{CommandMetadata, CommandRegistryData, CommandTrigger};

fn key_event(key: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

fn run_app_frame(
    ctx: &egui::Context,
    app: &mut MathExplorerApp,
    frame: &mut eframe::Frame,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1200.0, 800.0),
        )),
        events,
        ..Default::default()
    };
    gui_framework::headless::run(ctx, raw_input, |ctx| ctx.root_ui(|ui| app.ui(ui, frame)))
}

fn registered_commands(ctx: &egui::Context) -> Vec<CommandMetadata> {
    ctx.data(|d| {
        d.get_temp::<CommandRegistryData>(egui::Id::unique("CMD_REGISTRY"))
            .unwrap_or_default()
            .commands
    })
}

#[test]
fn test_app_state_backward_compatible_defaults_and_roundtrip() {
    let legacy_json = r#"{
        "selected_tab": 0,
        "selected_tab_name": null,
        "show_info": true,
        "show_warnings": true,
        "show_errors": true,
        "tab_states": {}
    }"#;
    let parsed: AppState = serde_json::from_str(legacy_json).expect("legacy AppState loads");
    assert!(parsed.character_shortcuts_enabled);
    assert_eq!(parsed.motion_preference, MotionPreference::System);

    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    clear_test_announcements();
    app.set_character_shortcuts_enabled(&ctx, false);
    app.set_motion_preference(&ctx, MotionPreference::Reduced);

    let announcements = all_announcements();
    assert!(announcements
        .iter()
        .any(|(m, p)| m == "Character shortcuts disabled" && p == "polite"));
    assert!(announcements
        .iter()
        .any(|(m, p)| m == "Motion preference set to Reduced" && p == "polite"));

    let saved = app.save_state_to_json();
    let mut restored = MathExplorerApp::default();
    restored.load_state_from_json(&saved);
    assert!(!restored.character_shortcuts_enabled);
    assert_eq!(restored.motion_preference, MotionPreference::Reduced);
}

#[test]
fn test_motion_preference_resolution() {
    assert!(!MotionPreference::System.is_reduced(false));
    assert!(MotionPreference::System.is_reduced(true));
    assert!(MotionPreference::Reduced.is_reduced(false));
    assert!(MotionPreference::Reduced.is_reduced(true));
    assert!(!MotionPreference::Full.is_reduced(false));
    assert!(!MotionPreference::Full.is_reduced(true));
}

#[test]
fn test_disabling_character_shortcuts_gates_questionmark_but_keeps_ctrl_slash() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();
    app.set_character_shortcuts_enabled(&ctx, false);

    let _ = run_app_frame(
        &ctx,
        &mut app,
        &mut frame,
        vec![key_event(egui::Key::Questionmark, egui::Modifiers::NONE)],
    );
    assert!(!app.show_help_menu());
    let cmds = registered_commands(&ctx);
    assert!(!cmds.iter().any(|c| {
        c.context == "Global"
            && c.name == "Keyboard Shortcuts"
            && c.trigger == CommandTrigger::Key(egui::Key::Questionmark)
    }));

    let mod_key = if cfg!(target_os = "macos") {
        egui::Modifiers::MAC_CMD
    } else {
        egui::Modifiers::CTRL
    };
    let _ = run_app_frame(
        &ctx,
        &mut app,
        &mut frame,
        vec![key_event(egui::Key::Slash, mod_key)],
    );
    assert!(app.show_help_menu());
}

#[test]
fn test_disabling_character_shortcuts_suppresses_playback_and_hides_badges() {
    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, false, MotionPreference::System);
    let timeline = crate::async_sim::TimelineMetadata {
        current_step: 5,
        min_step: 0,
        max_step: 10,
        stride: 2,
    };

    for key in [
        egui::Key::Space,
        egui::Key::Period,
        egui::Key::Comma,
        egui::Key::OpenBracket,
    ] {
        let mut action = None;
        let input = egui::RawInput {
            events: vec![key_event(key, egui::Modifiers::NONE)],
            ..Default::default()
        };
        let _ = gui_framework::headless::run(&ctx, input, |ctx| {
            ctx.data_mut(|d| {
                d.insert_temp(
                    egui::Id::unique("CMD_REGISTRY"),
                    CommandRegistryData::default(),
                );
            });
            ctx.root_ui(|root_ui| {
                egui::CentralPanel::default().show(root_ui, |ui| {
                    action = PlaybackTransport::in_thread("t", "Test", false)
                        .timeline(Some(timeline))
                        .show(ui);
                })
            });
        });
        assert_eq!(action, None, "Key {key:?} must not trigger when disabled");
        assert!(
            registered_commands(&ctx)
                .iter()
                .all(|c| c.context != "Simulation Playback"),
            "Single-key Simulation Playback badges must be hidden when disabled"
        );
        assert!(
            !crate::app::viewport::compare_sync::has_workspace_sync_key(&ctx),
            "Workspace compare sync must suppress {key:?} when character shortcuts are disabled"
        );
    }
}

fn run_animated_slider_frame(ctx: &egui::Context, value: &mut f64, salt: &str) -> egui::FullOutput {
    gui_framework::headless::run_central(
        ctx,
        egui::RawInput {
            predicted_dt: 0.05,
            ..Default::default()
        },
        |ui| {
            ui.add(
                crate::reflective_ui::AnimatedSlider::new(value, 0.0..=10.0)
                    .widget_id(salt)
                    .speed(2.0),
            );
        },
    )
}

#[test]
fn test_animated_slider_halts_when_reduced_motion_active() {
    let ctx = egui::Context::default();
    let mut value = 0.5_f64;
    let salt = "reduced_motion_slider";
    let id = egui::Id::unique(salt);

    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Full);
    crate::reflective_ui::slider::save_slider_state(
        &ctx,
        id,
        crate::reflective_ui::slider::AnimatedSliderState {
            playing: true,
            direction: 1.0,
            sweep_mode: crate::reflective_ui::slider::SweepMode::Oscillate,
        },
    );
    let _ = run_animated_slider_frame(&ctx, &mut value, salt);
    let after_full = value;
    assert!(after_full > 0.5);

    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);
    let _ = run_animated_slider_frame(&ctx, &mut value, salt);
    let out = run_animated_slider_frame(&ctx, &mut value, salt);
    assert!((value - after_full).abs() <= f64::EPSILON);
    assert!(!out.viewport_output[&egui::ViewportId::ROOT]
        .repaint_delay
        .is_zero());
}

#[cfg(feature = "physics")]
#[test]
fn test_turbulence_tool_playback_step_reset_and_reduced_motion_pause() {
    use crate::framework::InteractiveTool;
    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);
    let mut tool = crate::tabs::fluid_dynamics::turbulence::TurbulenceTool::default();

    let mut out = None;
    for _ in 0..3 {
        out = Some(gui_framework::headless::run_central(
            &ctx,
            egui::RawInput {
                predicted_dt: 0.05,
                ..Default::default()
            },
            |ui| tool.show_inside(ui),
        ));
    }
    assert!(
        tool.paused,
        "TurbulenceTool must open paused under reduced motion"
    );
    assert!((tool.time - 0.0).abs() <= f64::EPSILON);
    assert!(!out.unwrap().viewport_output[&egui::ViewportId::ROOT]
        .repaint_delay
        .is_zero());

    // Pressing Period steps deterministically while paused
    let _ = gui_framework::headless::run_central(
        &ctx,
        egui::RawInput {
            events: vec![key_event(egui::Key::Period, egui::Modifiers::NONE)],
            ..Default::default()
        },
        |ui| tool.show_inside(ui),
    );
    assert!(tool.paused);
    assert!((tool.time - 0.05).abs() < 1e-9);

    // Pressing Space resumes and advances time; Reset returns time to 0.0
    let _ = gui_framework::headless::run_central(
        &ctx,
        egui::RawInput {
            predicted_dt: 0.05,
            events: vec![key_event(egui::Key::Space, egui::Modifiers::NONE)],
            ..Default::default()
        },
        |ui| tool.show_inside(ui),
    );
    assert!(!tool.paused);
    assert!(tool.time > 0.05);

    // Dispatch Reset Simulation via CommandRegistry
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        egui_plot::commands::CommandRegistryData::dispatch(
            ctx,
            "Reset Simulation",
            "Simulation Playback",
        );
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| tool.show_inside(ui))
        });
    });
    assert!((tool.time - 0.0).abs() <= f64::EPSILON);
}

#[cfg(feature = "pure_math")]
#[test]
fn test_chladni_wave_tank_starts_paused_under_reduced_motion() {
    use crate::framework::InteractiveTool;
    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);
    let mut tool = crate::tabs::analysis::chladni_wave_tank::ChladniWaveTankTool::default();

    let mut out = None;
    for _ in 0..3 {
        out = Some(gui_framework::headless::run_central(
            &ctx,
            egui::RawInput::default(),
            |ui| tool.show_inside(ui),
        ));
    }
    assert!(!out.unwrap().viewport_output[&egui::ViewportId::ROOT]
        .repaint_delay
        .is_zero());
}

#[cfg(feature = "physics")]
#[test]
fn test_abelian_sandpile_starts_paused_under_reduced_motion() {
    use crate::framework::InteractiveTool;
    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);
    let mut tool = crate::tabs::solid_state::sandpile::AbelianSandpileStudio::default();

    let mut out = None;
    for _ in 0..3 {
        out = Some(gui_framework::headless::run_central(
            &ctx,
            egui::RawInput::default(),
            |ui| tool.show_inside(ui),
        ));
    }
    assert!(tool.paused);
    assert!(!out.unwrap().viewport_output[&egui::ViewportId::ROOT]
        .repaint_delay
        .is_zero());
}

#[cfg(all(feature = "physics", not(target_arch = "wasm32")))]
#[test]
fn test_render_turbulence_and_shortcuts_modal_png() {
    use crate::framework::InteractiveTool;
    let mut tool = crate::tabs::fluid_dynamics::turbulence::TurbulenceTool::default();
    let paused_path = std::env::temp_dir().join("turbulence_paused_controls.png");
    crate::test_rasterizer::render_ui_to_png(ThemeMode::Dark, [1280, 800], &paused_path, |ui| {
        let ctx = ui.ctx().clone();
        theme::publish_input_and_motion_preferences(&ctx, false, MotionPreference::Reduced);
        tool.show_inside(ui);
    });
    assert!(tool.paused);

    let mut show_help = true;
    let mut shortcuts_enabled = false;
    let mut motion_pref = MotionPreference::Reduced;
    let modal_path = std::env::temp_dir().join("turbulence_shortcuts_reduced_motion.png");
    crate::test_rasterizer::render_ui_to_png(ThemeMode::Dark, [1280, 800], &modal_path, |ui| {
        let ctx = ui.ctx().clone();
        theme::publish_input_and_motion_preferences(&ctx, shortcuts_enabled, motion_pref);
        ctx.data_mut(|d| {
            let mut reg = CommandRegistryData::default();
            reg.commands.push(CommandMetadata {
                name: "Keyboard Shortcuts".into(),
                description: "Open or close keyboard shortcuts reference".into(),
                context: "Global".into(),
                trigger: CommandTrigger::Shortcut(egui::Modifiers::CTRL, egui::Key::Slash),
                desktop_only: false,
            });
            reg.commands.push(CommandMetadata {
                name: "Command Palette".into(),
                description: "Search modules and simulation actions".into(),
                context: "Global".into(),
                trigger: CommandTrigger::Shortcut(egui::Modifiers::CTRL, egui::Key::K),
                desktop_only: false,
            });
            d.insert_temp(egui::Id::unique("CMD_REGISTRY"), reg);
        });
        tool.show_inside(ui);
        ui_panels::render_help_window_with_preferences(
            &ctx,
            &mut show_help,
            &mut shortcuts_enabled,
            &mut motion_pref,
        );
    });
}

#[cfg(feature = "biology")]
#[test]
fn test_morphogenesis_reduced_motion_gates_initial_start() {
    use crate::async_sim::SimWorkerState;
    use crate::framework::InteractiveTool;

    let reduced_ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&reduced_ctx, true, MotionPreference::Reduced);
    let mut reduced_tool = crate::tabs::morphogenesis::MorphogenesisTool::default();
    assert!(reduced_tool.pending_initial_start);
    assert_eq!(reduced_tool.worker.state(), SimWorkerState::Ready);
    let _ = gui_framework::headless::run_central(&reduced_ctx, egui::RawInput::default(), |ui| {
        reduced_tool.show_inside(ui)
    });
    assert!(!reduced_tool.pending_initial_start);
    assert_eq!(reduced_tool.worker.state(), SimWorkerState::Ready);

    let full_ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&full_ctx, true, MotionPreference::Full);
    let mut full_tool = crate::tabs::morphogenesis::MorphogenesisTool::default();
    let _ = gui_framework::headless::run_central(&full_ctx, egui::RawInput::default(), |ui| {
        full_tool.show_inside(ui)
    });
    assert!(!full_tool.pending_initial_start);
    assert_eq!(full_tool.worker.state(), SimWorkerState::Running);
}

#[cfg(feature = "physics")]
#[test]
fn test_optics_wave_reduced_motion_gates_initial_start() {
    use crate::async_sim::SimWorkerState;
    use crate::framework::InteractiveTool;

    let reduced_ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&reduced_ctx, true, MotionPreference::Reduced);
    let mut reduced_tool = crate::tabs::optics_waves::OpticsWaveTool::default();
    assert!(reduced_tool.pending_initial_start);
    assert_eq!(reduced_tool.worker.state(), SimWorkerState::Ready);
    let _ = gui_framework::headless::run_central(&reduced_ctx, egui::RawInput::default(), |ui| {
        reduced_tool.show_inside(ui)
    });
    assert!(!reduced_tool.pending_initial_start);
    assert_eq!(reduced_tool.worker.state(), SimWorkerState::Ready);

    let full_ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&full_ctx, true, MotionPreference::Full);
    let mut full_tool = crate::tabs::optics_waves::OpticsWaveTool::default();
    let _ = gui_framework::headless::run_central(&full_ctx, egui::RawInput::default(), |ui| {
        full_tool.show_inside(ui)
    });
    assert!(!full_tool.pending_initial_start);
    assert_eq!(full_tool.worker.state(), SimWorkerState::Running);
}

#[cfg(feature = "physics")]
#[test]
fn test_turbulence_tool_pauses_on_mid_session_reduced_motion_toggle() {
    use crate::framework::InteractiveTool;

    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Full);
    let mut tool = crate::tabs::fluid_dynamics::turbulence::TurbulenceTool::default();

    let _ = gui_framework::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        tool.show_inside(ui)
    });
    assert!(!tool.paused);

    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);
    for _ in 0..2 {
        let _ = gui_framework::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
            tool.show_inside(ui)
        });
    }
    assert!(tool.paused);
}
