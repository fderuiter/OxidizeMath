use super::playback::{PlaybackAction, PlaybackTransport};
use super::InputMode;
use crate::accessibility::{all_announcements, clear_test_announcements};
use crate::async_sim::SimWorkerState;
use eframe::egui;

fn key_input(key: egui::Key) -> egui::RawInput {
    egui::RawInput {
        events: vec![egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    }
}

#[test]
fn test_space_and_period_shortcuts_when_paused_and_running() {
    clear_test_announcements();
    let ctx = egui::Context::default();

    let mut action = None;
    let _ = crate::headless::run_central(&ctx, key_input(egui::Key::Period), |ui| {
        action =
            PlaybackTransport::from_worker_state("wave", "Wave Simulator", SimWorkerState::Ready)
                .show(ui);
    });
    assert_eq!(action, Some(PlaybackAction::Step));

    let mut running_step = None;
    let _ = crate::headless::run_central(&ctx, key_input(egui::Key::Period), |ui| {
        running_step =
            PlaybackTransport::from_worker_state("wave", "Wave Simulator", SimWorkerState::Running)
                .show(ui);
    });
    assert_eq!(running_step, None);

    let mut toggle = None;
    let _ = crate::headless::run_central(&ctx, key_input(egui::Key::Space), |ui| {
        toggle =
            PlaybackTransport::from_worker_state("wave", "Wave Simulator", SimWorkerState::Running)
                .show(ui);
    });
    assert_eq!(toggle, Some(PlaybackAction::Pause));
}

#[test]
fn test_shortcuts_suppressed_when_wants_keyboard_input() {
    let ctx = egui::Context::default();
    let mut text = String::from("x^2");

    // Frame 1: focus the text input
    let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        let _ = PlaybackTransport::in_thread("spin", "Spin Visualizer", false).show(ui);
        let resp = ui.add(egui::TextEdit::singleline(&mut text));
        resp.request_focus();
    });

    // Frame 2: press Space and Period while text input has focus
    let mut space_action = None;
    let _ = crate::headless::run_central(&ctx, key_input(egui::Key::Space), |ui| {
        assert!(ctx.egui_wants_keyboard_input());
        space_action = PlaybackTransport::in_thread("spin", "Spin Visualizer", false).show(ui);
        let _ = ui.add(egui::TextEdit::singleline(&mut text));
    });
    assert_eq!(space_action, None);

    let mut period_action = None;
    let _ = crate::headless::run_central(&ctx, key_input(egui::Key::Period), |ui| {
        assert!(ctx.egui_wants_keyboard_input());
        period_action = PlaybackTransport::in_thread("spin", "Spin Visualizer", false).show(ui);
        let _ = ui.add(egui::TextEdit::singleline(&mut text));
    });
    assert_eq!(period_action, None);
}

#[test]
fn test_step_disabled_in_invalid_worker_states() {
    let ctx = egui::Context::default();
    for invalid_state in [
        SimWorkerState::Running,
        SimWorkerState::Stepping,
        SimWorkerState::Faulted,
        SimWorkerState::Terminated,
        SimWorkerState::Uninitialized,
    ] {
        let mut action = None;
        let _ = crate::headless::run_central(&ctx, key_input(egui::Key::Period), |ui| {
            action =
                PlaybackTransport::from_worker_state("sim", "Test Sim", invalid_state).show(ui);
        });
        assert_eq!(
            action, None,
            "Step must be disabled in worker state {invalid_state}"
        );
    }
}

#[test]
fn test_touch_mode_enforces_44px_minimum_button_targets() {
    let ctx = egui::Context::default();
    ctx.data_mut(|d| {
        d.insert_temp(egui::Id::unique("INPUT_MODE"), InputMode::Touch);
    });

    let mut transport_rect = egui::Rect::NOTHING;
    let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        let scoped = ui.scope(|ui| {
            let _ = PlaybackTransport::in_thread("touch_sim", "Touch Sim", false).show(ui);
        });
        transport_rect = scoped.response.rect;
    });

    assert!(
        transport_rect.height() >= 44.0,
        "Expected >= 44.0 logical px touch height, got {}",
        transport_rect.height()
    );
    assert!(
        transport_rect.width() >= 44.0 * 3.0,
        "Expected >= 132.0 logical px combined width for 3 touch buttons, got {}",
        transport_rect.width()
    );
}

fn show_escape_transport(ctx: &egui::Context, input: egui::RawInput) {
    let _ = crate::headless::run_central(ctx, input, |ui| {
        let _ = PlaybackTransport::in_thread("esc_sim", "Escape Sim", false).show(ui);
    });
}

#[test]
fn test_accessible_hover_escape_dismisses_tooltip() {
    let ctx = egui::Context::default();
    let screen = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(800.0, 600.0),
    ));

    // Frame 1: initial render + Tab to focus the first transport button (Play)
    show_escape_transport(
        &ctx,
        egui::RawInput {
            screen_rect: screen,
            ..Default::default()
        },
    );
    clear_test_announcements();
    let mut tab_input = key_input(egui::Key::Tab);
    tab_input.screen_rect = screen;
    show_escape_transport(&ctx, tab_input);
    assert!(
        all_announcements()
            .iter()
            .any(|(msg, _)| msg.contains("Play Escape Sim")),
        "Focused/hovered play button must announce its tooltip on focus entry"
    );
    // Subsequent focused frame must not re-announce the same tooltip
    clear_test_announcements();
    show_escape_transport(
        &ctx,
        egui::RawInput {
            screen_rect: screen,
            ..Default::default()
        },
    );
    assert!(
        all_announcements().is_empty(),
        "Sustained focus frame must not repeat tooltip speech"
    );

    // Next frame: press Escape while focused -> tooltip dismissed and not re-announced
    clear_test_announcements();
    let mut esc_input = key_input(egui::Key::Escape);
    esc_input.screen_rect = screen;
    show_escape_transport(&ctx, esc_input);
    assert!(
        all_announcements().is_empty(),
        "Pressing Escape while active must dismiss tooltip announcements"
    );
}

#[test]
fn test_widget_info_and_polite_announcements() {
    clear_test_announcements();
    let ctx = egui::Context::default();
    let mut base_id = egui::Id::NULL;

    let _ = crate::headless::run_central(&ctx, key_input(egui::Key::Period), |ui| {
        base_id = ui.make_persistent_id("a11y_sim");
        let action = PlaybackTransport::in_thread("a11y_sim", "Spin Visualizer", false).show(ui);
        assert_eq!(action, Some(PlaybackAction::Step));
    });

    let play_info = ctx.data(|d| d.get_temp::<egui::WidgetInfo>(base_id.with("play_button_info")));
    let step_info = ctx.data(|d| d.get_temp::<egui::WidgetInfo>(base_id.with("step_button_info")));
    let reset_info =
        ctx.data(|d| d.get_temp::<egui::WidgetInfo>(base_id.with("reset_button_info")));
    assert!(play_info.is_some());
    assert!(step_info.is_some());
    assert!(reset_info.is_some());

    let announcements = all_announcements();
    assert!(announcements.iter().any(|(msg, prio)| {
        msg.contains("Spin Visualizer") && msg.contains("step completed") && prio == "polite"
    }));
}

#[test]
fn test_playback_transport_registers_frame_commands() {
    use egui_plot::commands::{CommandRegistryData, CommandTrigger};

    let ready_ctx = egui::Context::default();
    let _ = crate::headless::run_central(&ready_ctx, egui::RawInput::default(), |ui| {
        let _ = PlaybackTransport::from_worker_state(
            "cmd_sim",
            "Wave Simulator",
            SimWorkerState::Ready,
        )
        .show(ui);
    });
    let ready_cmds = ready_ctx
        .data(|d| d.get_temp::<CommandRegistryData>(egui::Id::unique("CMD_REGISTRY")))
        .unwrap_or_default()
        .commands;
    assert!(ready_cmds.iter().any(|c| {
        c.context == "Simulation Playback"
            && c.name == "Play / Pause"
            && c.trigger == CommandTrigger::Key(egui::Key::Space)
    }));
    assert!(ready_cmds.iter().any(|c| {
        c.context == "Simulation Playback"
            && c.name == "Step Forward"
            && c.trigger == CommandTrigger::Key(egui::Key::Period)
    }));

    let running_ctx = egui::Context::default();
    let _ = crate::headless::run_central(&running_ctx, egui::RawInput::default(), |ui| {
        let _ = PlaybackTransport::from_worker_state(
            "cmd_sim",
            "Wave Simulator",
            SimWorkerState::Running,
        )
        .show(ui);
    });
    let running_cmds = running_ctx
        .data(|d| d.get_temp::<CommandRegistryData>(egui::Id::unique("CMD_REGISTRY")))
        .unwrap_or_default()
        .commands;
    assert!(running_cmds
        .iter()
        .any(|c| c.context == "Simulation Playback" && c.name == "Play / Pause"));
    assert!(!running_cmds
        .iter()
        .any(|c| c.context == "Simulation Playback" && c.name == "Step Forward"));
}

#[test]
fn test_reduced_motion_rising_edge_pauses_running_transport_once() {
    use crate::app::{theme, MotionPreference};

    clear_test_announcements();
    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Full);

    let mut frame1 = None;
    let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        frame1 = PlaybackTransport::in_thread("rm_edge", "Wave Sim", true).show(ui);
    });
    assert_eq!(frame1, None);

    clear_test_announcements();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);
    let mut frame2 = None;
    let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        frame2 = PlaybackTransport::in_thread("rm_edge", "Wave Sim", true).show(ui);
    });
    assert_eq!(frame2, Some(PlaybackAction::Pause));
    assert!(all_announcements()
        .iter()
        .any(|(msg, prio)| msg.contains("Paused Wave Sim") && prio == "polite"));

    let mut frame3 = None;
    let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        frame3 = PlaybackTransport::in_thread("rm_edge", "Wave Sim", true).show(ui);
    });
    assert_eq!(frame3, None);
}

#[test]
fn test_reduced_motion_booted_playing_emits_pause_once_on_frame_one() {
    use crate::app::{theme, MotionPreference};

    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);

    let mut frame1 = None;
    let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        frame1 =
            PlaybackTransport::from_worker_state("rm_boot", "Boot Sim", SimWorkerState::Running)
                .show(ui);
    });
    assert_eq!(frame1, Some(PlaybackAction::Pause));

    let mut frame2 = None;
    let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        frame2 =
            PlaybackTransport::from_worker_state("rm_boot", "Boot Sim", SimWorkerState::Running)
                .show(ui);
    });
    assert_eq!(frame2, None);
}

#[test]
fn test_explicit_play_under_reduced_motion_does_not_repause() {
    use crate::app::{theme, MotionPreference};

    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);

    let mut paused_on_boot = None;
    let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        paused_on_boot = PlaybackTransport::in_thread("rm_resume", "Resume Sim", true).show(ui);
    });
    assert_eq!(paused_on_boot, Some(PlaybackAction::Pause));

    let mut resumed = None;
    let _ = crate::headless::run_central(&ctx, key_input(egui::Key::Space), |ui| {
        resumed = PlaybackTransport::in_thread("rm_resume", "Resume Sim", false).show(ui);
    });
    assert_eq!(resumed, Some(PlaybackAction::Play));

    for _ in 0..2 {
        let mut next = None;
        let _ = crate::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
            next = PlaybackTransport::in_thread("rm_resume", "Resume Sim", true).show(ui);
        });
        assert_eq!(next, None);
    }
}

#[test]
fn test_space_suppressed_when_collapsing_header_focused() {
    let ctx = egui::Context::default();
    let run_frame = |input: egui::RawInput, is_playing: bool, focus_header: bool| {
        let mut action = None;
        let _ = crate::headless::run_central(&ctx, input, |ui| {
            action = PlaybackTransport::in_thread("hdr_sim", "Header Sim", is_playing).show(ui);
            let collapsing = egui::CollapsingHeader::new("Solver Options").show(ui, |ui| {
                ui.label("Hidden option");
            });
            if focus_header {
                collapsing.header_response.request_focus();
            }
            super::record_focused_widget_type_from_output(ui.ctx());
        });
        action
    };

    // Frame 1 requests focus; Frame 2 delivers FocusGained(Role::DisclosureTriangle).
    assert_eq!(run_frame(egui::RawInput::default(), false, true), None);
    assert_eq!(run_frame(egui::RawInput::default(), false, false), None);
    assert!(super::is_button_activation_focused(&ctx));

    // Space while focused on CollapsingHeader must not trigger Play or Pause.
    assert_eq!(run_frame(key_input(egui::Key::Space), false, false), None);
    assert_eq!(run_frame(key_input(egui::Key::Space), true, false), None);
}
