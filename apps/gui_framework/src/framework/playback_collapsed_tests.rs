use super::super::side_panel::{
    clear_pane_side_panel_records, pane_side_panel_records, PaneSidePanel,
};
use super::{PlaybackAction, PlaybackTransport};
use crate::accessibility::{all_announcements, clear_test_announcements};
use crate::app::viewport::compare_sync::{PlaybackSyncFrameState, SYNC_PLAYBACK_STATE_KEY};
use crate::app::{theme, MotionPreference};
use crate::async_sim::{SimWorkerState, TimelineMetadata};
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
fn test_collapsed_side_panel_delivers_shortcuts_commands_and_compare_sync() {
    let ctx = egui::Context::default();
    let panel_id = egui::Id::new("collapsed_playback_panel");
    PaneSidePanel::set_collapsed(&ctx, panel_id, true);
    let meta = TimelineMetadata {
        current_step: 24,
        min_step: 0,
        max_step: 48,
        stride: 16,
    };
    let run_collapsed = |input: egui::RawInput| -> Option<PlaybackAction> {
        let mut act = None;
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let make = || {
                    PlaybackTransport::from_worker_state(
                        "col_sim",
                        "Col Sim",
                        SimWorkerState::Ready,
                    )
                    .timeline(Some(meta))
                };
                PaneSidePanel::left(panel_id).show_inside_with_collapsed(
                    ui,
                    &mut act,
                    |a, ui| *a = make().show(ui),
                    |a, ui| *a = make().poll_headless(ui),
                );
            });
        });
        act
    };

    clear_pane_side_panel_records(&ctx);
    assert_eq!(
        run_collapsed(key_input(egui::Key::Space)),
        Some(PlaybackAction::Play)
    );
    let recs = pane_side_panel_records(&ctx);
    assert!(
        recs.len() == 1 && recs[0].collapsed && (recs[0].outer_rect.width() - 28.0).abs() <= 0.5
    );
    assert_eq!(recs[0].scroll_viewport_height, 0.0);
    assert_eq!(
        run_collapsed(key_input(egui::Key::Period)),
        Some(PlaybackAction::Step)
    );
    assert_eq!(
        run_collapsed(key_input(egui::Key::Comma)),
        Some(PlaybackAction::StepBack)
    );
    assert_eq!(
        run_collapsed(key_input(egui::Key::OpenBracket)),
        Some(PlaybackAction::ScrubTo(16))
    );
    egui_plot::commands::CommandRegistryData::dispatch(&ctx, "Step Forward", "Simulation Playback");
    assert_eq!(
        run_collapsed(egui::RawInput::default()),
        Some(PlaybackAction::Step)
    );
    assert_compare_sync_broadcast_to_collapsed_panel(&ctx, panel_id);
}

fn assert_compare_sync_broadcast_to_collapsed_panel(ctx: &egui::Context, panel_id: egui::Id) {
    clear_test_announcements();
    let exp_id = egui::Id::new("expanded_sibling_panel");
    PaneSidePanel::set_collapsed(ctx, exp_id, false);
    ctx.data_mut(|d| {
        let s: &mut PlaybackSyncFrameState =
            d.get_temp_mut_or_default(egui::Id::new(SYNC_PLAYBACK_STATE_KEY));
        s.enabled = true;
        s.frame_seq = 10;
    });
    let (mut exp_act, mut col_act) = (None, None);
    let _ = ctx.run(key_input(egui::Key::Period), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            PaneSidePanel::left(exp_id).show_inside_with_collapsed(
                ui,
                &mut exp_act,
                |a, ui| *a = PlaybackTransport::in_thread("sync_sim", "Sync Sim", false).show(ui),
                |_, _| {},
            );
            PaneSidePanel::right(panel_id).show_inside_with_collapsed(
                ui,
                &mut col_act,
                |_, _| {},
                |a, ui| {
                    *a = PlaybackTransport::in_thread("sync_sim", "Sync Sim", false)
                        .poll_headless(ui)
                },
            );
        });
    });
    assert_eq!(
        (exp_act, col_act, all_announcements().len()),
        (Some(PlaybackAction::Step), Some(PlaybackAction::Step), 1)
    );
}

#[test]
fn test_toggling_side_panel_under_reduced_motion_does_not_repause() {
    let ctx = egui::Context::default();
    let panel_id = egui::Id::new("rm_toggle_panel");
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);
    let run_frame = |collapsed: bool| -> Option<PlaybackAction> {
        PaneSidePanel::set_collapsed(&ctx, panel_id, collapsed);
        let mut act = None;
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                PaneSidePanel::left(panel_id).show_inside_with_collapsed(
                    ui,
                    &mut act,
                    |a, ui| {
                        *a = PlaybackTransport::in_thread("rm_tog", "Toggle Sim", true).show(ui)
                    },
                    |a, ui| {
                        *a = PlaybackTransport::in_thread("rm_tog", "Toggle Sim", true)
                            .poll_headless(ui)
                    },
                );
            });
        });
        act
    };
    assert_eq!(run_frame(true), Some(PlaybackAction::Pause));
    assert_eq!(
        (run_frame(false), run_frame(true), run_frame(false)),
        (None, None, None)
    );
}
