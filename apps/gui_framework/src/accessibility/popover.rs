//! `Accessibility & Speech` popover UI and top-bar trigger controls.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::{announce_live_status, speech, with_live_region, AccessibleHoverText};
use eframe::egui;

#[derive(Clone, Default)]
struct PopoverFocusState {
    was_open: bool,
    initial_focus_applied: bool,
    prior_focus: Option<egui::Id>,
    pending_trigger: Option<egui::Id>,
}

fn popover_focus_state_id() -> egui::Id {
    egui::Id::unique("accessibility_speech_popover_focus_state")
}

fn record_pending_trigger_and_announce(ctx: &egui::Context, trigger_id: egui::Id, is_open: bool) {
    if is_open {
        ctx.data_mut(|d| {
            let state_id = popover_focus_state_id();
            let mut state = d
                .get_temp::<PopoverFocusState>(state_id)
                .unwrap_or_default();
            state.pending_trigger = Some(trigger_id);
            d.insert_temp(state_id, state);
        });
    }
    let msg = if is_open {
        "Accessibility and speech controls opened"
    } else {
        "Accessibility and speech controls closed"
    };
    announce_live_status(ctx, msg);
}

fn dismiss_accessibility_popover(ctx: &egui::Context, show_popover: &mut bool, state_id: egui::Id) {
    *show_popover = false;
    let restore_id = ctx.data_mut(|d| {
        let mut state = d
            .get_temp::<PopoverFocusState>(state_id)
            .unwrap_or_default();
        state.was_open = false;
        state.initial_focus_applied = false;
        state.pending_trigger = None;
        let prior = state.prior_focus.take();
        d.insert_temp(state_id, state);
        prior
    });
    if let Some(prev_id) = restore_id {
        ctx.memory_mut(|m| m.request_focus(prev_id));
    }
    announce_live_status(ctx, "Accessibility and speech controls closed");
    ctx.request_repaint();
}

/// Renders the `Accessibility` button in the persistent domain switcher bar.
pub fn render_domain_bar_accessibility_button(
    ui: &mut egui::Ui,
    show_popover: &mut bool,
    ctx: &egui::Context,
) {
    let is_open = *show_popover;
    let button = if is_open {
        let label = egui::RichText::new("Accessibility")
            .strong()
            .color(ui.visuals().selection.stroke.color);
        egui::Button::new(label)
            .fill(ui.visuals().selection.bg_fill)
            .min_size(egui::vec2(24.0, 24.0))
    } else {
        egui::Button::new("Accessibility").min_size(egui::vec2(24.0, 24.0))
    };
    let resp = ui
        .add(button)
        .accessible_hover_text("Open Accessibility & Speech controls");
    if resp.clicked() {
        *show_popover = !*show_popover;
        record_pending_trigger_and_announce(ctx, resp.id, *show_popover);
    }
}

/// Renders the `Accessibility` menu popover trigger in the top menu bar.
pub fn render_menu_bar_accessibility_button(
    ui: &mut egui::Ui,
    show_popover: &mut bool,
    ctx: &egui::Context,
) {
    let menu_min_w = (ctx.content_rect().width() - 32.0).clamp(120.0, 290.0);
    let mut pinned_toggled = false;
    let menu_resp = ui.menu_button("Accessibility", |ui| {
        ui.set_min_width(menu_min_w);
        render_accessibility_popover_contents(ui, ctx);
        ui.separator();
        if ui
            .checkbox(show_popover, "Pin Floating Accessibility & Speech Popover")
            .clicked()
        {
            pinned_toggled = true;
            ui.close();
        }
    });
    if pinned_toggled {
        record_pending_trigger_and_announce(ctx, menu_resp.response.id, *show_popover);
    }
}

fn restore_closed_popover_focus(ctx: &egui::Context, state_id: egui::Id) {
    let restore_id = ctx.data_mut(|d| {
        let mut state = d
            .get_temp::<PopoverFocusState>(state_id)
            .unwrap_or_default();
        if !state.was_open {
            return None;
        }
        state.was_open = false;
        state.initial_focus_applied = false;
        state.pending_trigger = None;
        let prior = state.prior_focus.take();
        d.insert_temp(state_id, state);
        prior
    });
    if let Some(prev_id) = restore_id {
        if ctx.memory(|m| m.focused().is_none()) {
            ctx.memory_mut(|m| m.request_focus(prev_id));
        }
    }
}

fn record_open_popover_focus(ctx: &egui::Context, state_id: egui::Id) -> (Option<egui::Id>, bool) {
    let current_focus = ctx.memory(|m| m.focused());
    ctx.data_mut(|d| {
        let mut state = d
            .get_temp::<PopoverFocusState>(state_id)
            .unwrap_or_default();
        if !state.was_open {
            state.was_open = true;
            state.initial_focus_applied = false;
            state.prior_focus = state.pending_trigger.take().or(current_focus);
            d.insert_temp(state_id, state.clone());
        }
        (state.prior_focus, state.initial_focus_applied)
    })
}

fn apply_popover_initial_focus(
    ctx: &egui::Context,
    state_id: egui::Id,
    prior_focus: Option<egui::Id>,
    close_id: egui::Id,
) {
    if let Some(prev) = prior_focus {
        ctx.memory_mut(|m| m.surrender_focus(prev));
    }
    ctx.memory_mut(|m| m.request_focus(close_id));
    ctx.data_mut(|d| {
        let mut state = d
            .get_temp::<PopoverFocusState>(state_id)
            .unwrap_or_default();
        state.initial_focus_applied = true;
        d.insert_temp(state_id, state);
    });
}

/// Renders the floating `Accessibility & Speech` popover anchored at top-right when open.
pub fn render_accessibility_popover(ctx: &egui::Context, show_popover: &mut bool) {
    let state_id = popover_focus_state_id();
    if !*show_popover {
        restore_closed_popover_focus(ctx, state_id);
        return;
    }

    let (prior_focus, initial_focus_applied) = record_open_popover_focus(ctx, state_id);

    let can_escape =
        plot_workbench::active_top_modal_layer(ctx).is_none() && !egui::Popup::is_any_open(ctx);
    if can_escape && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        dismiss_accessibility_popover(ctx, show_popover, state_id);
        return;
    }

    let screen = ctx.content_rect();
    let frame_margin = egui::Margin::same(12);
    let outer_w = 320.0_f32.min((screen.width() - 16.0).max(0.0));
    let inner_w = (outer_w - frame_margin.sum().x).max(0.0);
    let min_x = screen.min.x + 8.0;
    let max_x = (screen.max.x - outer_w - 8.0).max(min_x);
    let anchor = egui::pos2(
        (screen.max.x - outer_w - 8.0).clamp(min_x, max_x),
        screen.min.y + 72.0,
    );
    let scroll_max_h = (screen.max.y - anchor.y - frame_margin.sum().y - 12.0).max(96.0);
    let popover_id = egui::Id::unique("accessibility_speech_popover");
    let mut close_clicked = false;
    egui::Area::new(popover_id)
        .order(egui::Order::Foreground)
        .fixed_pos(anchor)
        .show(ctx, |ui| {
            let apply_focus = !initial_focus_applied && !ui.is_sizing_pass();
            let frame = egui::Frame::popup(ui.style())
                .inner_margin(frame_margin)
                .corner_radius(egui::CornerRadius::same(8));
            frame.show(ui, |ui| {
                ui.set_width(inner_w);
                ui.set_max_width(inner_w);
                let close_id = egui::ScrollArea::vertical()
                    .id_salt(popover_id.with("scroll"))
                    .max_height(scroll_max_h)
                    .show(ui, |ui| {
                        let content_w = ui.available_width().min(inner_w);
                        ui.set_width(content_w);
                        ui.set_max_width(content_w);
                        render_popover_contents_inner(ui, ctx, Some(&mut close_clicked))
                    })
                    .inner;
                if apply_focus {
                    if let Some(close_id) = close_id {
                        apply_popover_initial_focus(ctx, state_id, prior_focus, close_id);
                    }
                }
            });
        });
    ctx.accesskit_node_builder(popover_id, |builder| {
        builder.set_role(egui::accesskit::Role::Dialog);
        builder.set_label("Accessibility & Speech");
    });
    if close_clicked {
        dismiss_accessibility_popover(ctx, show_popover, state_id);
    }
}

/// Renders the core `Accessibility & Speech` controls inside a menu or floating popover.
pub fn render_accessibility_popover_contents(ui: &mut egui::Ui, ctx: &egui::Context) {
    let _ = render_popover_contents_inner(ui, ctx, None);
}

fn render_popover_contents_inner(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    close_requested: Option<&mut bool>,
) -> Option<egui::Id> {
    let audio_state = crate::audio::snapshot_ui_state();
    let mut close_id = None;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Accessibility & Speech").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(close_flag) = close_requested {
                let close_resp = ui
                    .button("Close")
                    .accessible_hover_text("Close Accessibility & Speech controls");
                close_id = Some(close_resp.id);
                if close_resp.clicked() {
                    *close_flag = true;
                }
            }
            ui.label(egui::RichText::new("ARIA Live").monospace().small().weak());
        });
    });
    ui.separator();

    speech::with_speech_controller_mut(|ctrl| {
        render_voice_toggle_row(ui, ctx, ctrl, audio_state.muted);
        ui.add_space(4.0);
        render_speech_volume_row(ui, ctrl, audio_state.master_volume, audio_state.muted);
        ui.add_space(4.0);
        render_speech_rate_row(ui, ctrl);
        ui.add_space(4.0);
        render_ducking_toggle_row(ui, ctx, ctrl);
    });

    ui.add_space(6.0);
    render_last_announcement_box(ui);
    close_id
}

fn render_voice_toggle_row(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    ctrl: &mut speech::SpeechController,
    audio_muted: bool,
) {
    let status = if !ctrl.voice_readout_enabled {
        "Off (Muted on startup)"
    } else if audio_muted {
        "Paused (Master Audio Muted)"
    } else {
        "Active (Linked to Gain)"
    };
    ui.horizontal(|ui| {
        let label_resp = ui
            .vertical(|ui| {
                let label_resp = ui.label("Voice Readout");
                ui.label(egui::RichText::new(status).small().weak());
                label_resp
            })
            .inner;
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let resp = ui
                .checkbox(&mut ctrl.voice_readout_enabled, "")
                .labelled_by(label_resp.id)
                .accessible_hover_text("Enable or disable spoken widget voice readout");
            if resp.changed() {
                if !ctrl.voice_readout_enabled {
                    ctrl.on_audio_muted();
                    announce_live_status(ctx, "Voice readout disabled");
                } else {
                    announce_live_status(ctx, "Voice readout enabled");
                }
            }
        });
    });
}

fn render_speech_volume_row(
    ui: &mut egui::Ui,
    ctrl: &mut speech::SpeechController,
    master_gain: f32,
    audio_muted: bool,
) {
    let effective_pct = if ctrl.voice_readout_enabled {
        (ctrl.effective_volume(master_gain, audio_muted) * 100.0).round() as u32
    } else {
        (master_gain.clamp(0.0, 1.0) * 100.0).round() as u32
    };
    ui.add_enabled_ui(ctrl.voice_readout_enabled && !audio_muted, |ui| {
        let label_resp = ui
            .horizontal(|ui| {
                let label_resp = ui.label("Speech Volume (Linked to Gain)");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{effective_pct}%"))
                            .monospace()
                            .small(),
                    );
                });
                label_resp
            })
            .inner;
        ui.spacing_mut().slider_width = (ui.available_width() - 8.0).clamp(0.0, 288.0);
        ui.add(
            egui::Slider::new(&mut ctrl.speech_volume, 0.0..=1.0)
                .show_value(false)
                .step_by(0.05),
        )
        .labelled_by(label_resp.id);
    });
}

fn render_speech_rate_row(ui: &mut egui::Ui, ctrl: &mut speech::SpeechController) {
    let label_resp = ui
        .horizontal(|ui| {
            let label_resp = ui.label("Speech Rate");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("{:.1}x", ctrl.clamped_rate()))
                        .monospace()
                        .small(),
                );
            });
            label_resp
        })
        .inner;
    ui.spacing_mut().slider_width = (ui.available_width() - 8.0).clamp(0.0, 288.0);
    ui.add(
        egui::Slider::new(
            &mut ctrl.speech_rate,
            speech::MIN_SPEECH_RATE..=speech::MAX_SPEECH_RATE,
        )
        .show_value(false)
        .step_by(0.1),
    )
    .labelled_by(label_resp.id);
}

fn render_ducking_toggle_row(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    ctrl: &mut speech::SpeechController,
) {
    ui.horizontal(|ui| {
        let label_resp = ui.label("Duck Speech During Live Alerts");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let resp = ui
                .checkbox(&mut ctrl.duck_during_live_alerts, "")
                .labelled_by(label_resp.id)
                .accessible_hover_text("Pause widget speech while polite or assertive alerts play");
            if resp.changed() {
                let msg = if ctrl.duck_during_live_alerts {
                    "Speech ducking during live alerts enabled"
                } else {
                    "Speech ducking during live alerts disabled"
                };
                announce_live_status(ctx, msg);
            }
        });
    });
}

fn render_last_announcement_box(ui: &mut egui::Ui) {
    let (polite, assertive) = with_live_region(|r| {
        (
            r.active_polite_message().to_owned(),
            r.active_assertive_message().to_owned(),
        )
    });
    let readout = if !assertive.is_empty() {
        format!("Last Assertive Alert: {assertive}")
    } else if !polite.is_empty() {
        format!("Last Polite Announcement: {polite}")
    } else {
        "Last Polite Announcement: Ready".to_owned()
    };
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(egui::RichText::new(readout).monospace().small().weak());
        });
}

/// Projects polite and assertive [`super::TwinSlotLiveRegion`] slots into the `AccessKit` tree
/// as atomic `Role::Status` (`Live::Polite`) and `Role::Alert` (`Live::Assertive`) nodes.
pub fn emit_live_region_accesskit_nodes(ctx: &egui::Context) {
    let (polite_slot, polite_msg, assertive_slot, assertive_msg) = with_live_region(|r| {
        (
            r.polite_active_slot,
            r.active_polite_message().to_owned(),
            r.assertive_active_slot,
            r.active_assertive_message().to_owned(),
        )
    });
    // A bare `Ui` instead of an `Area`: an `Area` is invisible during its first sizing pass, and
    // `egui` omits invisible widgets from the accessibility tree.
    let mut ui = egui::Ui::new(
        ctx.clone(),
        egui::Id::unique("a11y_live_regions"),
        egui::UiBuilder::new()
            .layer_id(egui::LayerId::background())
            .max_rect(egui::Rect::ZERO),
    );
    emit_single_live_slot(
        &mut ui,
        "a11y_live_polite",
        polite_slot,
        &polite_msg,
        egui::accesskit::Role::Status,
        egui::accesskit::Live::Polite,
    );
    emit_single_live_slot(
        &mut ui,
        "a11y_live_assertive",
        assertive_slot,
        &assertive_msg,
        egui::accesskit::Role::Alert,
        egui::accesskit::Live::Assertive,
    );
}

fn emit_single_live_slot(
    ui: &mut egui::Ui,
    prefix: &str,
    active_slot: usize,
    message: &str,
    role: egui::accesskit::Role,
    live: egui::accesskit::Live,
) {
    for slot_idx in 0..2usize {
        let slot_id = ui.make_persistent_id((prefix, slot_idx));
        let _ = ui.interact(
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::ZERO),
            slot_id,
            egui::Sense::hover(),
        );
        let slot_text = if slot_idx == active_slot { message } else { "" };
        ui.ctx().accesskit_node_builder(slot_id, |builder| {
            builder.set_role(role);
            builder.set_live(live);
            builder.set_live_atomic();
            if !slot_text.is_empty() {
                builder.set_label(slot_text);
                builder.set_value(slot_text);
            }
        });
    }
}
