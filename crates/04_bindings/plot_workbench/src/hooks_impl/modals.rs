//! Plot settings, Add Callout, and Edit Callout modal dialogs rendered by `plot_workbench`.

use egui::{Id, Ui, Vec2b};
use egui_plot::{
    CanvasCallout, PlotMemory, emit_plot_live_message, format::format_readout_value,
    push_pending_callout,
};

use crate::{callout_interaction, modal_lifecycle::ModalLifecycle, state::AccessState};

/// Formats a modal title with an optional plot title suffix.
pub(crate) fn format_modal_title(base: &str, plot_title: Option<&str>) -> String {
    match plot_title.map(str::trim).filter(|t| !t.is_empty()) {
        Some(t) => format!("{base} - {t}"),
        None => base.to_owned(),
    }
}

/// Renders the Plot Settings modal window when not in 3D scene mode.
pub(crate) fn show_plot_settings_modal(
    ui: &Ui,
    plot_id: Id,
    title: Option<&str>,
    show_toolbar: bool,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let mut open = access_state.show_settings_modal;
    ModalLifecycle::new(plot_id.with("plot_settings_modal"))
        .title(format_modal_title("Plot Settings 🔧", title))
        .default_width(320.0)
        .show(ui.ctx(), &mut open, |ui, frame_ctx| {
            render_plot_settings_body(ui, show_toolbar, mem, access_state);
            ui.separator();
            render_plot_settings_footer(ui, mem, access_state, frame_ctx);
        });
    access_state.show_settings_modal = open;
}

fn render_plot_settings_body(
    ui: &mut Ui,
    show_toolbar: bool,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    ui.label(egui::RichText::new("Grid & Axis Settings").strong());
    ui.separator();
    ui.label(
        egui::RichText::new("Axis Scale Transformations")
            .small()
            .weak(),
    );
    ui.checkbox(&mut access_state.log_x, "Logarithmic X-Axis");
    ui.checkbox(&mut access_state.log_y, "Logarithmic Y-Axis");

    ui.separator();
    ui.label(egui::RichText::new("Grid Line Density").small().weak());
    ui.horizontal(|ui| {
        ui.label("Min Line Spacing (px):");
        ui.add(egui::Slider::new(
            &mut access_state.grid_density,
            4.0..=100.0,
        ));
    });

    ui.separator();
    ui.label(
        egui::RichText::new("Axis Labels & Visibility")
            .small()
            .weak(),
    );
    ui.checkbox(&mut access_state.show_x_labels, "Show X-Axis Labels");
    ui.checkbox(&mut access_state.show_y_labels, "Show Y-Axis Labels");
    ui.checkbox(&mut access_state.show_hover, "Show Hover Readouts");
    ui.checkbox(&mut mem.show_grid.x, "Show X Grid Lines");
    ui.checkbox(&mut mem.show_grid.y, "Show Y Grid Lines");
    if show_toolbar {
        let mut show_bar = !mem.toolbar_collapsed;
        if ui.checkbox(&mut show_bar, "Show Plot Toolbar").changed() {
            mem.toolbar_collapsed = !show_bar;
            ui.ctx().request_repaint();
        }
    }

    ui.separator();
    ui.label(egui::RichText::new("Grid Bounds").small().weak());
    ui.checkbox(&mut access_state.clamp_grid, "Clamp Grid to Data Range");
}

fn render_plot_settings_footer(
    ui: &mut Ui,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
    frame_ctx: &mut crate::modal_lifecycle::ModalFrameContext,
) {
    ui.horizontal(|ui| {
        if ui.button("Reset Defaults").clicked() {
            access_state.log_x = false;
            access_state.log_y = false;
            access_state.grid_density = 8.0;
            access_state.show_x_labels = true;
            access_state.show_y_labels = true;
            access_state.show_hover = true;
            access_state.clamp_grid = false;
            mem.show_grid = Vec2b::new(true, true);
            mem.toolbar_collapsed = false;
        }
        if ui.button("Close").clicked() {
            frame_ctx.close();
        }
    });
}

/// Renders the Add Callout modal and queues a new pending callout on confirmation.
pub(crate) fn show_add_callout_modal(
    ui: &Ui,
    plot_id: Id,
    title: Option<&str>,
    access_state: &mut AccessState,
) {
    let mut add_confirmed = false;
    ModalLifecycle::new(plot_id.with("add_callout_modal"))
        .title(format_modal_title("Add Callout", title))
        .default_width(320.0)
        .show(
            ui.ctx(),
            &mut access_state.show_add_callout_modal,
            |ui, frame_ctx| {
                ui.label(egui::RichText::new("New Callout Annotation").strong());
                ui.separator();
                render_callout_coord_row(ui, access_state.new_callout_point);
                if render_callout_text_field(
                    ui,
                    &mut access_state.new_callout_text,
                    Some("e.g. Equilibrium / Critical Point"),
                    frame_ctx.just_opened,
                ) {
                    add_confirmed = true;
                }
                render_callout_offset_fields(ui, &mut access_state.new_callout_offset);
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Add Callout").clicked() {
                        add_confirmed = true;
                    }
                    if ui.button("Cancel").clicked() {
                        frame_ctx.close();
                    }
                });
                if add_confirmed {
                    frame_ctx.close();
                }
            },
        );

    if add_confirmed {
        let label = resolve_callout_label(
            &access_state.new_callout_text,
            access_state.new_callout_point,
        );
        push_pending_callout(
            ui.ctx(),
            plot_id,
            CanvasCallout {
                target_point: access_state.new_callout_point,
                label_offset: access_state.new_callout_offset,
                text: label.clone(),
            },
        );
        emit_plot_live_message(ui.ctx(), format!("Added callout: {label}"), false);
        ui.ctx().request_repaint();
    }
}

/// Renders the Edit Callout modal and applies update or delete actions.
pub(crate) fn show_edit_callout_modal(
    ui: &Ui,
    plot_id: Id,
    title: Option<&str>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let valid_idx = access_state
        .editing_callout_idx
        .filter(|&idx| idx < mem.callouts.len());
    if access_state.show_edit_callout_modal && valid_idx.is_none() {
        access_state.show_edit_callout_modal = false;
    }
    let mut delete_requested = false;
    let mut update_confirmed = false;
    ModalLifecycle::new(plot_id.with("edit_callout_modal"))
        .title(format_modal_title("Edit Callout", title))
        .default_width(320.0)
        .show(
            ui.ctx(),
            &mut access_state.show_edit_callout_modal,
            |ui, frame_ctx| {
                let Some(idx) = valid_idx else {
                    frame_ctx.close();
                    return;
                };
                ui.label(egui::RichText::new("Edit Callout Annotation").strong());
                ui.separator();
                render_callout_coord_row(ui, mem.callouts[idx].point);
                if render_callout_text_field(
                    ui,
                    &mut access_state.edit_callout_text,
                    None,
                    frame_ctx.just_opened,
                ) {
                    update_confirmed = true;
                }
                render_callout_offset_fields(ui, &mut access_state.edit_callout_offset);
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Update").clicked() {
                        update_confirmed = true;
                    }
                    if ui.button("Remove").clicked() {
                        delete_requested = true;
                    }
                    if ui.button("Cancel").clicked() {
                        frame_ctx.close();
                    }
                });
                if update_confirmed || delete_requested {
                    frame_ctx.close();
                }
            },
        );

    if let Some(idx) = valid_idx {
        if update_confirmed {
            let new_label =
                resolve_callout_label(&access_state.edit_callout_text, mem.callouts[idx].point);
            mem.callouts[idx].label = new_label.clone();
            mem.callouts[idx].offset = access_state.edit_callout_offset;
            emit_plot_live_message(ui.ctx(), format!("Updated callout: {new_label}"), false);
        }
        if delete_requested {
            callout_interaction::remove_callout_at(ui.ctx(), idx, mem, access_state);
        }
    }
}

fn render_callout_coord_row(ui: &mut Ui, point: [f64; 2]) {
    ui.horizontal(|ui| {
        ui.label("Target Coordinates:");
        let x_str = format_readout_value(point[0], 4, 4);
        let y_str = format_readout_value(point[1], 4, 4);
        ui.monospace(format!("X: {x_str}, Y: {y_str}"));
    });
}

fn render_callout_text_field(
    ui: &mut Ui,
    text: &mut String,
    hint: Option<&str>,
    just_opened: bool,
) -> bool {
    ui.add_space(4.0);
    ui.label("Label Text (max 128 chars):");
    let mut edit = egui::TextEdit::singleline(text).char_limit(128);
    if let Some(hint_text) = hint {
        edit = edit.hint_text(hint_text);
    }
    let res = ui.add(edit);
    let submitted = if just_opened {
        res.request_focus();
        false
    } else {
        res.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter))
    };
    if text.chars().count() > 128 {
        *text = text.chars().take(128).collect();
    }
    submitted
}

fn render_callout_offset_fields(ui: &mut Ui, offset: &mut [f32; 2]) {
    ui.add_space(4.0);
    ui.label(egui::RichText::new("Screen Pixel Offset").small().weak());
    ui.horizontal(|ui| {
        ui.label("X Offset (dx):");
        ui.add(egui::DragValue::new(&mut offset[0]).speed(1.0));
        ui.label("px");
    });
    ui.horizontal(|ui| {
        ui.label("Y Offset (dy):");
        ui.add(egui::DragValue::new(&mut offset[1]).speed(1.0));
        ui.label("px");
    });
}

fn resolve_callout_label(raw: &str, point: [f64; 2]) -> String {
    if raw.trim().is_empty() {
        let x_str = format_readout_value(point[0], 2, 4);
        let y_str = format_readout_value(point[1], 2, 4);
        format!("({x_str}, {y_str})")
    } else {
        raw.to_owned()
    }
}
