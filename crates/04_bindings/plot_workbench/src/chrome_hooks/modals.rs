//! Plot settings and callout creation/editing modals.

use egui::{Id, Ui, Vec2b};
use egui_plot::{CanvasCallout, PlotHostServices, PlotMemory};

use crate::{chrome_hooks::AccessState, format, modal_lifecycle::ModalLifecycle};

pub(super) fn format_modal_title(base: &str, plot_title: Option<&str>) -> String {
    match plot_title.map(str::trim).filter(|t| !t.is_empty()) {
        Some(t) => format!("{base} - {t}"),
        None => base.to_owned(),
    }
}

pub(super) fn render_plot_settings_modal(
    ui: &mut Ui,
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
            render_settings_scale_and_grid_controls(ui, show_toolbar, mem, access_state);
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("Reset Defaults").clicked() {
                    reset_plot_settings_defaults(mem, access_state);
                }
                if ui.button("Close").clicked() {
                    frame_ctx.close();
                }
            });
        });
    access_state.show_settings_modal = open;
}

fn render_settings_scale_and_grid_controls(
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

fn reset_plot_settings_defaults(mem: &mut PlotMemory, access_state: &mut AccessState) {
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

fn format_callout_fallback_label(point: [f64; 2], text: &str) -> String {
    if text.trim().is_empty() {
        let x_str = format::format_readout_value(point[0], 2, 4);
        let y_str = format::format_readout_value(point[1], 2, 4);
        format!("({x_str}, {y_str})")
    } else {
        text.to_owned()
    }
}

pub(super) fn render_add_callout_modal(
    ui: &mut Ui,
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
                render_target_coords(ui, access_state.new_callout_point);
                ui.add_space(4.0);
                ui.label("Label Text (max 128 chars):");
                let text_res = ui.add(
                    egui::TextEdit::singleline(&mut access_state.new_callout_text)
                        .char_limit(128)
                        .hint_text("e.g. Equilibrium / Critical Point"),
                );
                if frame_ctx.just_opened {
                    text_res.request_focus();
                } else if text_res.lost_focus()
                    && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter))
                {
                    add_confirmed = true;
                }
                truncate_to_128_chars(&mut access_state.new_callout_text);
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
        let label = format_callout_fallback_label(
            access_state.new_callout_point,
            &access_state.new_callout_text,
        );
        PlotHostServices::push_pending_callout(
            ui.ctx(),
            plot_id,
            CanvasCallout {
                target_point: access_state.new_callout_point,
                label_offset: access_state.new_callout_offset,
                text: label,
            },
        );
        ui.ctx().request_repaint();
    }
}

fn render_edit_callout_body(
    ui: &mut Ui,
    frame_ctx: &mut crate::ModalFrameContext,
    point: [f64; 2],
    text: &mut String,
    offset: &mut [f32; 2],
) -> (bool, bool) {
    ui.label(egui::RichText::new("Edit Callout Annotation").strong());
    ui.separator();
    render_target_coords(ui, point);
    ui.add_space(4.0);
    ui.label("Label Text (max 128 chars):");
    let text_res = ui.add(egui::TextEdit::singleline(text).char_limit(128));
    if frame_ctx.just_opened {
        text_res.request_focus();
    }
    truncate_to_128_chars(text);
    render_callout_offset_fields(ui, offset);
    ui.separator();
    let mut update_confirmed = false;
    let mut delete_requested = false;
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
    (update_confirmed, delete_requested)
}

pub(super) fn render_edit_callout_modal(
    ui: &mut Ui,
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
                let (updated, deleted) = render_edit_callout_body(
                    ui,
                    frame_ctx,
                    mem.callouts[idx].point,
                    &mut access_state.edit_callout_text,
                    &mut access_state.edit_callout_offset,
                );
                update_confirmed = updated;
                delete_requested = deleted;
            },
        );
    if let Some(idx) = valid_idx {
        if update_confirmed {
            mem.callouts[idx].label = format_callout_fallback_label(
                mem.callouts[idx].point,
                &access_state.edit_callout_text,
            );
            mem.callouts[idx].offset = access_state.edit_callout_offset;
        }
        if delete_requested {
            mem.callouts.remove(idx);
        }
    }
}

fn render_target_coords(ui: &mut Ui, point: [f64; 2]) {
    ui.horizontal(|ui| {
        ui.label("Target Coordinates:");
        let x_str = format::format_readout_value(point[0], 4, 4);
        let y_str = format::format_readout_value(point[1], 4, 4);
        ui.monospace(format!("X: {x_str}, Y: {y_str}"));
    });
}

fn truncate_to_128_chars(text: &mut String) {
    if text.chars().count() > 128 {
        *text = text.chars().take(128).collect();
    }
}

pub(super) fn sync_access_state_to_memory(
    ctx: &egui::Context,
    mem: &mut PlotMemory,
    access_state: &AccessState,
) {
    mem.show_settings_modal = access_state.show_settings_modal;
    if mem.log_x != access_state.log_x {
        mem.log_x = access_state.log_x;
        mem.auto_bounds.x = true;
        ctx.request_repaint();
    }
    if mem.log_y != access_state.log_y {
        mem.log_y = access_state.log_y;
        mem.auto_bounds.y = true;
        ctx.request_repaint();
    }
    mem.grid_density = access_state.grid_density;
    if mem.show_x_labels != access_state.show_x_labels {
        mem.show_x_labels = access_state.show_x_labels;
        mem.clear_axis_thickness();
        ctx.request_repaint();
    }
    if mem.show_y_labels != access_state.show_y_labels {
        mem.show_y_labels = access_state.show_y_labels;
        mem.clear_axis_thickness();
        ctx.request_repaint();
    }
    mem.show_hover = access_state.show_hover;
    mem.clamp_grid = access_state.clamp_grid;
}
