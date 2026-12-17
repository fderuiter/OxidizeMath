//! Docked plot top toolbar, overflow menu, and `Overlays` popover contents.

use egui::{Color32, Ui};
use egui_plot::PlotMemory;

use crate::{
    a11y::{self, AccessibleTooltipExt as _, emit_plot_live_message},
    export::{self, ImportedDataset},
    fit_overlay,
    state::AccessState,
};

use super::{
    NARROW_PLOT_TOOLBAR_WIDTH, OverlayViewportSync, PlotToolbarConfig, apply_computed_fit_bounds,
    collect_export_datasets, compute_overlay_fit_bounds,
};

fn render_overlays_menu_header(
    ui: &mut Ui,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
    sync: &OverlayViewportSync<'_>,
    close_on_action: bool,
) {
    ui.horizontal(|ui| {
        if ui.button("🔍 Zoom Fit All").clicked() {
            let bounds = {
                let active: Vec<&ImportedDataset> = mem
                    .imported_datasets
                    .iter()
                    .filter(|d| d.visible && (d.show_points || d.show_lines))
                    .collect();
                let refs: Vec<&ImportedDataset> = if active.is_empty() {
                    mem.imported_datasets.iter().collect()
                } else {
                    active
                };
                compute_overlay_fit_bounds(&refs, mem.log_x, mem.log_y)
            };
            if let Some(bounds) = bounds {
                apply_computed_fit_bounds(ui, mem, bounds, "all overlays", sync);
            }
            if close_on_action {
                ui.close();
            }
        }
        if ui.button("🗑 Delete All").clicked() {
            mem.imported_datasets.clear();
            access_state.fit_model = None;
            emit_plot_live_message(ui.ctx(), "Deleted all imported overlays".to_owned(), false);
            ui.ctx().request_repaint();
            ui.close();
        }
    });
}

fn render_overlay_series_row(ui: &mut Ui, ds: &mut ImportedDataset) -> (bool, bool) {
    let mut zoom_clicked = false;
    let mut delete_clicked = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().interact_size.y = ui.spacing().interact_size.y.max(24.0);
        ui.label(egui::RichText::new(format!("{} ({})", ds.name, ds.points.len())).strong());
        if ui.checkbox(&mut ds.show_points, "Points").changed() {
            let state_word = if ds.show_points {
                "Enabled"
            } else {
                "Disabled"
            };
            emit_plot_live_message(
                ui.ctx(),
                format!("{state_word} points for {}", ds.name),
                false,
            );
        }
        if ui.checkbox(&mut ds.show_lines, "Lines").changed() {
            let state_word = if ds.show_lines { "Enabled" } else { "Disabled" };
            emit_plot_live_message(
                ui.ctx(),
                format!("{state_word} lines for {}", ds.name),
                false,
            );
        }
        zoom_clicked = ui
            .add(egui::Button::new("Zoom Fit").min_size(egui::vec2(24.0, 24.0)))
            .clicked();
        delete_clicked = ui
            .add(egui::Button::new("Delete").min_size(egui::vec2(24.0, 24.0)))
            .clicked();
    });
    (zoom_clicked, delete_clicked)
}

/// Renders the `Overlays` menu contents (`Points`, `Lines`, `Zoom Fit`, single/all delete).
pub(crate) fn render_overlays_menu_contents(
    ui: &mut Ui,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
    sync: &OverlayViewportSync<'_>,
    close_on_action: bool,
) {
    ui.spacing_mut().interact_size.y = ui.spacing().interact_size.y.max(24.0);
    render_overlays_menu_header(ui, mem, access_state, sync, close_on_action);
    ui.separator();

    let mut delete_idx = None;
    let mut zoom_fit_idx = None;
    for (idx, ds) in mem.imported_datasets.iter_mut().enumerate() {
        let (zoom_clicked, del_clicked) = render_overlay_series_row(ui, ds);
        if zoom_clicked {
            zoom_fit_idx = Some(idx);
        }
        if del_clicked {
            delete_idx = Some(idx);
        }
    }
    if let Some(idx) = zoom_fit_idx
        && let Some((bounds, name)) = mem.imported_datasets.get(idx).and_then(|ds| {
            compute_overlay_fit_bounds(&[ds], mem.log_x, mem.log_y).map(|b| (b, ds.name.clone()))
        })
    {
        apply_computed_fit_bounds(ui, mem, bounds, &name, sync);
        if close_on_action {
            ui.close();
        }
    }
    if let Some(idx) = delete_idx {
        let removed = mem.imported_datasets.remove(idx);
        access_state.fit_model = None;
        emit_plot_live_message(
            ui.ctx(),
            format!("Deleted imported dataset {}", removed.name),
            false,
        );
        ui.ctx().request_repaint();
    }
}

fn render_secondary_toolbar_actions(
    ui: &mut Ui,
    cfg: &PlotToolbarConfig<'_, '_>,
    access_state: &mut AccessState,
    in_overflow: bool,
) {
    if ui.button("Save PNG").clicked() {
        access_state.export_modal.open = true;
        if in_overflow {
            ui.close();
        }
    }
    if ui.button("Export CSV").clicked() {
        if let Some(sidecar) = cfg.sidecar_3d.filter(|s| s.has_export_points()) {
            export::export_csv_3d(&sidecar.export_datasets_3d());
        } else {
            export::export_csv(&collect_export_datasets(cfg.items, cfg.item_shared_points));
        }
        if in_overflow {
            ui.close();
        }
    }
    if ui.button("Export JSON").clicked() {
        if let Some(sidecar) = cfg.sidecar_3d.filter(|s| s.has_export_points()) {
            export::export_json_3d(&sidecar.export_datasets_3d());
        } else {
            export::export_json(&collect_export_datasets(cfg.items, cfg.item_shared_points));
        }
        if in_overflow {
            ui.close();
        }
    }
    if !cfg.scene_3d_mode && ui.button("🔧 Settings").clicked() {
        access_state.show_settings_modal = !access_state.show_settings_modal;
        if in_overflow {
            ui.close();
        }
    }
    render_toolbar_fit_controls(ui, cfg, access_state, in_overflow);
}

fn render_toolbar_fit_controls(
    ui: &mut Ui,
    cfg: &PlotToolbarConfig<'_, '_>,
    access_state: &mut AccessState,
    in_overflow: bool,
) {
    if !cfg.allow_2d_analysis {
        return;
    }
    ui.separator();
    if !cfg.has_fit_candidates {
        let _ = a11y::focusable_action_button(
            ui,
            false,
            egui::Button::new("Fit Curve"),
            Some("Fit Curve"),
        )
        .accessible_tooltip("Requires a dataset with at least 2 points for curve fitting");
        if access_state.fit_model.is_some() && ui.button("Clear Fit").clicked() {
            clear_active_fit_state(access_state);
        }
        return;
    }
    ui.menu_button("Fit Curve", |ui| {
        fit_overlay::render_fit_curve_menu(
            ui,
            cfg.base_series_for_menu,
            access_state,
            in_overflow,
            cfg.fit_status,
        );
    });
    if cfg.fit_status.can_toggle_visibility() {
        let toggle_text = if access_state.show_fit_overlay {
            "Hide Fit"
        } else {
            "Show Fit"
        };
        if ui.button(toggle_text).clicked() {
            access_state.show_fit_overlay = !access_state.show_fit_overlay;
        }
    }
    if access_state.fit_model.is_some() && ui.button("Clear Fit").clicked() {
        clear_active_fit_state(access_state);
    }
}

fn clear_active_fit_state(access_state: &mut AccessState) {
    access_state.fit_model = None;
    access_state.custom_fit_error = None;
    access_state.last_fit_error_announced = None;
}

fn render_import_toast(ui: &mut Ui, access_state: &mut AccessState) {
    let Some((ref msg, is_error)) = access_state.import_toast else {
        return;
    };
    ui.separator();
    let dark_mode = ui.visuals().dark_mode;
    let (color, icon) = match (is_error, dark_mode) {
        (true, true) => (Color32::from_rgb(255, 118, 118), "⚠️"),
        (true, false) => (Color32::from_rgb(180, 28, 28), "⚠️"),
        (false, true) => (Color32::from_rgb(74, 214, 122), "ℹ️"),
        (false, false) => (Color32::from_rgb(15, 115, 54), "ℹ️"),
    };
    ui.colored_label(color, format!("{icon} {msg}"));
    if a11y::focusable_action_button(
        ui,
        true,
        egui::Button::new("✖").min_size(egui::vec2(24.0, 24.0)),
        Some("Dismiss import notification"),
    )
    .accessible_tooltip("Dismiss import notification")
    .clicked()
    {
        access_state.import_toast = None;
    }
}

fn render_csv_toolbar_controls(
    ui: &mut Ui,
    cfg: &PlotToolbarConfig<'_, '_>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if !cfg.allow_csv_import {
        return;
    }
    if a11y::focusable_action_button(
        ui,
        true,
        egui::Button::new("Import CSV"),
        Some("Import CSV"),
    )
    .accessible_tooltip("Import CSV or TSV dataset (Ctrl+Shift+I)")
    .clicked()
    {
        export::trigger_import_csv_for_plot(ui.ctx(), cfg.plot_id);
    }
    if !mem.imported_datasets.is_empty() {
        let lbl = format!("Overlays ({})", mem.imported_datasets.len());
        let menu_cfg = egui::containers::menu::MenuConfig::new()
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        egui::containers::menu::MenuButton::new(lbl)
            .config(menu_cfg)
            .ui(ui, |ui| {
                render_overlays_menu_contents(ui, mem, access_state, &cfg.viewport_sync, false);
            });
    }
}

fn render_table_view_button(ui: &mut Ui, has_table_content: bool) -> bool {
    let mut table_btn = a11y::focusable_action_button(
        ui,
        has_table_content,
        egui::Button::new("Table View"),
        Some("Table View"),
    );
    if !has_table_content {
        table_btn = table_btn.accessible_tooltip("No tabular data points available for this plot");
    }
    has_table_content && table_btn.clicked()
}

fn render_collapse_toolbar_button(ui: &mut Ui, mem: &mut PlotMemory) {
    let collapse_btn = egui::Button::new("▲").min_size(egui::vec2(24.0, 24.0));
    if a11y::focusable_action_button(
        ui,
        ui.is_enabled(),
        collapse_btn,
        Some("Collapse plot toolbar"),
    )
    .accessible_tooltip("Collapse toolbar (restore via right-click menu or Plot Settings)")
    .clicked()
    {
        mem.toolbar_collapsed = true;
        ui.ctx().request_repaint();
    }
}

/// Renders the docked horizontal plot header, compacting secondary actions on narrow split panes.
pub(crate) fn render_plot_top_toolbar(
    ui: &mut Ui,
    cfg: &PlotToolbarConfig<'_, '_>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let inner_rect = cfg.header_rect.shrink2(egui::vec2(2.0, 2.0));
    let mut header_ui = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(("plot_docked_header", cfg.plot_id))
            .max_rect(inner_rect)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    header_ui.set_clip_rect(cfg.header_rect.intersect(ui.clip_rect()));
    header_ui.spacing_mut().interact_size.x = header_ui.spacing().interact_size.x.max(24.0);
    header_ui.spacing_mut().interact_size.y = header_ui.spacing().interact_size.y.max(24.0);
    header_ui.spacing_mut().button_padding = egui::vec2(5.0, 3.0);
    header_ui.spacing_mut().item_spacing = egui::vec2(4.0, 2.0);

    render_csv_toolbar_controls(&mut header_ui, cfg, mem, access_state);

    let show_inline_table = cfg.header_rect.width() >= 340.0;
    if show_inline_table && render_table_view_button(&mut header_ui, cfg.has_table_content) {
        access_state.show_table = !access_state.show_table;
    }

    if cfg.header_rect.width() >= NARROW_PLOT_TOOLBAR_WIDTH {
        render_secondary_toolbar_actions(&mut header_ui, cfg, access_state, false);
        render_import_toast(&mut header_ui, access_state);
    } else {
        header_ui.menu_button("⋯ More", |ui| {
            if !show_inline_table && render_table_view_button(ui, cfg.has_table_content) {
                access_state.show_table = !access_state.show_table;
                ui.close();
            }
            render_secondary_toolbar_actions(ui, cfg, access_state, true);
        });
    }

    render_collapse_toolbar_button(&mut header_ui, mem);
}
