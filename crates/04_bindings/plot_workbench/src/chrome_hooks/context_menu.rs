//! Callout pointer hit-testing and plot context menu rendering.

use egui::{Id, Pos2, Ui};
use egui_plot::{
    PlotPoint, PlotTransform, RenderPlotChromeArgs, SavedCallout, collect_export_datasets,
};

use crate::{
    a11y::{self, AccessibleTooltipExt as _},
    chrome_hooks::{AccessState, WorkbenchFrameState},
    export, fit_overlay, format, plot_overlays, poi_interaction,
};

fn hit_test_callout_badge(
    ui: &Ui,
    transform: &PlotTransform,
    callouts: &[SavedCallout],
    pos: Pos2,
) -> Option<usize> {
    for (idx, callout) in callouts.iter().enumerate().rev() {
        let label = if callout.label.is_empty() {
            let x_str = format::format_readout_value(callout.point[0], 2, 4);
            let y_str = format::format_readout_value(callout.point[1], 2, 4);
            format!("({x_str}, {y_str})")
        } else {
            callout.label.clone()
        };
        let galley = ui.painter().layout_no_wrap(
            label,
            egui::TextStyle::Small.resolve(ui.style()),
            egui::Color32::WHITE,
        );
        let frame_size = galley.size() + 2.0 * egui::Vec2::new(6.0, 4.0);
        let target_pos =
            transform.position_from_point(&PlotPoint::new(callout.point[0], callout.point[1]));
        let anchor_pos = target_pos + egui::Vec2::new(callout.offset[0], callout.offset[1]);
        let frame_rect = egui::Align2::CENTER_CENTER.anchor_size(anchor_pos, frame_size);
        if frame_rect.expand(4.0).contains(pos) {
            return Some(idx);
        }
    }
    None
}

pub(super) fn handle_callout_pointer_interactions(
    ui: &mut Ui,
    args: &mut RenderPlotChromeArgs<'_, '_>,
    frame: &mut WorkbenchFrameState,
) {
    let transform = args.mem.transform();
    if args.response.secondary_clicked()
        || (args.response.hovered()
            && ui
                .ctx()
                .input(|i| i.pointer.button_clicked(egui::PointerButton::Secondary)))
    {
        let click_pos = args
            .response
            .interact_pointer_pos()
            .or_else(|| ui.ctx().input(|i| i.pointer.interact_pos()))
            .or_else(|| ui.ctx().input(|i| i.pointer.latest_pos()))
            .unwrap_or_else(|| transform.position_from_point(&transform.bounds().center()));
        let plot_pt = transform.value_from_position(click_pos);
        frame.access_state.last_context_plot_pos = Some([plot_pt.x, plot_pt.y]);
    }

    if !args.allow_2d_analysis {
        return;
    }

    if args.response.clicked()
        && let Some(click_pos) = args
            .response
            .interact_pointer_pos()
            .or_else(|| ui.ctx().input(|i| i.pointer.interact_pos()))
    {
        if let Some(idx) = hit_test_callout_badge(ui, &transform, &args.mem.callouts, click_pos) {
            frame.access_state.editing_callout_idx = Some(idx);
            frame.access_state.edit_callout_text = args.mem.callouts[idx].label.clone();
            frame.access_state.edit_callout_offset = args.mem.callouts[idx].offset;
            frame.access_state.show_edit_callout_modal = true;
            args.response.request_focus();
        } else {
            let snap_px = args
                .cursor_snap_distance
                .unwrap_or_else(|| ui.style().interaction.interact_radius);
            let _ = poi_interaction::try_pin_clicked_poi(
                ui,
                click_pos,
                args.hovered_poi_idx,
                &frame.critical_points,
                &transform,
                snap_px,
                args.mem,
            );
        }
    }

    if args.hovered_poi_idx.is_some()
        || args
            .response
            .hover_pos()
            .and_then(|pos| hit_test_callout_badge(ui, &transform, &args.mem.callouts, pos))
            .is_some()
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
}

pub(super) fn render_plot_context_menu(
    args: &mut RenderPlotChromeArgs<'_, '_>,
    frame: &mut WorkbenchFrameState,
    has_table_content: bool,
) {
    let focus_widget_id = args.response.id;
    let transform = args.mem.transform();
    args.response.context_menu(|ui| {
        if args.allow_2d_analysis {
            render_callout_context_menu_items(
                ui,
                &transform,
                focus_widget_id,
                args.mem,
                &mut frame.access_state,
            );
            ui.separator();
        }
        if args.allow_csv_import {
            render_csv_context_menu_items(ui, args, &mut frame.access_state);
        }
        render_export_and_view_context_menu_items(
            ui,
            args,
            frame,
            focus_widget_id,
            has_table_content,
        );
        if args.allow_2d_analysis {
            ui.separator();
            ui.menu_button("Fit Curve", |ui| {
                fit_overlay::render_fit_curve_menu(
                    ui,
                    &frame.base_series_for_menu,
                    &mut frame.access_state,
                    true,
                    &frame.fit_status,
                );
            });
        }
    });
}

fn render_callout_context_menu_items(
    ui: &mut Ui,
    transform: &PlotTransform,
    focus_widget_id: Id,
    mem: &mut egui_plot::PlotMemory,
    access_state: &mut AccessState,
) {
    if ui.button("Add Callout").clicked() {
        let default_pt = access_state
            .last_context_plot_pos
            .or(mem.last_right_click_coord)
            .unwrap_or_else(|| [transform.bounds().center().x, transform.bounds().center().y]);
        access_state.new_callout_point = default_pt;
        access_state.new_callout_text = String::new();
        access_state.new_callout_offset = [30.0, -30.0];
        access_state.show_add_callout_modal = true;
        ui.ctx().memory_mut(|m| m.request_focus(focus_widget_id));
        ui.close();
    }
    if mem.callouts.is_empty() {
        return;
    }
    if ui.button("Clear All Callouts").clicked() {
        mem.callouts.clear();
        ui.close();
    }
    ui.menu_button("Delete Callout", |ui| {
        let mut to_remove = None;
        for (i, c) in mem.callouts.iter().enumerate() {
            let label = if c.label.is_empty() {
                format!("Callout #{} ({:.2}, {:.2})", i + 1, c.point[0], c.point[1])
            } else {
                format!("{}: ({:.2}, {:.2})", c.label, c.point[0], c.point[1])
            };
            if ui.button(label).clicked() {
                to_remove = Some(i);
                ui.close();
            }
        }
        if let Some(i) = to_remove {
            mem.callouts.remove(i);
        }
    });
}

fn render_csv_context_menu_items(
    ui: &mut Ui,
    args: &mut RenderPlotChromeArgs<'_, '_>,
    access_state: &mut AccessState,
) {
    if ui.button("Import CSV").clicked() {
        export::trigger_import_csv_for_plot(ui.ctx(), args.plot_id);
        ui.close();
    }
    if !args.mem.imported_datasets.is_empty() {
        let sync = plot_overlays::OverlayViewportSync {
            data_aspect: args.data_aspect,
            linked_axes: &args.linked_axes,
            default_auto_bounds: args.default_auto_bounds,
        };
        ui.menu_button("Overlays", |ui| {
            plot_overlays::render_overlays_menu_contents(ui, args.mem, access_state, &sync, true);
        });
    }
}

fn render_export_and_view_context_menu_items(
    ui: &mut Ui,
    args: &mut RenderPlotChromeArgs<'_, '_>,
    frame: &mut WorkbenchFrameState,
    focus_widget_id: Id,
    has_table_content: bool,
) {
    if ui.button("Save PNG").clicked() {
        frame.access_state.export_modal.open = true;
        ui.ctx().memory_mut(|m| m.request_focus(focus_widget_id));
        ui.close();
    }
    if ui.button("Export CSV").clicked() {
        if let Some(sidecar) = args.sidecar_3d.filter(|s| s.has_export_points()) {
            export::export_csv_3d(&sidecar.export_datasets_3d());
        } else {
            let export_datasets = collect_export_datasets(args.items, args.item_shared_points);
            export::export_csv(&export_datasets);
        }
        ui.close();
    }
    if ui.button("Export JSON").clicked() {
        if let Some(sidecar) = args.sidecar_3d.filter(|s| s.has_export_points()) {
            export::export_json_3d(&sidecar.export_datasets_3d());
        } else {
            let export_datasets = collect_export_datasets(args.items, args.item_shared_points);
            export::export_json(&export_datasets);
        }
        ui.close();
    }
    let mut table_btn = a11y::focusable_action_button(
        ui,
        has_table_content,
        egui::Button::new("Table View"),
        Some("Table View"),
    );
    if !has_table_content {
        table_btn = table_btn.accessible_tooltip("No tabular data points available for this plot");
    }
    if has_table_content && table_btn.clicked() {
        frame.access_state.show_table = !frame.access_state.show_table;
        if frame.access_state.show_table {
            ui.ctx().memory_mut(|m| m.request_focus(focus_widget_id));
        }
        ui.close();
    }
    if args.show_toolbar {
        let label = if args.mem.toolbar_collapsed {
            "Show Toolbar"
        } else {
            "Hide Toolbar"
        };
        if ui.button(label).clicked() {
            args.mem.toolbar_collapsed = !args.mem.toolbar_collapsed;
            ui.ctx().request_repaint();
            ui.close();
        }
    }
    if !args.scene_3d_mode && ui.button("🔧 Plot Settings").clicked() {
        frame.access_state.show_settings_modal = true;
        args.mem.show_settings_modal = true;
        ui.ctx().memory_mut(|m| m.request_focus(focus_widget_id));
        ui.close();
    }
}
