//! Right-click plot context menu and callout/POI click-and-hover interaction helpers.

use egui::{Id, Response, Ui};
use egui_plot::{
    PlotItem, PlotMemory, PlotPoint, PlotTransform, SharedPoints, format::format_readout_value,
    hooks::AfterPlotPaintedParams,
};

use crate::{
    a11y::{self, AccessibleTooltipExt as _},
    callout_interaction, export, fit_overlay,
    hooks_impl::keyboard::collect_export_datasets,
    plot_overlays,
    poi::{self, CriticalPoint},
    runtime_cache::CachedItemSeries,
    sidecar_3d::Plot3DSeriesSidecar,
    state::AccessState,
};

/// Handles secondary-click coordinate tracking, callout/POI clicks, and hover cursor changes.
pub(crate) fn handle_canvas_pointer_interactions(
    ui: &Ui,
    response: &Response,
    params: &AfterPlotPaintedParams<'_>,
    critical_points: &[CriticalPoint],
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let transform = mem.transform();
    if response.secondary_clicked()
        || (response.hovered()
            && ui
                .ctx()
                .input(|i| i.pointer.button_clicked(egui::PointerButton::Secondary)))
    {
        let click_pos = response
            .interact_pointer_pos()
            .or_else(|| ui.ctx().input(|i| i.pointer.interact_pos()))
            .or_else(|| ui.ctx().input(|i| i.pointer.latest_pos()))
            .unwrap_or_else(|| transform.position_from_point(&transform.bounds().center()));
        let plot_pt = transform.value_from_position(click_pos);
        access_state.last_context_plot_pos = Some([plot_pt.x, plot_pt.y]);
    }

    if !params.allow_2d_analysis {
        return;
    }

    handle_callout_or_poi_click(ui, response, params, critical_points, mem, access_state);
    update_callout_or_poi_hover_cursor(ui, response, &transform, params.hovered_poi_idx, mem);
}

fn handle_callout_or_poi_click(
    ui: &Ui,
    response: &Response,
    params: &AfterPlotPaintedParams<'_>,
    critical_points: &[CriticalPoint],
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if !response.clicked() {
        return;
    }
    let Some(click_pos) = response
        .interact_pointer_pos()
        .or_else(|| ui.ctx().input(|i| i.pointer.interact_pos()))
    else {
        return;
    };
    let transform = mem.transform();
    let clicked_idx = mem
        .callouts
        .iter()
        .enumerate()
        .rev()
        .find_map(|(idx, callout)| {
            let frame_rect = callout_interaction::callout_badge_rect(ui, &transform, callout);
            frame_rect.expand(4.0).contains(click_pos).then_some(idx)
        });
    if let Some(idx) = clicked_idx {
        access_state.focused_callout = Some(idx);
        access_state.editing_callout_idx = Some(idx);
        access_state.edit_callout_text = mem.callouts[idx].label.clone();
        access_state.edit_callout_offset = mem.callouts[idx].offset;
        access_state.show_edit_callout_modal = true;
        response.request_focus();
    } else {
        let snap_px = params
            .cursor_snap_distance
            .unwrap_or_else(|| ui.style().interaction.interact_radius);
        let _ = poi::try_pin_clicked_poi(
            ui,
            click_pos,
            params.hovered_poi_idx,
            critical_points,
            &transform,
            snap_px,
            &mut mem.callouts,
        );
    }
}

fn update_callout_or_poi_hover_cursor(
    ui: &Ui,
    response: &Response,
    transform: &PlotTransform,
    hovered_poi_idx: Option<usize>,
    mem: &PlotMemory,
) {
    if hovered_poi_idx.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        return;
    }
    let Some(hover_pos) = response.hover_pos() else {
        return;
    };
    for callout in &mem.callouts {
        let label = if callout.label.is_empty() {
            let x_str = format_readout_value(callout.point[0], 2, 4);
            let y_str = format_readout_value(callout.point[1], 2, 4);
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
        if frame_rect.expand(4.0).contains(hover_pos) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            break;
        }
    }
}

/// Bundled context required to render the right-click plot context menu.
pub(crate) struct PlotContextMenuArgs<'a, 'b> {
    pub(crate) params: &'a AfterPlotPaintedParams<'a>,
    pub(crate) items: &'a [Box<dyn PlotItem + 'b>],
    pub(crate) item_shared_points: &'a [SharedPoints],
    pub(crate) base_series_for_menu: &'a [CachedItemSeries],
    pub(crate) sidecar_3d: Option<&'a Plot3DSeriesSidecar>,
    pub(crate) fit_status: &'a fit_overlay::FitOverlayStatus,
    pub(crate) has_table_content: bool,
}

/// Renders the right-click context menu on the plot area response.
pub(crate) fn show_plot_context_menu(
    response: &Response,
    args: &PlotContextMenuArgs<'_, '_>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let focus_widget_id = response.id;
    let params = args.params;
    response.context_menu(|ui| {
        if params.allow_2d_analysis {
            render_callout_menu_section(ui, focus_widget_id, mem, access_state);
            ui.separator();
        }
        if params.allow_csv_import {
            render_csv_menu_section(ui, params, mem, access_state);
        }
        render_export_and_view_menu_section(ui, focus_widget_id, args, mem, access_state);
        if params.allow_2d_analysis {
            ui.separator();
            ui.menu_button("Fit Curve", |ui| {
                fit_overlay::render_fit_curve_menu(
                    ui,
                    args.base_series_for_menu,
                    access_state,
                    true,
                    args.fit_status,
                );
            });
        }
    });
}

fn render_callout_menu_section(
    ui: &mut Ui,
    focus_widget_id: Id,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let transform = mem.transform();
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
        callout_interaction::clear_all_callouts(ui.ctx(), mem, access_state);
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
            callout_interaction::remove_callout_at(ui.ctx(), i, mem, access_state);
        }
    });
}

fn render_csv_menu_section(
    ui: &mut Ui,
    params: &AfterPlotPaintedParams<'_>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if ui.button("Import CSV").clicked() {
        export::trigger_import_csv_for_plot(ui.ctx(), params.plot_id);
        ui.close();
    }
    if !mem.imported_datasets.is_empty() {
        let sync = plot_overlays::OverlayViewportSync {
            data_aspect: params.data_aspect,
            linked_axes: params.linked_axes,
            default_auto_bounds: params.default_auto_bounds,
        };
        ui.menu_button("Overlays", |ui| {
            plot_overlays::render_overlays_menu_contents(ui, mem, access_state, &sync, true);
        });
    }
}

fn render_export_and_view_menu_section(
    ui: &mut Ui,
    focus_widget_id: Id,
    args: &PlotContextMenuArgs<'_, '_>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let params = args.params;
    if ui.button("Save PNG").clicked() {
        access_state.export_modal.open = true;
        ui.ctx().memory_mut(|m| m.request_focus(focus_widget_id));
        ui.close();
    }
    if ui.button("Export CSV").clicked() {
        if let Some(sidecar) = args.sidecar_3d.filter(|s| s.has_export_points()) {
            export::export_csv_3d(&sidecar.export_datasets_3d());
        } else {
            let ds = collect_export_datasets(args.items, args.item_shared_points);
            export::export_csv(&ds);
        }
        ui.close();
    }
    if ui.button("Export JSON").clicked() {
        if let Some(sidecar) = args.sidecar_3d.filter(|s| s.has_export_points()) {
            export::export_json_3d(&sidecar.export_datasets_3d());
        } else {
            let ds = collect_export_datasets(args.items, args.item_shared_points);
            export::export_json(&ds);
        }
        ui.close();
    }
    let mut table_btn = a11y::focusable_action_button(
        ui,
        args.has_table_content,
        egui::Button::new("Table View"),
        Some("Table View"),
    );
    if !args.has_table_content {
        table_btn = table_btn.accessible_tooltip("No tabular data points available for this plot");
    }
    if args.has_table_content && table_btn.clicked() {
        access_state.show_table = !access_state.show_table;
        if access_state.show_table {
            ui.ctx().memory_mut(|m| m.request_focus(focus_widget_id));
        }
        ui.close();
    }
    if params.show_toolbar {
        let label = if mem.toolbar_collapsed {
            "Show Toolbar"
        } else {
            "Hide Toolbar"
        };
        if ui.button(label).clicked() {
            mem.toolbar_collapsed = !mem.toolbar_collapsed;
            ui.ctx().request_repaint();
            ui.close();
        }
    }
    if !params.scene_3d_mode && ui.button("🔧 Plot Settings").clicked() {
        access_state.show_settings_modal = true;
        mem.show_settings_modal = true;
        ui.ctx().memory_mut(|m| m.request_focus(focus_widget_id));
        ui.close();
    }
}
