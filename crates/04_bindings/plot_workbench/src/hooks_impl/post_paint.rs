//! Post-paint workbench chrome orchestration: toolbar, axes, modals, context menu,
//! deferred export capture, and persistence snapshot synchronization.

use egui::{Color32, Response, Ui};
use egui_plot::{PlotItem, PlotMemory, SharedPoints, hooks::AfterPlotPaintedParams};

use crate::{
    a11y, data_table, export, export_modal, export_primitives,
    fit_overlay::{self, FitOverlayStatus},
    hooks_impl::{
        context_menu::{self, PlotContextMenuArgs},
        keyboard, modals,
        session::{WorkbenchFrameSession, downcast_sidecar},
    },
    latex, plot_overlays,
    poi::CriticalPoint,
    runtime_cache::CachedItemSeries,
    sidecar_3d::Plot3DSeriesSidecar,
    snapshot,
    state::AccessState,
};

/// Runs all post-paint workbench chrome, modals, context menu, capture, and persistence sync.
pub(crate) fn run_after_plot_painted(
    ui: &mut Ui,
    mut session: WorkbenchFrameSession,
    params: &AfterPlotPaintedParams<'_>,
    response: &Response,
    mem: &mut PlotMemory,
    items: &mut [Box<dyn PlotItem + '_>],
) {
    let sidecar_3d = downcast_sidecar(params.sidecar_3d);
    let access_state = &mut session.access_state;

    handle_csv_and_settings_toggle(ui, params, response, mem, access_state);

    let has_fit_candidates = paint_fit_overlay_if_enabled(
        ui,
        params,
        &session.base_series_for_menu,
        &session.fit_status,
        access_state,
    );

    let has_table_content = update_plot_a11y_label(
        ui,
        params,
        response,
        items,
        sidecar_3d,
        &session.critical_points,
    );

    let toolbar_ctx = ToolbarRenderContext {
        items,
        item_shared_points: &session.item_shared_points,
        base_series_for_menu: &session.base_series_for_menu,
        sidecar_3d,
        fit_status: &session.fit_status,
        has_table_content,
        has_fit_candidates,
    };
    render_toolbar_and_axes(ui, params, &toolbar_ctx, mem, access_state);

    let modals_ctx = ModalsRenderContext {
        items,
        item_shared_points: &session.item_shared_points,
        lazy_accessible_datasets: session.lazy_accessible_datasets.as_deref(),
        sidecar_3d,
        critical_points: &session.critical_points,
    };
    render_workbench_modals(ui, params, &modals_ctx, mem, access_state);
    sync_access_state_to_memory(ui, mem, access_state);

    handle_pointer_and_menu(
        ui,
        response,
        params,
        items,
        &mut session,
        (sidecar_3d, has_table_content),
        mem,
    );

    capture_deferred_exports(
        ui.ctx(),
        items,
        &session.item_shared_points,
        sidecar_3d,
        session.items_hash,
    );
    finalize_persistence_and_screenshots(ui, params, sidecar_3d, mem, session.access_state);
}

fn handle_pointer_and_menu(
    ui: &mut Ui,
    response: &Response,
    params: &AfterPlotPaintedParams<'_>,
    items: &[Box<dyn PlotItem + '_>],
    session: &mut WorkbenchFrameSession,
    (sidecar_3d, has_table_content): (Option<&Plot3DSeriesSidecar>, bool),
    mem: &mut PlotMemory,
) {
    let menu_args = PlotContextMenuArgs {
        params,
        items,
        item_shared_points: &session.item_shared_points,
        base_series_for_menu: &session.base_series_for_menu,
        sidecar_3d,
        fit_status: &session.fit_status,
        has_table_content,
    };
    context_menu::handle_canvas_pointer_interactions(
        ui,
        response,
        params,
        &session.critical_points,
        mem,
        &mut session.access_state,
    );
    context_menu::show_plot_context_menu(response, &menu_args, mem, &mut session.access_state);
}

fn paint_fit_overlay_if_enabled(
    ui: &mut Ui,
    params: &AfterPlotPaintedParams<'_>,
    base_series_for_menu: &[crate::runtime_cache::CachedItemSeries],
    fit_status: &fit_overlay::FitOverlayStatus,
    access_state: &mut AccessState,
) -> bool {
    let has_fit_candidates = params.allow_2d_analysis
        && base_series_for_menu
            .iter()
            .any(|entry| entry.points.len() >= 2);
    if params.allow_2d_analysis {
        let fit_layout = fit_overlay::FitOverlayLayout {
            plot_rect: params.plot_rect,
            legend_placement: params.legend_placement,
            right_controls_rect: params.right_controls_rect,
            dataset_idx: access_state.fit_dataset_idx,
        };
        fit_overlay::paint_fit_status_overlay(ui, &fit_layout, fit_status, access_state);
    }
    has_fit_candidates
}

fn handle_csv_and_settings_toggle(
    ui: &mut Ui,
    params: &AfterPlotPaintedParams<'_>,
    response: &Response,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    data_table::set_data_table_allow_csv_import(ui.ctx(), params.plot_id, params.allow_csv_import);
    if let Some(status) = export::drain_import_status(ui.ctx(), params.plot_id)
        && params.allow_csv_import
    {
        access_state.import_toast = Some(status);
    }
    plot_overlays::handle_plot_csv_inputs(
        ui,
        response,
        params.plot_rect,
        params.plot_id,
        params.allow_csv_import,
        mem,
        access_state,
    );
    if ui.ctx().data_mut(|d| {
        d.get_temp::<bool>(params.plot_id.with("toggle_settings"))
            .unwrap_or(false)
    }) {
        if !params.scene_3d_mode {
            access_state.show_settings_modal = !access_state.show_settings_modal;
        }
        ui.ctx()
            .data_mut(|d| d.insert_temp(params.plot_id.with("toggle_settings"), false));
    }
}

fn update_plot_a11y_label(
    ui: &Ui,
    params: &AfterPlotPaintedParams<'_>,
    response: &Response,
    items: &[Box<dyn PlotItem + '_>],
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
    critical_points: &[CriticalPoint],
) -> bool {
    let logical_item_count = items
        .iter()
        .filter(|it| !it.is_companion_visual_only())
        .count();
    let series_count = sidecar_3d
        .filter(|s| !s.series().is_empty())
        .map_or(logical_item_count, |s| s.series().len());
    let has_3d_export_points = sidecar_3d.is_some_and(Plot3DSeriesSidecar::has_export_points);
    let has_any_export_points = has_3d_export_points || items.iter().any(|it| it.has_any_points());
    let has_table_content = has_any_export_points
        || !critical_points.is_empty()
        || (params.allow_csv_import && items.is_empty());
    let plot_a11y_label = match params.title {
        Some(t) => format!(
            "Interactive Plot ({}), {series_count} series",
            latex::format_math_for_speech(t)
        ),
        None => format!("Interactive Plot, {series_count} series"),
    };
    let plot_enabled = ui.is_enabled();
    response.widget_info({
        let label = plot_a11y_label.clone();
        move || egui::WidgetInfo::labeled(egui::WidgetType::Other, plot_enabled, label.clone())
    });
    ui.ctx().accesskit_node_builder(response.id, |builder| {
        builder.set_role(egui::accesskit::Role::GraphicsDocument);
        builder.set_label(plot_a11y_label);
    });
    has_table_content
}

struct ToolbarRenderContext<'a, 'b> {
    items: &'a [Box<dyn PlotItem + 'b>],
    item_shared_points: &'a [SharedPoints],
    base_series_for_menu: &'a [CachedItemSeries],
    sidecar_3d: Option<&'a Plot3DSeriesSidecar>,
    fit_status: &'a FitOverlayStatus,
    has_table_content: bool,
    has_fit_candidates: bool,
}

fn render_toolbar_and_axes(
    ui: &mut Ui,
    params: &AfterPlotPaintedParams<'_>,
    ctx: &ToolbarRenderContext<'_, '_>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if params.header_h > 0.0 {
        let toolbar_cfg = plot_overlays::PlotToolbarConfig {
            plot_id: params.plot_id,
            header_rect: params.header_rect,
            allow_csv_import: params.allow_csv_import,
            allow_2d_analysis: params.allow_2d_analysis,
            scene_3d_mode: params.scene_3d_mode,
            has_table_content: ctx.has_table_content,
            has_fit_candidates: ctx.has_fit_candidates,
            items: ctx.items,
            item_shared_points: ctx.item_shared_points,
            base_series_for_menu: ctx.base_series_for_menu,
            sidecar_3d: ctx.sidecar_3d,
            fit_status: ctx.fit_status,
            viewport_sync: plot_overlays::OverlayViewportSync {
                data_aspect: params.data_aspect,
                linked_axes: params.linked_axes,
                default_auto_bounds: params.default_auto_bounds,
            },
        };
        plot_overlays::render_plot_top_toolbar(ui, &toolbar_cfg, mem, access_state);
    }

    let axis_cfg = a11y::PlotAxisInteractionConfig {
        plot_id: params.plot_id,
        plot_rect: params.plot_rect,
        allow_axis_zoom_drag: params.allow_axis_zoom_drag,
        data_aspect: params.data_aspect,
        linked_axes: params.linked_axes,
        auto_content_bounds: params.auto_content_bounds,
        default_auto_bounds: params.default_auto_bounds,
    };
    let mut transform = mem.transform();
    let mut target = a11y::axis_zoom::AxisZoomTarget {
        transform: &mut transform,
        auto_bounds: &mut mem.auto_bounds,
    };
    a11y::handle_plot_axis_interactions(
        ui,
        &mut target,
        &axis_cfg,
        params.x_axis_responses,
        params.y_axis_responses,
        &mut |ui, target| {
            egui_plot::apply_aspect_and_sync_linked_parts(
                ui,
                target.transform,
                *target.auto_bounds,
                axis_cfg.data_aspect,
                axis_cfg.linked_axes,
                axis_cfg.default_auto_bounds,
            );
        },
    );
    mem.set_transform(transform);
}

struct ModalsRenderContext<'a, 'b> {
    items: &'a [Box<dyn PlotItem + 'b>],
    item_shared_points: &'a [SharedPoints],
    lazy_accessible_datasets: Option<&'a [(String, SharedPoints, Color32)]>,
    sidecar_3d: Option<&'a Plot3DSeriesSidecar>,
    critical_points: &'a [CriticalPoint],
}

fn render_workbench_modals(
    ui: &Ui,
    params: &AfterPlotPaintedParams<'_>,
    ctx: &ModalsRenderContext<'_, '_>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    render_data_table_modal(ui, params, ctx, access_state);
    render_export_modal(ui, params, ctx, mem, access_state);
    if !params.scene_3d_mode {
        modals::show_plot_settings_modal(
            ui,
            params.plot_id,
            params.title,
            params.show_toolbar,
            mem,
            access_state,
        );
    }
    modals::show_add_callout_modal(ui, params.plot_id, params.title, access_state);
    modals::show_edit_callout_modal(ui, params.plot_id, params.title, mem, access_state);
}

fn render_data_table_modal(
    ui: &Ui,
    params: &AfterPlotPaintedParams<'_>,
    ctx: &ModalsRenderContext<'_, '_>,
    access_state: &mut AccessState,
) {
    let table_title = modals::format_modal_title("Data Table", params.title);
    if let Some(sidecar) = ctx.sidecar_3d {
        data_table::show_data_table_modal_3d(
            ui.ctx(),
            params.plot_id,
            &table_title,
            &mut access_state.show_table,
            &mut access_state.data_table,
            sidecar.series(),
        );
    } else {
        let storage;
        let table_datasets: &[(String, SharedPoints, Color32)] =
            if let Some(ds) = ctx.lazy_accessible_datasets {
                ds
            } else if access_state.show_table {
                storage =
                    keyboard::collect_shared_accessible_datasets(ctx.items, ctx.item_shared_points);
                storage.as_slice()
            } else {
                &[]
            };
        data_table::show_data_table_modal_with_shared_pois(
            ui.ctx(),
            params.plot_id,
            &table_title,
            &mut access_state.show_table,
            &mut access_state.data_table,
            table_datasets,
            ctx.critical_points,
        );
    }
}

fn render_export_modal(
    ui: &Ui,
    params: &AfterPlotPaintedParams<'_>,
    ctx: &ModalsRenderContext<'_, '_>,
    mem: &PlotMemory,
    access_state: &mut AccessState,
) {
    access_state.export_modal.options.log_x = mem.log_x;
    access_state.export_modal.options.log_y = mem.log_y;
    let export_title = modals::format_modal_title("Export High-Res Plot", params.title);
    let export_config = export_modal::ExportModalConfig {
        window_title: &export_title,
        id: params.plot_id,
        png_filename: "plot.png",
        svg_filename: "plot.svg",
        gif_filename: "plot.gif",
    };
    let mut export_source = export_modal::CallbackExportSource {
        datasets_fn: || keyboard::collect_export_datasets(ctx.items, ctx.item_shared_points),
        sample_frames_fn: |num_frames| {
            let ds = keyboard::collect_export_datasets(ctx.items, ctx.item_shared_points);
            export::sample_progressive_frames(&ds, num_frames)
        },
    };
    export_modal::show_export_modal(
        ui.ctx(),
        access_state.export_modal.bindings(),
        &export_config,
        &mut export_source,
    );
}

fn sync_access_state_to_memory(ui: &Ui, mem: &mut PlotMemory, access_state: &AccessState) {
    mem.show_settings_modal = access_state.show_settings_modal;
    if mem.log_x != access_state.log_x {
        mem.log_x = access_state.log_x;
        mem.auto_bounds.x = true;
        ui.ctx().request_repaint();
    }
    if mem.log_y != access_state.log_y {
        mem.log_y = access_state.log_y;
        mem.auto_bounds.y = true;
        ui.ctx().request_repaint();
    }
    mem.grid_density = access_state.grid_density;
    if mem.show_x_labels != access_state.show_x_labels {
        mem.show_x_labels = access_state.show_x_labels;
        mem.clear_x_axis_thickness();
        ui.ctx().request_repaint();
    }
    if mem.show_y_labels != access_state.show_y_labels {
        mem.show_y_labels = access_state.show_y_labels;
        mem.clear_y_axis_thickness();
        ui.ctx().request_repaint();
    }
    mem.show_hover = access_state.show_hover;
    mem.clamp_grid = access_state.clamp_grid;
}

fn capture_deferred_exports(
    ctx: &egui::Context,
    items: &mut [Box<dyn PlotItem + '_>],
    item_shared_points: &[SharedPoints],
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
    items_hash: u64,
) {
    let mut deferred_datasets = Vec::with_capacity(items.len());
    let mut deferred_primitives = Vec::with_capacity(items.len());
    let mut ignored_datasets = Vec::new();
    if let Some(sidecar) = sidecar_3d
        && !sidecar.series().is_empty()
    {
        for (name, shared) in sidecar.iter_shared_projected_2d() {
            deferred_datasets.push(egui_plot::DeferredDatasetEntry::SharedCoords {
                name: name.to_owned(),
                points: shared.clone(),
            });
        }
        for (idx, item) in items.iter_mut().enumerate() {
            let cached = item_shared_points.get(idx).filter(|pts| !pts.is_empty());
            item.append_deferred_export_with_cached(
                cached,
                &mut ignored_datasets,
                &mut deferred_primitives,
            );
        }
    } else {
        for (idx, item) in items.iter_mut().enumerate() {
            let cached = item_shared_points.get(idx).filter(|pts| !pts.is_empty());
            let dst = if item.is_companion_visual_only() {
                &mut ignored_datasets
            } else {
                &mut deferred_datasets
            };
            item.append_deferred_export_with_cached(cached, dst, &mut deferred_primitives);
        }
    }
    egui_plot::append_deferred_plot_datasets(ctx, deferred_datasets, items_hash);
    export_primitives::append_deferred_plot_primitives(ctx, deferred_primitives);
}

fn finalize_persistence_and_screenshots(
    ui: &mut Ui,
    params: &AfterPlotPaintedParams<'_>,
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
    mem: &PlotMemory,
    access_state: AccessState,
) {
    snapshot::sync_plot_after_show(
        ui.ctx(),
        &snapshot::AfterShowSyncParams {
            plot_key: params.plot_key,
            default_auto_bounds: params.default_auto_bounds,
            min_auto_bounds: params.min_auto_bounds,
            has_data_aspect: params.data_aspect.is_some(),
            allow_bounds_persist: params.allow_bounds_persist && sidecar_3d.is_none(),
            allow_2d_analysis: params.allow_2d_analysis,
            scene_3d_mode: params.scene_3d_mode,
        },
        mem,
        &access_state,
    );
    ui.data_mut(|d| d.insert_temp(params.plot_id, access_state));

    for event in ui.input(|i| i.raw.events.clone()) {
        if let egui::Event::Screenshot { image, .. } = event
            && let Ok(png_bytes) = export::color32_image_to_png(&image)
        {
            export::save_file_dialog("plot.png", &png_bytes, "PNG Image", &["png"]);
        }
    }
}
