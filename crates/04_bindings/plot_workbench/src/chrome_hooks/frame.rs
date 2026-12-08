//! Per-frame workbench orchestration for fit overlays, POIs, toolbar, and modals.

use std::sync::Arc;

use egui::Ui;
use egui_plot::{
    InjectFitOverlaysArgs, InjectedFitOverlays, PreparePlotOverlaysArgs, PreparedWorkbenchFrame,
    RenderPlotChromeArgs, collect_shared_accessible_datasets,
};

use crate::{
    commands::CommandRegistryData,
    data_table, export,
    fit_overlay::{self, FitOverlayStatus},
    plot_overlays, poi_interaction, snapshot,
};

use super::{
    AccessState, WorkbenchFrameState, apply_dispatched_plot_action,
    context_menu::{handle_callout_pointer_interactions, render_plot_context_menu},
    load_frame_access_state, load_runtime_cache,
    modals::{
        render_add_callout_modal, render_edit_callout_modal, render_plot_settings_modal,
        sync_access_state_to_memory,
    },
    render_data_table_and_export_modals, store_runtime_cache,
    viewport_nav::{
        handle_focused_plot_dataset_keys, register_plot_dataset_commands_from_items,
        resolve_focused_plot_point,
    },
};

fn compute_frame_fit_status(
    ui: &mut Ui,
    args: &mut InjectFitOverlaysArgs<'_, '_>,
    runtime_cache: &mut crate::runtime_cache::PlotRuntimeCache,
    access_state: &mut AccessState,
) -> (
    Vec<crate::SharedPoints>,
    Vec<crate::runtime_cache::CachedItemSeries>,
    FitOverlayStatus,
) {
    let base_count = args.items.len();
    let mut item_shared_points = Vec::new();
    let mut base_series_for_menu = Vec::new();
    let fit_status = if args.allow_2d_analysis {
        item_shared_points.reserve(base_count + 2);
        for entry in runtime_cache.resolve_base_series(args.items) {
            item_shared_points.push(entry.points.clone());
            if !entry.companion_visual_only && !args.mem.hidden_items.contains(&entry.id) {
                base_series_for_menu.push(entry.clone());
            }
        }
        if access_state.fit_model.is_some() {
            let transform = args.mem.transform();
            fit_overlay::compute_and_inject_fit_items(
                ui,
                args.items,
                &base_series_for_menu,
                runtime_cache,
                access_state,
                &fit_overlay::FitAxisConfig {
                    transform: &transform,
                    log_x: args.mem.log_x,
                    log_y: args.mem.log_y,
                },
            )
        } else {
            access_state.custom_fit_error = None;
            access_state.last_fit_error_announced = None;
            runtime_cache.clear_fit();
            FitOverlayStatus::Inactive
        }
    } else {
        access_state.last_fit_error_announced = None;
        FitOverlayStatus::Inactive
    };
    if args.allow_2d_analysis {
        for item in &args.items[base_count..] {
            item_shared_points.push(item.extract_shared_points());
        }
    }
    (item_shared_points, base_series_for_menu, fit_status)
}

pub(super) fn inject_fit_overlays_frame(
    ui: &mut Ui,
    args: &mut InjectFitOverlaysArgs<'_, '_>,
) -> InjectedFitOverlays {
    let mut access_state = load_frame_access_state(ui, args.plot_id, args.mem);
    let mut runtime_cache = load_runtime_cache(ui.ctx(), args.plot_id);
    apply_dispatched_plot_action(
        ui.ctx(),
        args.allow_2d_analysis,
        args.scene_3d_mode,
        args.mem,
        &mut access_state,
    );
    if args.scene_3d_mode {
        access_state.log_x = false;
        access_state.log_y = false;
        access_state.show_settings_modal = false;
    }
    if !args.allow_2d_analysis {
        access_state.show_add_callout_modal = false;
        access_state.show_edit_callout_modal = false;
        access_state.focused_poi = None;
        runtime_cache.clear_fit();
    }
    let (item_shared_points, base_series_for_menu, fit_status) =
        compute_frame_fit_status(ui, args, &mut runtime_cache, &mut access_state);
    InjectedFitOverlays {
        item_shared_points,
        state: Some(Box::new(WorkbenchFrameState {
            access_state,
            runtime_cache,
            base_series_for_menu,
            fit_status,
            critical_points: Arc::from(&[][..]),
            lazy_accessible_datasets: None,
        })),
    }
}

pub(super) fn prepare_plot_overlays_frame(
    ui: &mut Ui,
    args: &mut PreparePlotOverlaysArgs<'_, '_>,
) -> PreparedWorkbenchFrame {
    let Some(mut frame) = args
        .state
        .take()
        .and_then(|s| s.downcast::<WorkbenchFrameState>().ok())
    else {
        return PreparedWorkbenchFrame::default();
    };
    frame.critical_points = if !args.allow_2d_analysis {
        Arc::from(&[][..])
    } else {
        frame.runtime_cache.resolve_critical_points(
            args.items,
            args.item_shared_points,
            &args.mem.transform(),
        )
    };
    register_plot_dataset_commands_from_items(
        ui.ctx(),
        args.items,
        args.sidecar_3d,
        frame.access_state.focused_item,
    );
    if !frame.critical_points.is_empty() {
        CommandRegistryData::register_poi_navigation(ui.ctx());
    }
    let has_a11y_dispatch =
        CommandRegistryData::has_pending_dispatch(ui.ctx(), "Plot Accessibility");
    let focused_or_dispatched = args.response.has_focus() || has_a11y_dispatch;
    frame.lazy_accessible_datasets =
        (focused_or_dispatched || frame.access_state.show_table).then(|| {
            args.sidecar_3d
                .map(egui_plot::Plot3DSeriesSidecar::accessible_shared_datasets_2d)
                .filter(|ds| !ds.is_empty())
                .unwrap_or_else(|| {
                    collect_shared_accessible_datasets(args.items, args.item_shared_points)
                })
        });
    let focused_point = update_prepared_focus(ui, args, &mut frame, focused_or_dispatched);
    let has_focused_poi = frame.access_state.focused_poi.is_some();
    PreparedWorkbenchFrame {
        focused_point,
        has_focused_poi,
        has_a11y_dispatch,
        state: Some(frame),
    }
}

fn update_prepared_focus(
    ui: &mut Ui,
    args: &PreparePlotOverlaysArgs<'_, '_>,
    frame: &mut WorkbenchFrameState,
    focused_or_dispatched: bool,
) -> Option<egui_plot::FocusedPlotPoint> {
    if focused_or_dispatched {
        if args.allow_2d_analysis {
            poi_interaction::handle_focused_plot_poi_keys(
                ui,
                &frame.critical_points,
                &mut frame.access_state,
            );
        }
        if let Some(ref ds) = frame.lazy_accessible_datasets {
            handle_focused_plot_dataset_keys(ui, ds, args.sidecar_3d, &mut frame.access_state);
        }
    } else if frame
        .access_state
        .focused_poi
        .is_some_and(|idx| idx >= frame.critical_points.len())
    {
        frame.access_state.focused_poi = None;
    }
    if args.response.has_focus() && frame.access_state.focused_poi.is_none() {
        frame.lazy_accessible_datasets.as_ref().and_then(|ds| {
            resolve_focused_plot_point(args.items, ds, args.sidecar_3d, &mut frame.access_state)
        })
    } else {
        None
    }
}

fn render_chrome_toolbar_and_fit(
    ui: &mut Ui,
    args: &mut RenderPlotChromeArgs<'_, '_>,
    frame: &mut WorkbenchFrameState,
) -> bool {
    let has_fit_candidates = args.allow_2d_analysis
        && frame
            .base_series_for_menu
            .iter()
            .any(|entry| entry.points.len() >= 2);
    if args.allow_2d_analysis {
        let fit_layout = fit_overlay::FitOverlayLayout {
            plot_rect: args.plot_rect,
            legend_placement: args.legend_placement,
            right_controls_rect: args.right_controls_rect,
            dataset_idx: frame.access_state.fit_dataset_idx,
        };
        fit_overlay::paint_fit_status_overlay(
            ui,
            &fit_layout,
            &frame.fit_status,
            &mut frame.access_state,
        );
    }
    let has_3d_pts = args
        .sidecar_3d
        .is_some_and(egui_plot::Plot3DSeriesSidecar::has_export_points);
    let has_table_content = has_3d_pts
        || args.items.iter().any(|it| it.has_any_points())
        || !frame.critical_points.is_empty()
        || (args.allow_csv_import && args.items.is_empty());
    if args.header_h > 0.0 {
        let toolbar_cfg = plot_overlays::PlotToolbarConfig {
            plot_id: args.plot_id,
            header_rect: args.header_rect,
            allow_csv_import: args.allow_csv_import,
            allow_2d_analysis: args.allow_2d_analysis,
            scene_3d_mode: args.scene_3d_mode,
            has_table_content,
            has_fit_candidates,
            items: args.items,
            item_shared_points: args.item_shared_points,
            base_series_for_menu: &frame.base_series_for_menu,
            sidecar_3d: args.sidecar_3d,
            fit_status: &frame.fit_status,
            viewport_sync: plot_overlays::OverlayViewportSync {
                data_aspect: args.data_aspect,
                linked_axes: &args.linked_axes,
                default_auto_bounds: args.default_auto_bounds,
            },
        };
        plot_overlays::render_plot_top_toolbar(ui, &toolbar_cfg, args.mem, &mut frame.access_state);
    }
    has_table_content
}

pub(super) fn render_plot_chrome_frame(ui: &mut Ui, mut args: RenderPlotChromeArgs<'_, '_>) {
    let Some(mut frame) = args
        .workbench_state
        .take()
        .and_then(|s| s.downcast::<WorkbenchFrameState>().ok())
    else {
        return;
    };
    data_table::set_data_table_allow_csv_import(ui.ctx(), args.plot_id, args.allow_csv_import);
    if let Some(status) = export::drain_import_status(ui.ctx(), args.plot_id)
        && args.allow_csv_import
    {
        frame.access_state.import_toast = Some(status);
    }
    plot_overlays::handle_plot_csv_inputs(
        ui,
        args.response,
        args.plot_rect,
        args.plot_id,
        args.allow_csv_import,
        args.mem,
        &mut frame.access_state,
    );
    if ui.ctx().data_mut(|d| {
        d.get_temp::<bool>(args.plot_id.with("toggle_settings"))
            .unwrap_or(false)
    }) {
        if !args.scene_3d_mode {
            frame.access_state.show_settings_modal = !frame.access_state.show_settings_modal;
        }
        ui.ctx()
            .data_mut(|d| d.insert_temp(args.plot_id.with("toggle_settings"), false));
    }
    let has_table_content = render_chrome_toolbar_and_fit(ui, &mut args, &mut frame);
    render_chrome_modals_and_sync(ui, &mut args, *frame, has_table_content);
}

fn render_chrome_modals_and_sync(
    ui: &mut Ui,
    args: &mut RenderPlotChromeArgs<'_, '_>,
    mut frame: WorkbenchFrameState,
    has_table_content: bool,
) {
    render_data_table_and_export_modals(ui, args, &mut frame);
    if !args.scene_3d_mode {
        render_plot_settings_modal(
            ui,
            args.plot_id,
            args.title,
            args.show_toolbar,
            args.mem,
            &mut frame.access_state,
        );
    }
    render_add_callout_modal(ui, args.plot_id, args.title, &mut frame.access_state);
    render_edit_callout_modal(
        ui,
        args.plot_id,
        args.title,
        args.mem,
        &mut frame.access_state,
    );
    sync_access_state_to_memory(ui.ctx(), args.mem, &frame.access_state);
    handle_callout_pointer_interactions(ui, args, &mut frame);
    render_plot_context_menu(args, &mut frame, has_table_content);
    snapshot::sync_plot_after_show(
        ui.ctx(),
        &snapshot::AfterShowSyncParams {
            plot_key: args.plot_key,
            default_auto_bounds: args.default_auto_bounds,
            min_auto_bounds: args.min_auto_bounds,
            has_data_aspect: args.data_aspect.is_some(),
            allow_bounds_persist: args.allow_bounds_persist,
            allow_2d_analysis: args.allow_2d_analysis,
            scene_3d_mode: args.scene_3d_mode,
        },
        args.mem,
        &frame.access_state,
    );
    let WorkbenchFrameState {
        access_state,
        runtime_cache,
        ..
    } = frame;
    store_runtime_cache(ui.ctx(), args.plot_id, runtime_cache);
    ui.data_mut(|d| d.insert_temp(args.plot_id, access_state));
}
