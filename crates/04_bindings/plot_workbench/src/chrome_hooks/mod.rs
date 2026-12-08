//! [`egui_plot::PlotChromeHooks`] implementation wiring workbench chrome into [`egui_plot::Plot`].

mod context_menu;
mod frame;
mod modals;
mod state;
mod viewport_nav;

use std::{any::Any, sync::Arc};

use egui::{Color32, Id, Pos2, Response, Shape, Stroke, TextStyle, Ui, Vec2b};
use egui_plot::{
    BeforePlotBuildArgs, Cursor, InjectFitOverlaysArgs, InjectedFitOverlays, PersistedPointTooltip,
    PlotChromeHooks, PlotHostServices, PlotMemory, PlotPoint, PlotTransform, PlotUi,
    PreparePlotOverlaysArgs, PreparedWorkbenchFrame, RenderPlotChromeArgs, SharedPoints,
    SnappedTooltipRequest, collect_export_datasets, collect_shared_accessible_datasets,
};

use crate::{
    a11y::{self, AccessibleTooltipExt as _},
    callout::PlotUiCalloutExt as _,
    commands::CommandRegistryData,
    data_table, export, export_modal,
    fit_overlay::{self, DispatchedPlotUiAction},
    latex, plot_overlays, poi_interaction,
    runtime_cache::PlotRuntimeCache,
    snapshot,
};

use self::{
    modals::format_modal_title,
    viewport_nav::{
        check_pan_key_command, check_viewport_key_command, register_plot_viewport_commands,
    },
};

/// Registers [`WorkbenchChromeHooks`] on `ctx` so every [`egui_plot::Plot`] rendered in `ctx`
/// automatically receives workbench toolbars, modals, overlays, LaTeX labels, and accessibility hooks.
pub fn install_plot_workbench(ctx: &egui::Context) {
    PlotHostServices::set_chrome_hooks(ctx, Arc::new(WorkbenchChromeHooks));
}

/// First-party [`PlotChromeHooks`] implementation connecting `plot_workbench` to `egui_plot`.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkbenchChromeHooks;

/// Per-plot transient accessibility, fit, modal, and callout interaction state.
pub(crate) use state::AccessState;
pub(crate) use state::WorkbenchFrameState;

fn load_frame_access_state(ui: &mut Ui, plot_id: Id, mem: &PlotMemory) -> AccessState {
    let mut access_state = ui
        .data_mut(|d| d.get_temp::<AccessState>(plot_id))
        .unwrap_or_else(|| AccessState {
            show_settings_modal: mem.show_settings_modal,
            log_x: mem.log_x,
            log_y: mem.log_y,
            grid_density: mem.grid_density,
            show_x_labels: mem.show_x_labels,
            show_y_labels: mem.show_y_labels,
            show_hover: mem.show_hover,
            clamp_grid: mem.clamp_grid,
            ..Default::default()
        });
    access_state.log_x = mem.log_x;
    access_state.log_y = mem.log_y;
    access_state.show_x_labels = mem.show_x_labels;
    access_state.show_y_labels = mem.show_y_labels;
    access_state.show_hover = mem.show_hover;
    access_state
}

pub(crate) fn load_runtime_cache(ctx: &egui::Context, plot_id: Id) -> PlotRuntimeCache {
    ctx.data(|d| {
        d.get_temp::<PlotRuntimeCache>(plot_id.with("workbench_runtime_cache"))
            .unwrap_or_default()
    })
}

pub(crate) fn invalidate_runtime_cache(ctx: &egui::Context, plot_id: Id) {
    ctx.data_mut(|d| {
        d.insert_temp(
            plot_id.with("workbench_runtime_cache"),
            PlotRuntimeCache::default(),
        );
    });
}

fn store_runtime_cache(ctx: &egui::Context, plot_id: Id, cache: PlotRuntimeCache) {
    ctx.data_mut(|d| d.insert_temp(plot_id.with("workbench_runtime_cache"), cache));
}

fn apply_dispatched_plot_action(
    ctx: &egui::Context,
    allow_2d_analysis: bool,
    scene_3d_mode: bool,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if let Some(ui_action) = fit_overlay::take_dispatched_plot_ui_action(ctx) {
        match ui_action {
            DispatchedPlotUiAction::SetFit(Some(ft)) if allow_2d_analysis => {
                access_state.fit_model = Some(ft);
                access_state.show_fit_overlay = true;
            }
            DispatchedPlotUiAction::SetFit(None) => {
                access_state.fit_model = None;
                access_state.show_fit_overlay = false;
            }
            DispatchedPlotUiAction::ToggleFitResiduals if allow_2d_analysis => {
                access_state.show_fit_residuals = !access_state.show_fit_residuals;
            }
            DispatchedPlotUiAction::ToggleDataTable => {
                access_state.show_table = !access_state.show_table;
            }
            DispatchedPlotUiAction::OpenPlotSettings if !scene_3d_mode => {
                access_state.show_settings_modal = true;
                mem.show_settings_modal = true;
            }
            _ => {}
        }
        ctx.request_repaint();
    }
}

fn render_data_table_and_export_modals(
    ui: &mut Ui,
    args: &RenderPlotChromeArgs<'_, '_>,
    frame: &mut WorkbenchFrameState,
) {
    let table_window_title = format_modal_title("Data Table", args.title);
    if let Some(sidecar) = args.sidecar_3d {
        data_table::show_data_table_modal_3d(
            ui.ctx(),
            args.plot_id,
            &table_window_title,
            &mut frame.access_state.show_table,
            &mut frame.access_state.data_table,
            sidecar.series(),
        );
    } else {
        let storage;
        let datasets: &[(String, SharedPoints, Color32)] =
            if let Some(ref ds) = frame.lazy_accessible_datasets {
                ds.as_slice()
            } else if frame.access_state.show_table {
                storage = collect_shared_accessible_datasets(args.items, args.item_shared_points);
                storage.as_slice()
            } else {
                &[]
            };
        data_table::show_data_table_modal_with_shared_pois(
            ui.ctx(),
            args.plot_id,
            &table_window_title,
            &mut frame.access_state.show_table,
            &mut frame.access_state.data_table,
            datasets,
            &frame.critical_points,
        );
    }

    frame.access_state.export_modal.options.log_x = args.mem.log_x;
    frame.access_state.export_modal.options.log_y = args.mem.log_y;
    let export_window_title = format_modal_title("Export High-Res Plot", args.title);
    let export_config = export_modal::ExportModalConfig {
        window_title: &export_window_title,
        id: args.plot_id,
        png_filename: "plot.png",
        svg_filename: "plot.svg",
        gif_filename: "plot.gif",
    };
    let mut export_source = export_modal::CallbackExportSource {
        datasets_fn: || collect_export_datasets(args.items, args.item_shared_points),
        sample_frames_fn: |num_frames| {
            let ds = collect_export_datasets(args.items, args.item_shared_points);
            export::sample_progressive_frames(&ds, num_frames)
        },
    };
    export_modal::show_export_modal(
        ui.ctx(),
        frame.access_state.export_modal.bindings(),
        &export_config,
        &mut export_source,
    );
}

impl PlotChromeHooks for WorkbenchChromeHooks {
    fn layout_plot_label(
        &self,
        text: &str,
        style: TextStyle,
        ui: &Ui,
        color: Color32,
    ) -> egui::text::LayoutJob {
        latex::parse_plot_label_to_layout_job(text, style, ui, color)
    }

    fn focus_ring_stroke(&self, visuals: &egui::Visuals, bg: Color32) -> Stroke {
        a11y::focus_ring_stroke(visuals, bg)
    }

    fn focusable_action_button(
        &self,
        ui: &mut Ui,
        enabled: bool,
        button: egui::Button<'_>,
        a11y_label: Option<&str>,
    ) -> Response {
        a11y::focusable_action_button(ui, enabled, button, a11y_label)
    }

    fn accessible_tooltip(&self, response: Response, text: &str) -> Response {
        response.accessible_tooltip(text)
    }

    fn preprocess_point_tooltip_frame(
        &self,
        response: &Response,
        is_active: bool,
    ) -> Option<PersistedPointTooltip> {
        a11y::preprocess_point_tooltip_frame(response, is_active).map(|s| PersistedPointTooltip {
            anchor_pos: s.anchor_pos,
            point: s.point,
            world_point: s.world_point,
            suppress_rulers: s.suppress_rulers,
            title: s.title,
            body_lines: s.body_lines,
        })
    }

    fn show_snapped_point_tooltip(&self, response: &Response, args: SnappedTooltipRequest<'_>) {
        a11y::show_snapped_point_tooltip(
            response,
            a11y::SnappedTooltipArgs {
                anchor_pos: args.anchor_pos,
                point: args.point,
                world_point: args.world_point,
                suppress_rulers: args.suppress_rulers,
                title: args.title,
                body_lines: args.body_lines,
                announce_on_open: args.announce_on_open,
            },
        );
    }

    fn set_action_announcement_active(&self, ctx: &egui::Context, active: bool) {
        a11y::set_action_announcement_active(ctx, active);
    }

    fn is_action_announcement_active(&self, ctx: &egui::Context) -> bool {
        a11y::is_action_announcement_active(ctx)
    }

    fn legend_check_isolate_trigger(&self, ui: &Ui, response: &Response) -> bool {
        use crate::commands::{CommandTarget, CommandTrigger};
        CommandRegistryData::register_and_check(
            ui.ctx(),
            "Isolate Plot",
            "Toggle isolating the focused legend item",
            CommandTrigger::Key(egui::Key::I),
            false,
            "Plot Legend",
            CommandTarget {
                ui: Some(ui),
                response: Some(response),
            },
        ) || (response.clicked() && ui.input(|i| i.modifiers.alt))
    }

    fn legend_take_dispatched_isolate(&self, ctx: &egui::Context) -> bool {
        CommandRegistryData::take_dispatched(ctx, "Plot Legend", "Isolate Plot")
    }

    fn legend_trigger_import_csv(&self, ctx: &egui::Context, plot_id: Id) {
        export::trigger_import_csv_for_plot(ctx, plot_id);
    }

    fn register_viewport_commands(
        &self,
        ctx: &egui::Context,
        zoom_enabled: bool,
        pan_axes: Vec2b,
        reset_enabled: bool,
    ) {
        register_plot_viewport_commands(ctx, zoom_enabled, pan_axes, reset_enabled);
    }

    fn has_pending_viewport_dispatch(&self, ctx: &egui::Context) -> bool {
        CommandRegistryData::has_pending_dispatch(ctx, "Plot Viewport")
    }

    fn check_viewport_key(&self, ui: &Ui, name: &str, desc: &str, key: egui::Key) -> bool {
        check_viewport_key_command(ui, name, desc, key)
    }

    fn check_pan_key(&self, ui: &Ui, name: &str, desc: &str, key: egui::Key) -> bool {
        check_pan_key_command(ui, name, desc, key)
    }

    fn before_plot_build(
        &self,
        ctx: &egui::Context,
        args: &BeforePlotBuildArgs<'_>,
        mem: &mut PlotMemory,
    ) {
        snapshot::sync_plot_before_show(
            ctx,
            &snapshot::BeforeShowSyncParams {
                plot_id: args.plot_id,
                plot_key: args.plot_key,
                had_existing_mem: args.had_existing_mem,
                default_auto_bounds: args.default_auto_bounds,
                min_auto_bounds: args.min_auto_bounds,
                allow_bounds_persist: args.allow_bounds_persist,
                allow_2d_analysis: args.allow_2d_analysis,
            },
            mem,
        );
        let newly_imported = export::drain_imported_datasets(ctx, args.plot_id);
        if args.allow_csv_import && !newly_imported.is_empty() {
            plot_overlays::merge_imported_datasets(&mut mem.imported_datasets, newly_imported);
        }
    }

    fn after_plot_build(
        &self,
        plot_ui: &mut PlotUi<'_>,
        mem: &mut PlotMemory,
        allow_csv_import: bool,
        allow_2d_analysis: bool,
    ) {
        if allow_csv_import {
            plot_overlays::render_imported_overlays(plot_ui, &mem.imported_datasets);
        }
        if allow_2d_analysis {
            for saved in &mem.callouts {
                plot_ui.callout(crate::callout::saved_to_callout(saved));
            }
        }
    }

    fn inject_fit_overlays(
        &self,
        ui: &mut Ui,
        args: &mut InjectFitOverlaysArgs<'_, '_>,
    ) -> InjectedFitOverlays {
        frame::inject_fit_overlays_frame(ui, args)
    }

    fn prepare_plot_overlays(
        &self,
        ui: &mut Ui,
        args: &mut PreparePlotOverlaysArgs<'_, '_>,
    ) -> PreparedWorkbenchFrame {
        frame::prepare_plot_overlays_frame(ui, args)
    }

    fn paint_poi_markers(
        &self,
        ui: &Ui,
        transform: &PlotTransform,
        state: &dyn Any,
        shapes: &mut Vec<Shape>,
    ) {
        if let Some(frame) = state.downcast_ref::<WorkbenchFrameState>() {
            poi_interaction::paint_critical_point_markers(
                ui,
                transform,
                &frame.critical_points,
                shapes,
            );
        }
    }

    fn render_focused_poi(
        &self,
        ui: &Ui,
        response: &Response,
        transform: &PlotTransform,
        show_x: bool,
        show_y: bool,
        state: &dyn Any,
        shapes: &mut Vec<Shape>,
    ) -> Option<(Vec<Cursor>, Id, PlotPoint)> {
        let frame = state.downcast_ref::<WorkbenchFrameState>()?;
        let poi = frame.critical_points.get(frame.access_state.focused_poi?)?;
        let (cursors, pt) = poi_interaction::render_active_poi(
            ui,
            response,
            transform,
            poi,
            poi_interaction::PoiRenderOptions {
                show_x,
                show_y,
                keyboard_focused: true,
            },
            shapes,
        );
        Some((cursors, poi.item_id, pt))
    }

    fn hover_poi(
        &self,
        ui: &Ui,
        response: &Response,
        transform: &PlotTransform,
        pointer: Pos2,
        show_x: bool,
        show_y: bool,
        state: &dyn Any,
        shapes: &mut Vec<Shape>,
    ) -> Option<(Vec<Cursor>, Id, PlotPoint, usize)> {
        let frame = state.downcast_ref::<WorkbenchFrameState>()?;
        let snap_dist_sq = ui.style().interaction.interact_radius.powi(2);
        let (poi_idx, _) = poi_interaction::find_closest_poi(
            &frame.critical_points,
            pointer,
            transform,
            snap_dist_sq,
        )?;
        let poi = &frame.critical_points[poi_idx];
        let (cursors, pt) = poi_interaction::render_active_poi(
            ui,
            response,
            transform,
            poi,
            poi_interaction::PoiRenderOptions {
                show_x,
                show_y,
                keyboard_focused: false,
            },
            shapes,
        );
        Some((cursors, poi.item_id, pt, poi_idx))
    }

    fn render_plot_chrome(&self, ui: &mut Ui, args: RenderPlotChromeArgs<'_, '_>) {
        frame::render_plot_chrome_frame(ui, args);
    }

    fn handle_screenshot_event(&self, image: &egui::ColorImage) {
        if let Ok(png_bytes) = export::color32_image_to_png(image) {
            export::save_file_dialog("plot.png", &png_bytes, "PNG Image", &["png"]);
        }
    }
}
