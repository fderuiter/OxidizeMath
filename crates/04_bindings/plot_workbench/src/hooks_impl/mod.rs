//! Implementation of [`egui_plot::hooks::PlotChromeHooks`] wiring `plot_workbench` features
//! into [`egui_plot::Plot`].

mod context_menu;
mod keyboard;
mod modals;
mod post_paint;
mod session;

use std::any::Any;
use std::sync::{Arc, Once};

use egui::{
    Color32, Context, FontId, Id, Rect, Response, Shape, Stroke, TextStyle, Ui, text::LayoutJob,
};
use egui_plot::{
    Cursor, PlotBounds, PlotItem, PlotMemory, PlotPoint, PlotTransform, PlotUi,
    export_types::ImportedDataset,
    hooks::{
        AfterLegendParams, AfterPlotPaintedParams, BeforeShowParams, FocusedPlotPoint,
        HoverPoiParams, PlotChromeHooks, PrepareItemsParams, PreparedSessionOutput,
        SnappedPointTooltipArgs,
    },
};

use crate::{
    a11y::{self, AccessibleTooltipExt as _, SnappedTooltipArgs},
    callout_interaction, export, latex, plot_overlays, poi, snapshot,
};
use session::{WorkbenchFrameSession, downcast_sidecar, peek_runtime_cache};

/// Concrete [`PlotChromeHooks`] implementation supplying all first-party `plot_workbench`
/// chrome, LaTeX label layout, WCAG 2.2 AA accessibility controls, curve fitting, critical
/// points, callouts, and export workflows.
#[derive(Debug, Default)]
pub struct WorkbenchPlotChromeHooks;

/// Installs [`WorkbenchPlotChromeHooks`] as the active [`egui_plot::hooks::PlotChromeHooks`].
pub fn install_plot_chrome_hooks() {
    egui_plot::hooks::register_plot_chrome_hooks(Arc::new(WorkbenchPlotChromeHooks));
}

/// Ensures [`WorkbenchPlotChromeHooks`] has been installed at least once in this process.
pub(crate) fn ensure_plot_chrome_hooks_installed() {
    static HOOKS_INSTALLED: Once = Once::new();
    HOOKS_INSTALLED.call_once(install_plot_chrome_hooks);
}

impl PlotChromeHooks for WorkbenchPlotChromeHooks {
    fn layout_label(&self, text: &str, style: TextStyle, ui: &Ui, color: Color32) -> LayoutJob {
        latex::parse_plot_label_to_layout_job(text, style, ui, color)
    }

    fn layout_label_with_font(&self, text: &str, font: FontId, color: Color32) -> LayoutJob {
        latex::parse_plot_label_with_font(text, font, color)
    }

    fn format_math_for_speech(&self, text: &str) -> String {
        latex::format_math_for_speech(text)
    }

    fn focus_ring_stroke(&self, visuals: &egui::Visuals, bg: Color32) -> Stroke {
        a11y::focus_ring_stroke(visuals, bg)
    }

    fn accessible_marker_color(
        &self,
        visuals: &egui::Visuals,
        preferred: Color32,
        bg: Color32,
    ) -> Color32 {
        a11y::accessible_marker_color(visuals, preferred, bg)
    }

    fn register_scroll_area_a11y(
        &self,
        ctx: &Context,
        id: Id,
        label: &str,
        vertical: bool,
        horizontal: bool,
    ) {
        a11y::register_scroll_area_a11y(ctx, id, label, vertical, horizontal);
    }

    fn allocate_axis_response(
        &self,
        ui: &mut Ui,
        rect: Rect,
        allow_drag: bool,
        is_x: bool,
        label: &str,
    ) -> Response {
        a11y::allocate_plot_axis_response(ui, rect, allow_drag, is_x, label)
    }

    fn focusable_action_button(
        &self,
        ui: &mut Ui,
        enabled: bool,
        button: egui::Button<'_>,
        label: Option<&str>,
    ) -> Response {
        a11y::focusable_action_button(ui, enabled, button, label)
    }

    fn attach_accessible_tooltip(&self, response: Response, text: &str) -> Response {
        response.accessible_tooltip(text)
    }

    fn show_snapped_point_tooltip(
        &self,
        plot_area_response: &Response,
        args: SnappedPointTooltipArgs<'_>,
    ) {
        a11y::show_snapped_point_tooltip(
            plot_area_response,
            SnappedTooltipArgs {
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

    fn trigger_import_csv_for_plot(&self, ctx: &Context, plot_id: Id) {
        export::trigger_import_csv_for_plot(ctx, plot_id);
    }

    fn lookup_sidecar_3d_world_point(
        &self,
        sidecar: &(dyn Any + Send + Sync),
        item_id: Id,
        elem_idx: usize,
        projected: [f64; 2],
    ) -> Option<[f64; 3]> {
        downcast_sidecar(Some(sidecar)).and_then(|s| s.world_point(item_id, elem_idx, projected))
    }

    fn before_show(&self, ctx: &Context, params: &BeforeShowParams<'_>, mem: &mut PlotMemory) {
        snapshot::sync_plot_before_show(
            ctx,
            &snapshot::BeforeShowSyncParams {
                plot_id: params.plot_id,
                plot_key: params.plot_key,
                had_existing_mem: params.had_existing_mem,
                default_auto_bounds: params.default_auto_bounds,
                min_auto_bounds: params.min_auto_bounds,
                allow_bounds_persist: params.allow_bounds_persist,
                allow_2d_analysis: params.allow_2d_analysis,
            },
            mem,
        );
        let newly_imported = export::drain_imported_datasets(params.plot_id);
        if params.allow_csv_import {
            if !newly_imported.is_empty() {
                plot_overlays::merge_imported_datasets(&mut mem.imported_datasets, newly_imported);
            }
        } else {
            mem.imported_datasets.clear();
        }
    }

    fn render_imported_overlays(&self, plot_ui: &mut PlotUi<'_>, datasets: &[ImportedDataset]) {
        plot_overlays::render_imported_overlays(plot_ui, datasets);
    }

    fn peek_cached_item_bounds(
        &self,
        mem: &PlotMemory,
        items: &[Box<dyn PlotItem + '_>],
    ) -> Option<Vec<PlotBounds>> {
        peek_runtime_cache(mem)
            .and_then(|cache| cache.peek_matching_series(items))
            .map(|series| series.iter().map(|s| s.bounds).collect())
    }

    fn prepare_items<'a>(
        &self,
        ui: &mut Ui,
        params: &PrepareItemsParams<'_>,
        mem: &mut PlotMemory,
        items: &mut Vec<Box<dyn PlotItem + 'a>>,
    ) -> PreparedSessionOutput {
        session::prepare_session(ui, params, mem, items)
    }

    fn retain_session_items(&self, session: &mut dyn Any, keep_order: &[usize]) {
        let Some(frame) = session.downcast_mut::<WorkbenchFrameSession>() else {
            return;
        };
        if frame.item_shared_points.is_empty() {
            return;
        }
        let prev = std::mem::take(&mut frame.item_shared_points);
        frame.item_shared_points = keep_order
            .iter()
            .filter_map(|&idx| prev.get(idx).cloned())
            .collect();
    }

    fn after_legend_filter(
        &self,
        ui: &mut Ui,
        session: &mut dyn Any,
        params: &AfterLegendParams<'_>,
        mem: &mut PlotMemory,
        items: &[Box<dyn PlotItem + '_>],
    ) -> Option<FocusedPlotPoint> {
        let frame = session.downcast_mut::<WorkbenchFrameSession>()?;
        session::run_after_legend_filter(ui, frame, params, mem, items)
    }

    fn paint_poi_markers(
        &self,
        ui: &Ui,
        session: &dyn Any,
        transform: &PlotTransform,
        shapes: &mut Vec<Shape>,
    ) {
        let Some(frame) = session.downcast_ref::<WorkbenchFrameSession>() else {
            return;
        };
        poi::paint_critical_point_markers(ui, transform, &frame.critical_points, shapes);
    }

    fn render_persisted_tooltip(
        &self,
        session: &dyn Any,
        plot_area_response: &Response,
        show_x: bool,
        show_y: bool,
        has_sidecar_3d: bool,
    ) -> Option<(Vec<Cursor>, Option<Id>, Option<PlotPoint>)> {
        let frame = session.downcast_ref::<WorkbenchFrameSession>()?;
        let state = frame.persisted_tooltip.as_ref()?;
        let mut cursors = Vec::new();
        if !state.suppress_rulers && !has_sidecar_3d {
            if show_x {
                cursors.push(Cursor::Vertical { x: state.point[0] });
            }
            if show_y {
                cursors.push(Cursor::Horizontal { y: state.point[1] });
            }
        }
        a11y::show_snapped_point_tooltip(
            plot_area_response,
            SnappedTooltipArgs {
                anchor_pos: state.anchor_pos,
                point: state.point,
                world_point: state.world_point,
                suppress_rulers: state.suppress_rulers || has_sidecar_3d,
                title: &state.title,
                body_lines: &state.body_lines,
                announce_on_open: false,
            },
        );
        Some((
            cursors,
            None,
            Some(PlotPoint::new(state.point[0], state.point[1])),
        ))
    }

    fn hover_poi(
        &self,
        ui: &Ui,
        session: &dyn Any,
        params: &HoverPoiParams<'_>,
        shapes: &mut Vec<Shape>,
    ) -> Option<(Vec<Cursor>, Option<Id>, Option<PlotPoint>, usize)> {
        let frame = session.downcast_ref::<WorkbenchFrameSession>()?;
        let (poi_idx, _) = poi::find_closest_poi(
            &frame.critical_points,
            params.pointer,
            params.transform,
            params.snap_dist_sq,
        )?;
        let cp = &frame.critical_points[poi_idx];
        let opts = poi::interaction::ActivePoiRenderOptions {
            transform: params.transform,
            show_x: params.show_x,
            show_y: params.show_y,
            keyboard_focused: false,
        };
        let (cursors, pt) =
            poi::render_active_poi(ui, params.plot_area_response, cp, &opts, shapes);
        Some((cursors, Some(cp.item_id), Some(pt), poi_idx))
    }

    fn render_focused_poi(
        &self,
        ui: &Ui,
        session: &dyn Any,
        plot_area_response: &Response,
        transform: &PlotTransform,
        show_x: bool,
        show_y: bool,
        shapes: &mut Vec<Shape>,
    ) -> Option<(Vec<Cursor>, Option<Id>, Option<PlotPoint>)> {
        let frame = session.downcast_ref::<WorkbenchFrameSession>()?;
        let poi_idx = frame.access_state.focused_poi?;
        let cp = frame.critical_points.get(poi_idx)?;
        let opts = poi::interaction::ActivePoiRenderOptions {
            transform,
            show_x,
            show_y,
            keyboard_focused: true,
        };
        let (cursors, pt) = poi::render_active_poi(ui, plot_area_response, cp, &opts, shapes);
        Some((cursors, Some(cp.item_id), Some(pt)))
    }

    fn paint_focused_callout_highlight(
        &self,
        ui: &Ui,
        session: &dyn Any,
        plot_rect: Rect,
        transform: &PlotTransform,
        mem: &PlotMemory,
    ) {
        let Some(frame) = session.downcast_ref::<WorkbenchFrameSession>() else {
            return;
        };
        if let Some(callout) = frame
            .access_state
            .focused_callout
            .and_then(|idx| mem.callouts.get(idx))
        {
            callout_interaction::paint_focused_callout_highlight(ui, plot_rect, transform, callout);
        }
    }

    fn clear_frame_captures(&self, ctx: &Context) {
        crate::sidecar_3d::clear_last_plot_datasets_3d(ctx);
        crate::export_primitives::clear_last_plot_primitives(ctx);
    }

    fn after_plot_painted(
        &self,
        ui: &mut Ui,
        session: Box<dyn Any>,
        params: &AfterPlotPaintedParams<'_>,
        response: &Response,
        mem: &mut PlotMemory,
        items: &mut [Box<dyn PlotItem + '_>],
    ) {
        let Ok(frame) = session.downcast::<WorkbenchFrameSession>() else {
            return;
        };
        post_paint::run_after_plot_painted(ui, *frame, params, response, mem, items);
    }
}
