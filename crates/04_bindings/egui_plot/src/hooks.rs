//! Narrow extension hook trait allowing first-party workbench crates (such as `plot_workbench`)
//! to inject rich plot chrome, LaTeX label layout, accessibility controls, curve fitting,
//! critical-point overlays, callouts, and export workflows into `egui_plot` without introducing
//! upward crate dependencies.

use std::any::Any;
use std::sync::{Arc, RwLock};

use egui::{
    Color32, Context, FontId, Id, Pos2, Rect, Response, Shape, Stroke, TextStyle, Ui, Vec2b,
    text::LayoutJob,
};

use crate::{
    Corner, Cursor, PlotBounds, PlotItem, PlotMemory, PlotPoint, PlotTransform, PlotUi,
    export_types::ImportedDataset,
};

/// Keyboard-focused data point rendered with a highlight ring and coordinate readout.
#[derive(Clone, Debug)]
pub struct FocusedPlotPoint {
    /// Identifier of the owning [`PlotItem`].
    pub item_id: Id,
    /// Display name of the owning series.
    pub series_name: String,
    /// Projected or 2D plot coordinate.
    pub point: PlotPoint,
    /// Optional 3D world coordinate `[x, y, z]` when inspecting a 3D sidecar series.
    pub world_point: Option<[f64; 3]>,
    /// Series accent color for the focus marker.
    pub color: Color32,
}

/// Parameters for rendering a hover or keyboard-focused snapped point tooltip.
pub struct SnappedPointTooltipArgs<'a> {
    /// Screen-space anchor coordinate for the tooltip popup.
    pub anchor_pos: Pos2,
    /// Snapped 2D plot coordinate.
    pub point: [f64; 2],
    /// Optional 3D world coordinate `[x, y, z]`.
    pub world_point: Option<[f64; 3]>,
    /// Whether crosshair rulers are suppressed (e.g. 3D scenes).
    pub suppress_rulers: bool,
    /// Tooltip title (typically the series name).
    pub title: &'a str,
    /// Body lines paired with a `monospace` flag.
    pub body_lines: &'a [(String, bool)],
    /// Whether opening this tooltip should emit a screen-reader announcement.
    pub announce_on_open: bool,
}

/// Parameters passed to [`PlotChromeHooks::before_show`].
pub struct BeforeShowParams<'a> {
    /// Persistent plot widget identifier.
    pub plot_id: Id,
    /// Stable string key for persistence snapshots.
    pub plot_key: &'a str,
    /// Whether [`PlotMemory`] already existed prior to this frame.
    pub had_existing_mem: bool,
    /// Default auto-bounds flags configured on the plot builder.
    pub default_auto_bounds: Vec2b,
    /// Minimum auto-bounds configured on the plot builder.
    pub min_auto_bounds: PlotBounds,
    /// Whether bounds persistence is enabled for this plot.
    pub allow_bounds_persist: bool,
    /// Whether 2D analysis overlays (fits, POIs, callouts) are enabled.
    pub allow_2d_analysis: bool,
    /// Whether CSV overlay import is enabled for this plot.
    pub allow_csv_import: bool,
}

/// Parameters passed to [`PlotChromeHooks::prepare_items`].
pub struct PrepareItemsParams<'a> {
    /// Persistent plot widget identifier.
    pub plot_id: Id,
    /// Inner plot frame rectangle.
    pub plot_rect: Rect,
    /// Whether 2D analysis overlays (fits, POIs, callouts) are enabled.
    pub allow_2d_analysis: bool,
    /// Whether the plot is in 3D scene mode.
    pub scene_3d_mode: bool,
    /// Whether CSV overlay import is enabled for this plot.
    pub allow_csv_import: bool,
    /// Attached opaque 3D sidecar payload, if any.
    pub sidecar_3d: Option<&'a (dyn Any + Send + Sync)>,
    /// Plot area widget response.
    pub response: &'a Response,
}

/// Result returned by [`PlotChromeHooks::prepare_items`].
pub struct PreparedSessionOutput {
    /// Opaque per-frame workbench session state threaded through subsequent hook calls.
    pub session: Box<dyn Any>,
    /// Whether a persisted hover/focus tooltip is active for this frame.
    pub has_persisted_tooltip: bool,
    /// Whether a critical point (POI) is currently keyboard-focused.
    pub has_focused_poi: bool,
}

/// Parameters passed to [`PlotChromeHooks::after_legend_filter`].
pub struct AfterLegendParams<'a> {
    /// Persistent plot widget identifier.
    pub plot_id: Id,
    /// Whether 2D analysis overlays are enabled.
    pub allow_2d_analysis: bool,
    /// Plot area widget response.
    pub response: &'a Response,
    /// Attached opaque 3D sidecar payload, if any.
    pub sidecar_3d: Option<&'a (dyn Any + Send + Sync)>,
    /// Active plot transform.
    pub transform: &'a PlotTransform,
}

/// Parameters passed to [`PlotChromeHooks::after_plot_painted`].
pub struct AfterPlotPaintedParams<'a> {
    /// Persistent plot widget identifier.
    pub plot_id: Id,
    /// Stable string key for persistence snapshots.
    pub plot_key: &'a str,
    /// Optional human-readable plot title.
    pub title: Option<&'a str>,
    /// Top toolbar header rectangle.
    pub header_rect: Rect,
    /// Top toolbar height (`0.0` when hidden/collapsed).
    pub header_h: f32,
    /// Inner plot frame rectangle.
    pub plot_rect: Rect,
    /// Rendered legend corner and bounding rectangle, if visible.
    pub legend_placement: Option<(Corner, Rect)>,
    /// Reserved rectangle for right-side floating controls, if any.
    pub right_controls_rect: Option<Rect>,
    /// Whether the top toolbar is enabled on the plot builder.
    pub show_toolbar: bool,
    /// Whether the floating settings wrench button is shown.
    pub show_settings_button: bool,
    /// Whether CSV overlay import is enabled for this plot.
    pub allow_csv_import: bool,
    /// Whether 2D analysis overlays are enabled.
    pub allow_2d_analysis: bool,
    /// Whether the plot is in 3D scene mode.
    pub scene_3d_mode: bool,
    /// Whether bounds persistence is enabled.
    pub allow_bounds_persist: bool,
    /// Default auto-bounds flags.
    pub default_auto_bounds: Vec2b,
    /// Minimum auto-bounds.
    pub min_auto_bounds: PlotBounds,
    /// Optional locked data aspect ratio.
    pub data_aspect: Option<f32>,
    /// Optional linked-axes group and axis mask.
    pub linked_axes: &'a Option<(Id, Vec2b)>,
    /// Optional cursor snap distance in UI points.
    pub cursor_snap_distance: Option<f32>,
    /// Index of the hovered critical point, if any.
    pub hovered_poi_idx: Option<usize>,
    /// Attached opaque 3D sidecar payload, if any.
    pub sidecar_3d: Option<&'a (dyn Any + Send + Sync)>,
    /// Allocated X-axis widget responses and labels.
    pub x_axis_responses: &'a [(Response, String)],
    /// Allocated Y-axis widget responses and labels.
    pub y_axis_responses: &'a [(Response, String)],
    /// Computed auto-content bounds for reset/zoom synchronization.
    pub auto_content_bounds: PlotBounds,
    /// Axis-drag zoom permissions.
    pub allow_axis_zoom_drag: Vec2b,
}

/// Parameters passed to [`PlotChromeHooks::hover_poi`].
pub struct HoverPoiParams<'a> {
    /// Plot area widget response.
    pub plot_area_response: &'a Response,
    /// Current pointer position in screen coordinates.
    pub pointer: Pos2,
    /// Active plot transform.
    pub transform: &'a PlotTransform,
    /// Squared cursor snap distance in UI points.
    pub snap_dist_sq: f32,
    /// Whether X coordinates are shown in tooltips.
    pub show_x: bool,
    /// Whether Y coordinates are shown in tooltips.
    pub show_y: bool,
}

/// Return payload for [`PlotChromeHooks::hover_poi`]: active cursors, matched item id, snapped point, and POI index.
pub type HoveredPoiResult = (Vec<Cursor>, Option<Id>, Option<PlotPoint>, usize);

/// Extension hook interface implemented by `plot_workbench` and invoked by `egui_plot`.
pub trait PlotChromeHooks: Send + Sync + 'static {
    /// Parses a plot label (potentially containing inline LaTeX) into an [`egui::text::LayoutJob`].
    fn layout_label(&self, text: &str, style: TextStyle, ui: &Ui, color: Color32) -> LayoutJob {
        let font = style.resolve(ui.style());
        LayoutJob::single_section(text.to_owned(), egui::TextFormat::simple(font, color))
    }

    /// Parses a plot label with an explicit [`FontId`] into an [`egui::text::LayoutJob`].
    fn layout_label_with_font(&self, text: &str, font: FontId, color: Color32) -> LayoutJob {
        LayoutJob::single_section(text.to_owned(), egui::TextFormat::simple(font, color))
    }

    /// Formats mathematical text for screen-reader speech output.
    fn format_math_for_speech(&self, text: &str) -> String {
        text.to_owned()
    }

    /// Returns a high-contrast focus ring stroke against `bg`.
    fn focus_ring_stroke(&self, visuals: &egui::Visuals, _bg: Color32) -> Stroke {
        Stroke::new(2.0_f32, visuals.selection.stroke.color)
    }

    /// Returns an accessible marker color with sufficient contrast against `bg`.
    fn accessible_marker_color(
        &self,
        _visuals: &egui::Visuals,
        preferred: Color32,
        _bg: Color32,
    ) -> Color32 {
        preferred
    }

    /// Registers AccessKit metadata for a scrollable region (such as the plot legend).
    fn register_scroll_area_a11y(
        &self,
        _ctx: &Context,
        _id: Id,
        _label: &str,
        _vertical: bool,
        _horizontal: bool,
    ) {
    }

    /// Allocates an interactive axis response with optional drag-to-zoom and accessibility metadata.
    fn allocate_axis_response(
        &self,
        ui: &mut Ui,
        rect: Rect,
        allow_drag: bool,
        _is_x: bool,
        _label: &str,
    ) -> Response {
        let sense = if allow_drag {
            egui::Sense::drag()
        } else {
            egui::Sense::hover()
        };
        ui.allocate_rect(rect, sense)
    }

    /// Renders a keyboard-focusable action button (keeping focusable semantics when disabled).
    fn focusable_action_button(
        &self,
        ui: &mut Ui,
        enabled: bool,
        button: egui::Button<'_>,
        _label: Option<&str>,
    ) -> Response {
        ui.add_enabled(enabled, button)
    }

    /// Attaches an accessible hover/focus tooltip to `response`.
    fn attach_accessible_tooltip(&self, response: Response, text: &str) -> Response {
        response.on_hover_text(text)
    }

    /// Renders a snapped hover or keyboard-focus coordinate tooltip for a plot point.
    fn show_snapped_point_tooltip(
        &self,
        _plot_area_response: &Response,
        _args: SnappedPointTooltipArgs<'_>,
    ) {
    }

    /// Triggers an asynchronous CSV import dialog targeting `plot_id`.
    fn trigger_import_csv_for_plot(&self, _ctx: &Context, _plot_id: Id) {}

    /// Looks up a 3D world `[x, y, z]` coordinate from an opaque 3D sidecar payload.
    fn lookup_sidecar_3d_world_point(
        &self,
        _sidecar: &(dyn Any + Send + Sync),
        _item_id: Id,
        _elem_idx: usize,
        _projected: [f64; 2],
    ) -> Option<[f64; 3]> {
        None
    }

    /// Synchronizes persistence snapshots and drains newly imported CSV datasets before `build_fn`.
    fn before_show(&self, _ctx: &Context, _params: &BeforeShowParams<'_>, _mem: &mut PlotMemory) {}

    /// Injects imported CSV overlay series into `plot_ui`.
    fn render_imported_overlays(&self, _plot_ui: &mut PlotUi<'_>, _datasets: &[ImportedDataset]) {}

    /// Peeks cached per-item [`PlotBounds`] if `items` matches the runtime cache signature.
    fn peek_cached_item_bounds(
        &self,
        _mem: &PlotMemory,
        _items: &[Box<dyn PlotItem + '_>],
    ) -> Option<Vec<PlotBounds>> {
        None
    }

    /// Prepares per-frame workbench state (access state, curve-fit injection, tooltip pre-pass).
    fn prepare_items<'a>(
        &self,
        _ui: &mut Ui,
        _params: &PrepareItemsParams<'_>,
        _mem: &mut PlotMemory,
        _items: &mut Vec<Box<dyn PlotItem + 'a>>,
    ) -> PreparedSessionOutput {
        PreparedSessionOutput {
            session: Box::new(()),
            has_persisted_tooltip: false,
            has_focused_poi: false,
        }
    }

    /// Retains and reorders per-item cached points in `session` to match legend filtering/highlighting.
    fn retain_session_items(&self, _session: &mut dyn Any, _keep_order: &[usize]) {}

    /// Resolves critical points, handles dataset/POI/callout keyboard navigation, and returns
    /// any keyboard-focused plot point.
    fn after_legend_filter(
        &self,
        _ui: &mut Ui,
        _session: &mut dyn Any,
        _params: &AfterLegendParams<'_>,
        _mem: &mut PlotMemory,
        _items: &[Box<dyn PlotItem + '_>],
    ) -> Option<FocusedPlotPoint> {
        None
    }

    /// Appends critical-point (POI) marker shapes to `shapes`.
    fn paint_poi_markers(
        &self,
        _ui: &Ui,
        _session: &dyn Any,
        _transform: &PlotTransform,
        _shapes: &mut Vec<Shape>,
    ) {
    }

    /// Renders a persisted hover/focus tooltip if active in `session`.
    fn render_persisted_tooltip(
        &self,
        _session: &dyn Any,
        _plot_area_response: &Response,
        _show_x: bool,
        _show_y: bool,
        _has_sidecar_3d: bool,
    ) -> Option<(Vec<Cursor>, Option<Id>, Option<PlotPoint>)> {
        None
    }

    /// Tests whether `pointer` hovers a critical point and renders its active highlight/tooltip.
    fn hover_poi(
        &self,
        _ui: &Ui,
        _session: &dyn Any,
        _params: &HoverPoiParams<'_>,
        _shapes: &mut Vec<Shape>,
    ) -> Option<HoveredPoiResult> {
        None
    }

    /// Renders the currently keyboard-focused critical point if one is active in `session`.
    fn render_focused_poi(
        &self,
        _ui: &Ui,
        _session: &dyn Any,
        _plot_area_response: &Response,
        _transform: &PlotTransform,
        _show_x: bool,
        _show_y: bool,
        _shapes: &mut Vec<Shape>,
    ) -> Option<(Vec<Cursor>, Option<Id>, Option<PlotPoint>)> {
        None
    }

    /// Paints a focus highlight ring around the keyboard-focused callout badge, if any.
    fn paint_focused_callout_highlight(
        &self,
        _ui: &Ui,
        _session: &dyn Any,
        _plot_rect: Rect,
        _transform: &PlotTransform,
        _mem: &PlotMemory,
    ) {
    }

    /// Clears workbench-owned `egui::Context`-scoped frame captures (3D sidecar, primitives).
    fn clear_frame_captures(&self, _ctx: &Context) {}

    /// Runs post-paint workbench chrome: CSV inputs, fit status badge, top toolbar, axis keyboard
    /// interactions, data table modal, export modal, settings/callout modals, context menu,
    /// deferred export capture, persistence sync, and screenshot event handling.
    fn after_plot_painted(
        &self,
        _ui: &mut Ui,
        _session: Box<dyn Any>,
        _params: &AfterPlotPaintedParams<'_>,
        _response: &Response,
        _mem: &mut PlotMemory,
        _items: &mut [Box<dyn PlotItem + '_>],
    ) {
    }
}

/// Default no-op implementation used when no workbench hooks are registered.
#[derive(Debug, Default)]
pub struct NoopPlotChromeHooks;

impl PlotChromeHooks for NoopPlotChromeHooks {}

static REGISTERED_HOOKS: RwLock<Option<Arc<dyn PlotChromeHooks>>> = RwLock::new(None);
static NOOP_HOOKS: NoopPlotChromeHooks = NoopPlotChromeHooks;

/// Installs a process-wide [`PlotChromeHooks`] implementation.
pub fn register_plot_chrome_hooks(hooks: Arc<dyn PlotChromeHooks>) {
    if let Ok(mut slot) = REGISTERED_HOOKS.write() {
        *slot = Some(hooks);
    }
}

/// Returns the currently registered [`PlotChromeHooks`] implementation, or [`NoopPlotChromeHooks`].
#[must_use]
pub fn plot_chrome_hooks() -> Arc<dyn PlotChromeHooks> {
    REGISTERED_HOOKS
        .read()
        .ok()
        .and_then(|slot| slot.clone())
        .unwrap_or_else(|| Arc::new(NoopPlotChromeHooks))
}

/// Borrows the default no-op hooks singleton (used when only a lightweight fallback is needed).
#[must_use]
pub fn noop_plot_chrome_hooks() -> &'static dyn PlotChromeHooks {
    &NOOP_HOOKS
}
