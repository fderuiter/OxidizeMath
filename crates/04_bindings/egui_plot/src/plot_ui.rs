use std::ops::RangeInclusive;

use egui::{Color32, Pos2, Response, Vec2, Vec2b};

use crate::{BoundsModification, PlotBounds, PlotItem, PlotPoint, PlotTransform};

/// Stack-allocated WCAG 2.2 AA (`>= 3.0:1`, all entries `>= 6.5:1`) automatic series palette for dark plots.
const AUTO_COLOR_DARK: [Color32; 8] = [
    Color32::from_rgb(96, 182, 255),
    Color32::from_rgb(255, 142, 76),
    Color32::from_rgb(74, 214, 122),
    Color32::from_rgb(255, 112, 136),
    Color32::from_rgb(198, 148, 255),
    Color32::from_rgb(245, 200, 66),
    Color32::from_rgb(72, 212, 212),
    Color32::from_rgb(255, 158, 204),
];

/// Stack-allocated WCAG 2.2 AA (`>= 3.0:1`, all entries `>= 6.0:1`) automatic series palette for light plots.
const AUTO_COLOR_LIGHT: [Color32; 8] = [
    Color32::from_rgb(13, 71, 161),
    Color32::from_rgb(158, 59, 22),
    Color32::from_rgb(27, 94, 32),
    Color32::from_rgb(94, 22, 99),
    Color32::from_rgb(181, 36, 36),
    Color32::from_rgb(0, 105, 112),
    Color32::from_rgb(138, 82, 0),
    Color32::from_rgb(72, 61, 139),
];

/// Provides methods to interact with a plot while building it. It is the single argument of the closure
/// provided to [`crate::Plot::show`]. See [`crate::Plot`] for an example of how to use it.
pub struct PlotUi<'a> {
    pub(crate) ctx: egui::Context,
    pub(crate) items: Vec<Box<dyn PlotItem + 'a>>,
    pub(crate) next_auto_color_idx: usize,
    pub(crate) last_plot_transform: PlotTransform,
    pub(crate) last_auto_bounds: Vec2b,
    pub(crate) response: Response,
    pub(crate) bounds_modifications: Vec<BoundsModification>,
    pub(crate) plot_id: egui::Id,
    pub(crate) sidecar_3d: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl<'a> PlotUi<'a> {
    /// Returns the next automatic palette color for a plot item.
    pub fn auto_color(&mut self) -> Color32 {
        let i = self.next_auto_color_idx;
        self.next_auto_color_idx += 1;
        let palette = if self.ctx.global_style().visuals.dark_mode {
            &AUTO_COLOR_DARK
        } else {
            &AUTO_COLOR_LIGHT
        };
        palette[i % palette.len()]
    }

    pub fn ctx(&self) -> &egui::Context {
        &self.ctx
    }

    /// Returns the unique ID of the current plot.
    pub fn plot_id(&self) -> egui::Id {
        self.plot_id
    }

    /// Number of plot items submitted to this plot in the current frame.
    #[must_use]
    pub fn item_count(&self) -> usize {
        self.items.len()
    }

    /// Attaches an opaque 3D series sidecar payload to this plot frame.
    pub fn set_sidecar_3d_any(&mut self, sidecar: std::sync::Arc<dyn std::any::Any + Send + Sync>) {
        self.sidecar_3d = Some(sidecar);
    }

    /// Returns a shared reference to the opaque 3D series sidecar payload, if attached.
    #[must_use]
    pub fn sidecar_3d_any(&self) -> Option<&(dyn std::any::Any + Send + Sync)> {
        self.sidecar_3d.as_deref()
    }

    /// Returns a mutable reference to the opaque 3D series sidecar slot.
    pub fn sidecar_3d_slot_mut(
        &mut self,
    ) -> &mut Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        &mut self.sidecar_3d
    }

    /// The plot bounds as they were in the last frame. If called on the first frame and the bounds were not
    /// further specified in the plot builder, this will return bounds centered on the origin. The bounds do
    /// not change until the plot is drawn.
    pub fn plot_bounds(&self) -> PlotBounds {
        *self.last_plot_transform.bounds()
    }

    /// Set the plot bounds. Can be useful for implementing alternative plot navigation methods.
    pub fn set_plot_bounds(&mut self, plot_bounds: PlotBounds) {
        self.set_plot_bounds_x(plot_bounds.range_x());
        self.set_plot_bounds_y(plot_bounds.range_y());
    }

    /// Set the X bounds. Can be useful for implementing alternative plot navigation methods.
    pub fn set_plot_bounds_x(&mut self, range: impl Into<RangeInclusive<f64>>) {
        self.bounds_modifications
            .push(BoundsModification::SetX(range.into()));
    }

    /// Set the Y bounds. Can be useful for implementing alternative plot navigation methods.
    pub fn set_plot_bounds_y(&mut self, range: impl Into<RangeInclusive<f64>>) {
        self.bounds_modifications
            .push(BoundsModification::SetY(range.into()));
    }

    /// Move the plot bounds. Can be useful for implementing alternative plot navigation methods.
    pub fn translate_bounds(&mut self, delta_pos: Vec2) {
        self.bounds_modifications
            .push(BoundsModification::Translate(delta_pos));
    }

    /// Whether the plot axes were in auto-bounds mode in the last frame. If called on the first
    /// frame, this is the [`crate::Plot`]'s default auto-bounds mode.
    pub fn auto_bounds(&self) -> Vec2b {
        self.last_auto_bounds
    }

    /// Set the auto-bounds mode for the plot axes.
    pub fn set_auto_bounds(&mut self, auto_bounds: impl Into<Vec2b>) {
        self.bounds_modifications
            .push(BoundsModification::AutoBounds(auto_bounds.into()));
    }

    /// Can be used to check if the plot was hovered or clicked.
    pub fn response(&self) -> &Response {
        &self.response
    }

    /// Scale the plot bounds around a position in plot coordinates.
    ///
    /// Can be useful for implementing alternative plot navigation methods.
    ///
    /// The plot bounds are divided by `zoom_factor`, therefore:
    /// - `zoom_factor < 1.0` zooms out, i.e., increases the visible range to show more data.
    /// - `zoom_factor > 1.0` zooms in, i.e., reduces the visible range to show more detail.
    pub fn zoom_bounds(&mut self, zoom_factor: Vec2, center: PlotPoint) {
        self.bounds_modifications
            .push(BoundsModification::Zoom(zoom_factor, center));
    }

    /// Scale the plot bounds around the hovered position, if any.
    ///
    /// Can be useful for implementing alternative plot navigation methods.
    ///
    /// The plot bounds are divided by `zoom_factor`, therefore:
    /// - `zoom_factor < 1.0` zooms out, i.e., increases the visible range to show more data.
    /// - `zoom_factor > 1.0` zooms in, i.e., reduces the visible range to show more detail.
    pub fn zoom_bounds_around_hovered(&mut self, zoom_factor: Vec2) {
        if let Some(hover_pos) = self.pointer_coordinate() {
            self.zoom_bounds(zoom_factor, hover_pos);
        }
    }

    /// Scale the plot bounds around the center of the plot viewport.
    ///
    /// Can be useful for implementing programmatic canvas zoom navigation.
    ///
    /// The plot bounds are divided by `zoom_factor`, therefore:
    /// - `zoom_factor < 1.0` zooms out, i.e., increases the visible range to show more data.
    /// - `zoom_factor > 1.0` zooms in, i.e., reduces the visible range to show more detail.
    pub fn zoom_bounds_around_center(&mut self, zoom_factor: Vec2) {
        let center_pos = self.last_plot_transform.frame().center();
        let center_val = self.last_plot_transform.value_from_position(center_pos);
        self.zoom_bounds(zoom_factor, center_val);
    }

    /// The pointer position in plot coordinates. Independent of whether the pointer is in the plot area.
    pub fn pointer_coordinate(&self) -> Option<PlotPoint> {
        // We need to subtract the drag delta to keep in sync with the frame-delayed screen transform:
        let last_pos = self.ctx().input(|i| i.pointer.latest_pos())? - self.response.drag_delta();
        let value = self.plot_from_screen(last_pos);
        Some(value)
    }

    /// The pointer drag delta in plot coordinates.
    pub fn pointer_coordinate_drag_delta(&self) -> Vec2 {
        let delta = self.response.drag_delta();
        let dp_dv = self.last_plot_transform.dpos_dvalue();
        Vec2::new(delta.x / dp_dv[0] as f32, delta.y / dp_dv[1] as f32)
    }

    /// Read the transform between plot coordinates and screen coordinates.
    pub fn transform(&self) -> &PlotTransform {
        &self.last_plot_transform
    }

    /// Transform the plot coordinates to screen coordinates.
    pub fn screen_from_plot(&self, position: PlotPoint) -> Pos2 {
        self.last_plot_transform.position_from_point(&position)
    }

    /// Transform the screen coordinates to plot coordinates.
    pub fn plot_from_screen(&self, position: Pos2) -> PlotPoint {
        self.last_plot_transform.value_from_position(position)
    }

    /// Add an arbitrary item.
    pub fn add(&mut self, item: impl PlotItem + 'a) {
        self.items.push(Box::new(item));
    }

    /// Add an arbitrary item.
    pub fn add_item(&mut self, item: Box<dyn PlotItem>) {
        self.items.push(item);
    }

    /// Add a data line.
    pub fn line(&mut self, mut line: crate::Line<'a>) {
        let has_segments = line
            .segment_batch
            .as_ref()
            .is_some_and(|batch| batch.iter().any(|seg| !seg.is_empty()));
        if line.series.is_empty() && !has_segments {
            return;
        }

        // Give the stroke an automatic color if no color has been assigned.
        if line.stroke.color == Color32::TRANSPARENT {
            line.stroke.color = self.auto_color();
        }
        self.items.push(Box::new(line));
    }

    /// Add a polygon. The polygon has to be convex.
    pub fn polygon(&mut self, mut polygon: crate::Polygon<'a>) {
        if polygon.series.is_empty() {
            return;
        }

        // Give the stroke an automatic color if no color has been assigned.
        if polygon.stroke.color == Color32::TRANSPARENT {
            polygon.stroke.color = self.auto_color();
        }
        self.items.push(Box::new(polygon));
    }

    /// Add a text.
    pub fn text(&mut self, text: crate::Text) {
        if text.text.is_empty() {
            return;
        }

        self.items.push(Box::new(text));
    }

    /// Add a callout annotation.
    pub fn callout(&mut self, mut callout: crate::Callout) {
        if callout.text.is_empty() {
            return;
        }

        if callout.leader_stroke.color == Color32::TRANSPARENT {
            callout.leader_stroke.color = self.auto_color();
        }

        self.items.push(Box::new(callout));
    }

    /// Add data points.
    pub fn points(&mut self, mut points: crate::Points<'a>) {
        if points.series.is_empty() {
            return;
        }

        // Give the points an automatic color if no color has been assigned.
        if points.color == Color32::TRANSPARENT {
            points.color = self.auto_color();
        }
        self.items.push(Box::new(points));
    }

    /// Add arrows.
    pub fn arrows(&mut self, mut arrows: crate::Arrows<'a>) {
        if arrows.origins.is_empty() || arrows.tips.is_empty() {
            return;
        }

        // Give the arrows an automatic color if no color has been assigned.
        if arrows.color == Color32::TRANSPARENT {
            arrows.color = self.auto_color();
        }
        self.items.push(Box::new(arrows));
    }

    /// Add an image.
    pub fn image(&mut self, image: crate::PlotImage) {
        self.items.push(Box::new(image));
    }

    /// Add a non-visual shared tabular dataset series for `Data Table` and CSV/JSON exports.
    pub fn tabular_series(&mut self, series: crate::TabularSeries) {
        if !series.has_any_points() {
            return;
        }
        self.items.push(Box::new(series));
    }

    /// Add a horizontal line.
    /// Can be useful e.g. to show min/max bounds or similar.
    /// Always fills the full width of the plot.
    pub fn hline(&mut self, mut hline: crate::HLine) {
        if hline.stroke.color == Color32::TRANSPARENT {
            hline.stroke.color = self.auto_color();
        }
        self.items.push(Box::new(hline));
    }

    /// Add a vertical line.
    /// Can be useful e.g. to show min/max bounds or similar.
    /// Always fills the full height of the plot.
    pub fn vline(&mut self, mut vline: crate::VLine) {
        if vline.stroke.color == Color32::TRANSPARENT {
            vline.stroke.color = self.auto_color();
        }
        self.items.push(Box::new(vline));
    }

    /// Add a box plot diagram.
    pub fn box_plot(&mut self, mut box_plot: crate::BoxPlot) {
        if box_plot.boxes.is_empty() {
            return;
        }

        // Give the elements an automatic color if no color has been assigned.
        if PlotItem::color(&box_plot) == Color32::TRANSPARENT {
            box_plot = box_plot.color(self.auto_color());
        }
        self.items.push(Box::new(box_plot));
    }

    /// Add a bar chart.
    pub fn bar_chart(&mut self, mut chart: crate::BarChart) {
        if chart.bars.is_empty() {
            return;
        }

        // Give the elements an automatic color if no color has been assigned.
        if PlotItem::color(&chart) == Color32::TRANSPARENT {
            chart = chart.color(self.auto_color());
        }
        self.items.push(Box::new(chart));
    }
}
