use std::ops::RangeInclusive;

use egui::{
    Align2, Color32, CornerRadius, Id, Shape, Stroke, TextStyle, Ui, Vec2, WidgetText,
    epaint::{RectShape, TextShape},
};

use egui_plot::{
    PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform, PlotUi,
    SavedCallout,
};

/// Extension trait adding [`Callout`] plotting convenience methods to [`egui_plot::PlotUi`].
pub trait PlotUiCalloutExt {
    /// Adds a [`Callout`] annotation to the plot.
    fn callout(&mut self, callout: Callout);
}

impl PlotUiCalloutExt for PlotUi<'_> {
    fn callout(&mut self, callout: Callout) {
        self.add(callout);
    }
}

/// Converts a persisted [`SavedCallout`] into a renderable [`Callout`] plot item.
///
/// Frame fill and border stroke default to [`Color32::PLACEHOLDER`] so [`Callout::shapes`]
/// resolves them dynamically from `ui.visuals().window_fill()` across Dark, Light, and HighContrast themes.
#[must_use]
pub fn saved_to_callout(saved: &SavedCallout) -> Callout {
    let label = if saved.label.trim().is_empty() {
        let x_str = crate::format::format_readout_value(saved.point[0], 2, 4);
        let y_str = crate::format::format_readout_value(saved.point[1], 2, 4);
        format!("({x_str}, {y_str})")
    } else if saved.label.chars().count() > 128 {
        saved.label.chars().take(128).collect()
    } else {
        saved.label.clone()
    };

    Callout::new(saved.point, label)
        .offset(Vec2::new(saved.offset[0], saved.offset[1]))
        .leader_stroke(Stroke::new(1.5_f32, Color32::TRANSPARENT))
        .frame(
            Color32::PLACEHOLDER,
            Stroke::new(1.0_f32, Color32::PLACEHOLDER),
        )
        .corner_radius(CornerRadius::same(4))
        .name(&saved.label)
}

/// A callout annotation inside the plot, connecting a target plot point to a text label frame using a leader line.
#[derive(Clone)]
pub struct Callout {
    base: PlotItemBase,
    /// Anchor coordinate in plot space.
    pub target_point: PlotPoint,
    /// Offset of the label box relative to `target_point` in screen points.
    pub label_offset: Vec2,
    /// Displayed callout label text.
    pub text: WidgetText,
    /// Leader line stroke connecting the anchor to the label frame.
    pub leader_stroke: Stroke,
    /// Background fill color of the label frame.
    pub frame_fill: Color32,
    /// Border stroke of the label frame.
    pub frame_stroke: Stroke,
    /// Corner radius of the label frame box.
    pub corner_radius: CornerRadius,
    /// Alignment anchor for the label frame relative to the offset point.
    pub anchor: Align2,
    /// Override text color inside the label frame.
    pub text_color: Color32,
}

impl Callout {
    /// Create a new callout targeting a plot point with specified text label.
    pub fn new(target_point: impl Into<PlotPoint>, text: impl Into<WidgetText>) -> Self {
        Self {
            base: PlotItemBase::new(String::new()),
            target_point: target_point.into(),
            label_offset: Vec2::ZERO,
            text: text.into(),
            leader_stroke: Stroke::new(1.0_f32, Color32::TRANSPARENT),
            frame_fill: Color32::TRANSPARENT,
            frame_stroke: Stroke::new(0.0_f32, Color32::TRANSPARENT),
            corner_radius: CornerRadius::ZERO,
            anchor: Align2::CENTER_CENTER,
            text_color: Color32::TRANSPARENT,
        }
    }

    /// Offset of the callout label frame relative to target point screen position (in screen pixels).
    #[inline]
    pub fn offset(mut self, offset: impl Into<Vec2>) -> Self {
        self.label_offset = offset.into();
        self
    }

    /// Leader line stroke.
    #[inline]
    pub fn leader_stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.leader_stroke = stroke.into();
        self
    }

    /// Background frame fill color and border stroke.
    #[inline]
    pub fn frame(mut self, fill: impl Into<Color32>, stroke: impl Into<Stroke>) -> Self {
        self.frame_fill = fill.into();
        self.frame_stroke = stroke.into();
        self
    }

    /// Background frame fill color.
    #[inline]
    pub fn frame_fill(mut self, fill: impl Into<Color32>) -> Self {
        self.frame_fill = fill.into();
        self
    }

    /// Background frame border stroke.
    #[inline]
    pub fn frame_stroke(mut self, stroke: impl Into<Stroke>) -> Self {
        self.frame_stroke = stroke.into();
        self
    }

    /// Corner radius of the callout frame box.
    #[inline]
    pub fn corner_radius(mut self, corner_radius: impl Into<CornerRadius>) -> Self {
        self.corner_radius = corner_radius.into();
        self
    }

    /// Alignment anchor for the callout frame box relative to the offset target position.
    #[inline]
    pub fn anchor(mut self, anchor: Align2) -> Self {
        self.anchor = anchor;
        self
    }

    /// Text color inside the callout frame.
    #[inline]
    pub fn text_color(mut self, color: impl Into<Color32>) -> Self {
        self.text_color = color.into();
        self
    }

    /// Name of this callout item (for legend and identification).
    #[inline]
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.base.set_name(name.into());
        self
    }

    /// Highlight this callout item in the plot.
    #[inline]
    pub fn highlight(mut self, highlight: bool) -> Self {
        self.base.set_highlight(highlight);
        self
    }

    /// Allowed hover behavior for this callout item.
    #[inline]
    pub fn allow_hover(mut self, hovering: bool) -> Self {
        self.base.set_allow_hover(hovering);
        self
    }

    /// Sets the id of this callout item.
    #[inline]
    pub fn id(mut self, id: impl Into<Id>) -> Self {
        self.base.set_id(id.into());
        self
    }
    fn resolve_frame(&self, visuals: &egui::Visuals) -> Option<(Color32, Stroke)> {
        let has_explicit_fill =
            self.frame_fill != Color32::TRANSPARENT && self.frame_fill != Color32::PLACEHOLDER;
        let uses_theme_fill = self.frame_fill == Color32::PLACEHOLDER;
        let has_stroke =
            self.frame_stroke.width > 0.0 && self.frame_stroke.color != Color32::TRANSPARENT;

        if !(has_explicit_fill || uses_theme_fill || has_stroke) {
            return None;
        }

        let window_fill = visuals.window_fill();
        let resolved_fill = if has_explicit_fill {
            self.frame_fill
        } else {
            Color32::from_rgba_unmultiplied(window_fill.r(), window_fill.g(), window_fill.b(), 230)
        };
        let resolved_stroke = if self.frame_stroke.color == Color32::PLACEHOLDER {
            visuals.widgets.noninteractive.bg_stroke
        } else {
            self.frame_stroke
        };
        Some((resolved_fill, resolved_stroke))
    }

    fn resolve_leader_color(&self, visuals: &egui::Visuals) -> Color32 {
        if self.leader_stroke.color != Color32::TRANSPARENT
            && self.leader_stroke.color != Color32::PLACEHOLDER
        {
            self.leader_stroke.color
        } else if self.frame_stroke.color != Color32::TRANSPARENT
            && self.frame_stroke.color != Color32::PLACEHOLDER
        {
            self.frame_stroke.color
        } else {
            visuals.widgets.noninteractive.fg_stroke.color
        }
    }
}

impl PlotItem for Callout {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let visuals = &ui.style().visuals;
        let text_color =
            if self.text_color != Color32::TRANSPARENT && self.text_color != Color32::PLACEHOLDER {
                self.text_color
            } else {
                visuals.text_color()
            };

        let galley = self.text.clone().into_galley(
            ui,
            Some(egui::TextWrapMode::Extend),
            f32::INFINITY,
            TextStyle::Small,
        );

        let target_pos = transform.position_from_point(&self.target_point);
        let padding = Vec2::new(6.0, 4.0);
        let frame_rect = self.anchor.anchor_size(
            target_pos + self.label_offset,
            galley.size() + 2.0 * padding,
        );
        let connection_pos = frame_rect.clamp(target_pos);
        let leader_color = self.resolve_leader_color(visuals);

        if self.leader_stroke.width > 0.0 && target_pos.distance(connection_pos) > 0.1 {
            let stroke = Stroke::new(self.leader_stroke.width, leader_color);
            shapes.push(Shape::line_segment([target_pos, connection_pos], stroke));
        }

        if let Some((resolved_fill, resolved_stroke)) = self.resolve_frame(visuals) {
            shapes.push(Shape::Rect(RectShape::new(
                frame_rect,
                self.corner_radius,
                resolved_fill,
                resolved_stroke,
                egui::StrokeKind::Inside,
            )));
        }

        shapes.push(TextShape::new(frame_rect.min + padding, galley, text_color).into());

        if self.base.highlighted() {
            shapes.push(Shape::rect_stroke(
                frame_rect.expand(1.0_f32),
                self.corner_radius,
                Stroke::new(1.0_f32, leader_color),
                egui::StrokeKind::Outside,
            ));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        if self.frame_stroke.color != Color32::TRANSPARENT
            && self.frame_stroke.color != Color32::PLACEHOLDER
        {
            self.frame_stroke.color
        } else if self.leader_stroke.color != Color32::TRANSPARENT
            && self.leader_stroke.color != Color32::PLACEHOLDER
        {
            self.leader_stroke.color
        } else {
            self.text_color
        }
    }

    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }

    fn matches_cached_shared_points(&self, cached: &super::SharedPoints) -> bool {
        cached.is_empty()
    }

    fn bounds(&self) -> PlotBounds {
        let mut bounds = PlotBounds::NOTHING;
        bounds.extend_with(&self.target_point);
        bounds
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

#[cfg(test)]
#[path = "callout_tests.rs"]
mod tests;
