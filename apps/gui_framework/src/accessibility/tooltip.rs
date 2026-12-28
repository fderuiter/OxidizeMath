//! Shared WCAG 2.2 SC 1.4.13 & SC 4.1.3 widget tooltip traits for `math_explorer_gui`.
//!
//! Delegates hover/focus persistence, modal-safe `Key::Escape` dismissal, single-shot
//! entry speech, and action-announcement suppression to [`plot_workbench::a11y`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use eframe::egui::{Response, WidgetText};
use oxidizemath::scientific_metadata::theory::TheoryDescribable;

pub use plot_workbench::a11y::{
    dismiss_widget_tooltip, is_action_announcement_active, is_tooltip_dismissed,
    layer_may_handle_escape, mark_tooltip_announced, set_action_announcement_active,
    show_accessible_widget_tooltip, ACTION_ANNOUNCED_KEY, TOOLTIP_ANNOUNCED_KEY,
    TOOLTIP_DISMISSED_KEY, TOOLTIP_HOVER_MARGIN,
};

/// Extension trait attaching WCAG 2.2 SC 1.4.13 / SC 4.1.3 tooltips and single-shot
/// polite live-region announcements to [`Response`].
pub trait AccessibleHoverText {
    /// Displays `text` in a hover-persistent, `Escape`-dismissible tooltip on pointer hover
    /// or keyboard focus and announces it once per entry unless an action announcement is active.
    fn accessible_hover_text(self, text: impl Into<WidgetText>) -> Self;

    /// Lazily evaluates `text_fn` only when the tooltip is actively displayed, avoiding
    /// string formatting or [`WidgetText`] conversions on inactive frames.
    fn accessible_hover_text_with<T: Into<WidgetText>>(self, text_fn: impl FnOnce() -> T) -> Self;
}

impl AccessibleHoverText for Response {
    fn accessible_hover_text(self, text: impl Into<WidgetText>) -> Self {
        self.accessible_hover_text_with(|| text)
    }

    fn accessible_hover_text_with<T: Into<WidgetText>>(self, text_fn: impl FnOnce() -> T) -> Self {
        show_accessible_widget_tooltip(
            &self,
            || {
                let widget_text = text_fn().into();
                let raw = widget_text.text().to_owned();
                let spoken = plot_workbench::format_math_for_speech(&raw);
                let visual = match widget_text {
                    WidgetText::LayoutJob(_) | WidgetText::Galley(_) => widget_text,
                    _ => {
                        let style = self.ctx.global_style();
                        let font_id = eframe::egui::TextStyle::Body.resolve(&style);
                        let color = style.visuals.text_color();
                        WidgetText::from(plot_workbench::parse_prose_with_font(
                            &raw, font_id, color,
                        ))
                    }
                };
                (visual, spoken)
            },
            super::announce_tooltip_status,
        );
        self
    }
}

/// Extension trait attaching mathematical theory popups (`theory_description`) paired with
/// screen-reader-friendly phonetic speech (`phonetic_description`) to [`Response`].
pub trait AccessibleTheoryHover {
    /// Displays `theory.theory_description()` visually while announcing
    /// `theory.phonetic_description()` once per hover or focus entry.
    fn accessible_theory_hover(self, theory: &impl TheoryDescribable) -> Self;
}

impl AccessibleTheoryHover for Response {
    fn accessible_theory_hover(self, theory: &impl TheoryDescribable) -> Self {
        show_accessible_widget_tooltip(
            &self,
            || {
                let style = self.ctx.global_style();
                let font_id = eframe::egui::TextStyle::Body.resolve(&style);
                let color = style.visuals.text_color();
                let visual = WidgetText::from(plot_workbench::parse_prose_with_font(
                    &theory.theory_description(),
                    font_id,
                    color,
                ));
                let spoken = plot_workbench::format_math_for_speech(&theory.phonetic_description());
                (visual, spoken)
            },
            super::announce_tooltip_status,
        );
        self
    }
}
