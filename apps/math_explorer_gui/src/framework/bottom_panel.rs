//! Shared resizable bottom panel wrapper with a focusable `Role::Splitter` handle.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::panel_splitter::{
    show_panel_splitter, show_root_panel_splitter, PanelSplitterConfig, PanelSplitterEdge,
};
use eframe::egui;
use std::ops::RangeInclusive;

const DEFAULT_BOTTOM_HEIGHT: f32 = 200.0;
const DEFAULT_BOTTOM_MIN_HEIGHT: f32 = 80.0;

/// Resizable bottom panel wrapper around [`egui::TopBottomPanel::bottom`] that disables `egui`'s
/// drag-only handle and attaches the shared focusable [`Role::Splitter`] widget.
pub struct PaneBottomPanel {
    id: egui::Id,
    resizable: bool,
    default_height: Option<f32>,
    min_height: Option<f32>,
    max_height: Option<f32>,
    splitter_label: String,
}

impl PaneBottomPanel {
    /// Creates a bottom-docked panel with a scoped `id`.
    #[must_use]
    pub fn bottom(id: impl Into<egui::Id>) -> Self {
        Self {
            id: id.into(),
            resizable: true,
            default_height: None,
            min_height: None,
            max_height: None,
            splitter_label: "Bottom panel resize handle".to_owned(),
        }
    }

    /// Configures whether the bottom panel exposes a focusable resize splitter.
    #[must_use]
    pub fn resizable(mut self, resizable: bool) -> Self {
        self.resizable = resizable;
        self
    }

    /// Sets the preferred initial height (and `Home`/`Enter` reset height).
    #[must_use]
    pub fn default_height(mut self, height: f32) -> Self {
        self.default_height = Some(height);
        self
    }

    /// Sets the minimum allowed height.
    #[must_use]
    pub fn min_height(mut self, height: f32) -> Self {
        self.min_height = Some(height);
        self
    }

    /// Sets the maximum allowed height.
    #[must_use]
    pub fn max_height(mut self, height: f32) -> Self {
        self.max_height = Some(height);
        self
    }

    /// Sets both minimum and maximum allowed height bounds.
    #[must_use]
    pub fn height_range(mut self, range: RangeInclusive<f32>) -> Self {
        self.min_height = Some(*range.start());
        self.max_height = Some(*range.end());
        self
    }

    /// Sets the accessible label announced for the panel resize splitter.
    #[must_use]
    pub fn splitter_label(mut self, label: impl Into<String>) -> Self {
        self.splitter_label = label.into();
        self
    }

    fn resolve_bounds(&self, available_height: f32) -> (f32, f32, f32) {
        let min_h = self
            .min_height
            .unwrap_or(DEFAULT_BOTTOM_MIN_HEIGHT)
            .max(24.0);
        let max_h = self
            .max_height
            .unwrap_or_else(|| available_height.max(min_h))
            .min(available_height.max(min_h))
            .max(min_h);
        let default_h = self
            .default_height
            .unwrap_or_else(|| DEFAULT_BOTTOM_HEIGHT.max(min_h))
            .clamp(min_h, max_h);
        (min_h, max_h, default_h)
    }

    fn resolve_target_height(
        &self,
        ctx: &egui::Context,
        min_h: f32,
        max_h: f32,
        default_h: f32,
    ) -> f32 {
        egui::containers::panel::PanelState::load(ctx, self.id)
            .map(|s| s.rect.height())
            .unwrap_or(default_h)
            .clamp(min_h, max_h)
    }

    /// Renders the bottom panel inside `parent_ui`.
    pub fn show_inside<R>(
        self,
        parent_ui: &mut egui::Ui,
        add_contents: impl FnOnce(&mut egui::Ui) -> R,
    ) -> egui::InnerResponse<R> {
        let (min_h, max_h, default_h) = self.resolve_bounds(parent_ui.available_height());
        let target_h = self.resolve_target_height(parent_ui.ctx(), min_h, max_h, default_h);
        let inner = egui::TopBottomPanel::bottom(self.id)
            .resizable(false)
            .exact_height(target_h)
            .show_inside(parent_ui, add_contents);
        if self.resizable {
            let _ = show_panel_splitter(
                parent_ui,
                PanelSplitterConfig {
                    panel_id: self.id,
                    panel_rect: inner.response.rect,
                    edge: PanelSplitterEdge::BottomPanelTopEdge,
                    label: &self.splitter_label,
                    min_size: min_h,
                    max_size: max_h,
                    default_size: default_h,
                },
            );
        }
        inner
    }

    /// Renders the bottom panel at root `egui::Context` level.
    pub fn show<R>(
        self,
        ctx: &egui::Context,
        add_contents: impl FnOnce(&mut egui::Ui) -> R,
    ) -> egui::InnerResponse<R> {
        let (min_h, max_h, default_h) = self.resolve_bounds(ctx.content_rect().height());
        let target_h = self.resolve_target_height(ctx, min_h, max_h, default_h);
        let inner = egui::TopBottomPanel::bottom(self.id)
            .resizable(false)
            .exact_height(target_h)
            .show(ctx, add_contents);
        if self.resizable {
            let _ = show_root_panel_splitter(
                ctx,
                PanelSplitterConfig {
                    panel_id: self.id,
                    panel_rect: inner.response.rect,
                    edge: PanelSplitterEdge::BottomPanelTopEdge,
                    label: &self.splitter_label,
                    min_size: min_h,
                    max_size: max_h,
                    default_size: default_h,
                },
            );
        }
        inner
    }
}
