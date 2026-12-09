#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::theme::ThemeMode;
use eframe::egui::{self, Color32};

/// Stack-allocated semantic color palette resolved from active [`egui::Visuals`].
///
/// Every text, badge, axis, and categorical series token meets WCAG 2.2 SC 1.4.3
/// `>= 4.5:1` contrast against `panel_fill`, `window_fill`, and `extreme_bg_color`
/// across [`ThemeMode::Dark`], [`ThemeMode::Light`], [`ThemeMode::HighContrast`],
/// and [`ThemeMode::HighContrastLight`].
/// Structural stroke tokens meet `>= 3.0:1` graphical contrast across all themes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticPalette {
    /// Informational status and active worker badge color (`>= 4.5:1`).
    pub info: Color32,
    /// Success, ready, and parity-verified status color (`>= 4.5:1`).
    pub success: Color32,
    /// Warning, transitional, and stepping status color (`>= 4.5:1`).
    pub warning: Color32,
    /// Error, faulted, and validation alert color (`>= 4.5:1`).
    pub error: Color32,
    /// Fatal and critical severity badge color (`>= 4.5:1`).
    pub fatal: Color32,
    /// Muted / secondary label and inactive status color (`>= 4.5:1`).
    pub muted_text: Color32,
    /// Neutral elevated surface / cell base / divider track fill.
    pub surface_fill: Color32,
    /// Numerical divergence / recovery banner background fill.
    pub error_banner_bg: Color32,
    /// Numerical divergence / recovery banner border stroke (`>= 3.0:1`).
    pub error_banner_stroke: Color32,
    /// Graph edge, wireframe, reference line, and hovered divider color (`>= 3.0:1`).
    pub graph_edge: Color32,
    /// High-contrast node / gizmo ring outline stroke (`>= 3.0:1`).
    pub node_stroke: Color32,
    /// X-axis / primary red vector and channel color (`>= 4.5:1`).
    pub axis_x: Color32,
    /// Y-axis / primary green vector and channel color (`>= 4.5:1`).
    pub axis_y: Color32,
    /// Z-axis / primary blue vector and channel color (`>= 4.5:1`).
    pub axis_z: Color32,
    /// Highlight accent for state vectors, active dividers, and callout leaders (`>= 4.5:1`).
    pub accent: Color32,
    /// Categorical plot series colors (`>= 4.5:1` for both curves and colored labels).
    pub series: [Color32; 6],
}

/// Semantic palette tuned for [`ThemeMode::Dark`].
pub const DARK_PALETTE: SemanticPalette = SemanticPalette {
    info: Color32::from_rgb(96, 182, 255),
    success: Color32::from_rgb(74, 214, 122),
    warning: Color32::from_rgb(245, 194, 66),
    error: Color32::from_rgb(255, 118, 118),
    fatal: Color32::from_rgb(255, 102, 153),
    muted_text: Color32::from_rgb(176, 182, 192),
    surface_fill: Color32::from_rgb(46, 50, 58),
    error_banner_bg: Color32::from_rgb(42, 18, 18),
    error_banner_stroke: Color32::from_rgb(235, 85, 85),
    graph_edge: Color32::from_rgb(132, 140, 152),
    node_stroke: Color32::from_rgb(230, 234, 240),
    axis_x: Color32::from_rgb(255, 108, 108),
    axis_y: Color32::from_rgb(76, 214, 112),
    axis_z: Color32::from_rgb(98, 172, 255),
    accent: Color32::from_rgb(250, 204, 56),
    series: [
        Color32::from_rgb(96, 182, 255),
        Color32::from_rgb(255, 138, 76),
        Color32::from_rgb(74, 214, 122),
        Color32::from_rgb(255, 112, 132),
        Color32::from_rgb(196, 148, 255),
        Color32::from_rgb(245, 198, 66),
    ],
};

/// Semantic palette tuned for [`ThemeMode::Light`] (classroom projection and print).
pub const LIGHT_PALETTE: SemanticPalette = SemanticPalette {
    info: Color32::from_rgb(0, 92, 178),
    success: Color32::from_rgb(15, 115, 54),
    warning: Color32::from_rgb(146, 84, 0),
    error: Color32::from_rgb(180, 28, 28),
    fatal: Color32::from_rgb(136, 19, 55),
    muted_text: Color32::from_rgb(82, 88, 98),
    surface_fill: Color32::from_rgb(224, 228, 235),
    error_banner_bg: Color32::from_rgb(254, 236, 236),
    error_banner_stroke: Color32::from_rgb(185, 28, 28),
    graph_edge: Color32::from_rgb(104, 112, 124),
    node_stroke: Color32::from_rgb(38, 44, 54),
    axis_x: Color32::from_rgb(190, 28, 28),
    axis_y: Color32::from_rgb(16, 118, 52),
    axis_z: Color32::from_rgb(12, 88, 184),
    accent: Color32::from_rgb(152, 82, 0),
    series: [
        Color32::from_rgb(12, 88, 184),
        Color32::from_rgb(176, 68, 0),
        Color32::from_rgb(15, 115, 54),
        Color32::from_rgb(180, 28, 56),
        Color32::from_rgb(112, 42, 172),
        Color32::from_rgb(138, 90, 0),
    ],
};

/// Semantic palette tuned for [`ThemeMode::HighContrast`].
pub const HIGH_CONTRAST_PALETTE: SemanticPalette = SemanticPalette {
    info: Color32::from_rgb(110, 205, 255),
    success: Color32::from_rgb(80, 250, 123),
    warning: Color32::from_rgb(255, 230, 0),
    error: Color32::from_rgb(255, 105, 105),
    fatal: Color32::from_rgb(255, 128, 191),
    muted_text: Color32::from_rgb(224, 224, 224),
    surface_fill: Color32::from_rgb(32, 32, 32),
    error_banner_bg: Color32::BLACK,
    error_banner_stroke: Color32::from_rgb(255, 105, 105),
    graph_edge: Color32::from_rgb(196, 196, 196),
    node_stroke: Color32::WHITE,
    axis_x: Color32::from_rgb(255, 105, 105),
    axis_y: Color32::from_rgb(80, 250, 123),
    axis_z: Color32::from_rgb(110, 205, 255),
    accent: Color32::from_rgb(255, 230, 0),
    series: [
        Color32::from_rgb(110, 205, 255),
        Color32::from_rgb(255, 168, 76),
        Color32::from_rgb(80, 250, 123),
        Color32::from_rgb(255, 105, 140),
        Color32::from_rgb(214, 158, 255),
        Color32::from_rgb(255, 230, 0),
    ],
};

/// Semantic palette tuned for [`ThemeMode::HighContrastLight`].
pub const HIGH_CONTRAST_LIGHT_PALETTE: SemanticPalette = SemanticPalette {
    info: Color32::from_rgb(0, 56, 148),
    success: Color32::from_rgb(12, 82, 22),
    warning: Color32::from_rgb(122, 62, 0),
    error: Color32::from_rgb(164, 14, 14),
    fatal: Color32::from_rgb(120, 12, 48),
    muted_text: Color32::from_rgb(56, 60, 68),
    surface_fill: Color32::from_rgb(238, 238, 238),
    error_banner_bg: Color32::WHITE,
    error_banner_stroke: Color32::from_rgb(164, 14, 14),
    graph_edge: Color32::BLACK,
    node_stroke: Color32::BLACK,
    axis_x: Color32::from_rgb(164, 14, 14),
    axis_y: Color32::from_rgb(12, 82, 22),
    axis_z: Color32::from_rgb(0, 56, 148),
    accent: Color32::from_rgb(122, 62, 0),
    series: [
        Color32::from_rgb(13, 71, 161),
        Color32::from_rgb(158, 59, 22),
        Color32::from_rgb(27, 94, 32),
        Color32::from_rgb(94, 22, 99),
        Color32::from_rgb(181, 36, 36),
        Color32::from_rgb(0, 92, 100),
    ],
};

/// Theme-resolved background surface endpoints and `p = 0.50` iso-contour stroke
/// for 2D binary classification decision boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionBoundaryColors {
    /// Class 0 (`p = 1.0`) background raster endpoint color.
    pub class_0_bg: Color32,
    /// Class 1 (`p = 0.0`) background raster endpoint color.
    pub class_1_bg: Color32,
    /// High-contrast `p = 0.50` decision-boundary contour stroke (`>= 4.5:1`).
    pub contour: Color32,
}

impl SemanticPalette {
    /// Returns the constant semantic palette corresponding to `mode` with zero heap allocations.
    #[inline]
    pub const fn for_theme(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => DARK_PALETTE,
            ThemeMode::Light => LIGHT_PALETTE,
            ThemeMode::HighContrast => HIGH_CONTRAST_PALETTE,
            ThemeMode::HighContrastLight => HIGH_CONTRAST_LIGHT_PALETTE,
        }
    }

    /// Returns theme-resolved binary decision-boundary surface and `p = 0.50` contour colors
    /// preserving `>= 4.5:1` WCAG 2.2 AA contrast for class scatter points and contour strokes.
    #[inline]
    #[must_use]
    pub const fn decision_boundary_colors(mode: ThemeMode) -> DecisionBoundaryColors {
        match mode {
            ThemeMode::Light => DecisionBoundaryColors {
                class_0_bg: Color32::from_rgb(254, 232, 232),
                class_1_bg: Color32::from_rgb(226, 238, 254),
                contour: Color32::from_rgb(24, 34, 52),
            },
            ThemeMode::HighContrastLight => DecisionBoundaryColors {
                class_0_bg: Color32::from_rgb(255, 240, 240),
                class_1_bg: Color32::from_rgb(236, 244, 255),
                contour: Color32::BLACK,
            },
            ThemeMode::Dark => DecisionBoundaryColors {
                class_0_bg: Color32::from_rgb(54, 22, 28),
                class_1_bg: Color32::from_rgb(20, 34, 58),
                contour: Color32::from_rgb(241, 245, 249),
            },
            ThemeMode::HighContrast => DecisionBoundaryColors {
                class_0_bg: Color32::from_rgb(36, 8, 12),
                class_1_bg: Color32::from_rgb(6, 18, 38),
                contour: Color32::WHITE,
            },
        }
    }

    /// Resolves the active semantic palette directly from `visuals`, including split sub-panes.
    #[inline]
    pub fn from_visuals(visuals: &egui::Visuals) -> Self {
        Self::for_theme(ThemeMode::from_visuals(visuals))
    }

    /// Returns a categorical plot series color, wrapping cleanly across arbitrary series counts.
    #[inline]
    pub const fn series_color(self, index: usize) -> Color32 {
        self.series[index % self.series.len()]
    }

    /// Returns a severity fill for [`egui::ProgressBar`] that preserves `>= 4.5:1` contrast
    /// against `visuals.selection.stroke.color` and `>= 3.0:1` against `panel_fill` and `extreme_bg_color`.
    #[inline]
    #[must_use]
    pub fn progress_bar_fill(visuals: &egui::Visuals, elasticity: f64) -> Color32 {
        if visuals.dark_mode {
            if elasticity > 2.0 {
                Color32::from_rgb(196, 58, 58)
            } else if elasticity > 1.0 {
                Color32::from_rgb(154, 100, 0)
            } else {
                Color32::from_rgb(34, 126, 64)
            }
        } else if elasticity > 2.0 {
            Color32::from_rgb(222, 86, 86)
        } else if elasticity > 1.0 {
            Color32::from_rgb(190, 118, 12)
        } else {
            Color32::from_rgb(60, 156, 88)
        }
    }

    /// Returns the high-contrast focus outline color (`>= 4.5:1`) for the viewport split sash.
    #[inline]
    #[must_use]
    pub const fn sash_focus_outline(visuals: &egui::Visuals) -> Color32 {
        if visuals.dark_mode {
            Color32::from_rgb(255, 214, 10)
        } else {
            Color32::from_rgb(0, 72, 186)
        }
    }

    /// Returns the pill background fill for `tier` in `mode`, preserving `>= 4.5:1` WCAG 2.2 AA
    /// text contrast against [`Self::success`], [`Self::info`], and [`Self::warning`].
    #[inline]
    #[must_use]
    pub const fn maturity_badge_bg(
        mode: ThemeMode,
        tier: oxidizemath::scientific_metadata::theory::MaturityTier,
    ) -> Color32 {
        use oxidizemath::scientific_metadata::theory::MaturityTier;
        match (mode, tier) {
            (ThemeMode::Dark, MaturityTier::Certified) => Color32::from_rgb(14, 48, 26),
            (ThemeMode::Dark, MaturityTier::Validated) => Color32::from_rgb(12, 38, 66),
            (ThemeMode::Dark, MaturityTier::Experimental) => Color32::from_rgb(52, 36, 8),
            (ThemeMode::Light, MaturityTier::Certified) => Color32::from_rgb(232, 248, 237),
            (ThemeMode::Light, MaturityTier::Validated) => Color32::from_rgb(232, 243, 255),
            (ThemeMode::Light, MaturityTier::Experimental) => Color32::from_rgb(255, 246, 226),
            (ThemeMode::HighContrast, _) => Color32::BLACK,
            (ThemeMode::HighContrastLight, _) => Color32::WHITE,
        }
    }
}

fn dark_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::dark();
    let fg = Color32::from_rgb(224, 228, 235);
    let border = egui::Stroke::new(1.0_f32, DARK_PALETTE.graph_edge);
    visuals.code_bg_color = Color32::from_rgb(48, 52, 60);
    visuals.weak_text_color = Some(DARK_PALETTE.muted_text);
    visuals.hyperlink_color = DARK_PALETTE.info;
    visuals.warn_fg_color = DARK_PALETTE.warning;
    visuals.error_fg_color = DARK_PALETTE.error;
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, fg);
    visuals.widgets.noninteractive.bg_stroke = border;
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, fg);
    visuals.widgets.inactive.bg_stroke = border;
    visuals.window_stroke = border;
    visuals.selection.bg_fill = Color32::from_rgb(0, 92, 168);
    visuals.selection.stroke = egui::Stroke::new(1.5_f32, Color32::WHITE);
    visuals
}

fn light_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::light();
    let fg = Color32::from_rgb(27, 27, 27);
    let border = egui::Stroke::new(1.0_f32, LIGHT_PALETTE.graph_edge);
    visuals.code_bg_color = Color32::from_rgb(230, 230, 230);
    visuals.weak_text_color = Some(LIGHT_PALETTE.muted_text);
    visuals.hyperlink_color = LIGHT_PALETTE.info;
    visuals.warn_fg_color = LIGHT_PALETTE.warning;
    visuals.error_fg_color = LIGHT_PALETTE.error;
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, fg);
    visuals.widgets.noninteractive.bg_stroke = border;
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, fg);
    visuals.widgets.inactive.bg_stroke = border;
    visuals.window_stroke = border;
    visuals.selection.bg_fill = Color32::from_rgb(152, 206, 255);
    visuals.selection.stroke = egui::Stroke::new(1.5_f32, Color32::from_rgb(0, 18, 56));
    visuals
}

fn high_contrast_dark_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::dark();
    let border = egui::Stroke::new(1.0_f32, HIGH_CONTRAST_PALETTE.graph_edge);
    visuals.extreme_bg_color = Color32::BLACK;
    visuals.panel_fill = Color32::BLACK;
    visuals.window_fill = Color32::BLACK;
    visuals.code_bg_color = Color32::from_rgb(28, 28, 28);
    visuals.weak_text_color = Some(HIGH_CONTRAST_PALETTE.muted_text);
    visuals.hyperlink_color = HIGH_CONTRAST_PALETTE.info;
    visuals.warn_fg_color = HIGH_CONTRAST_PALETTE.warning;
    visuals.error_fg_color = HIGH_CONTRAST_PALETTE.error;
    visuals.widgets.noninteractive.bg_fill = Color32::BLACK;
    visuals.widgets.noninteractive.bg_stroke = border;
    visuals.widgets.inactive.bg_stroke = border;
    visuals.window_stroke = border;
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(2.0_f32, Color32::YELLOW);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(2.0_f32, Color32::WHITE);
    visuals.selection.bg_fill = Color32::from_rgb(0, 90, 158);
    visuals.selection.stroke = egui::Stroke::new(2.0_f32, Color32::WHITE);
    visuals
}

fn high_contrast_light_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::light();
    let border = egui::Stroke::new(2.0_f32, HIGH_CONTRAST_LIGHT_PALETTE.graph_edge);
    visuals.extreme_bg_color = Color32::WHITE;
    visuals.panel_fill = Color32::WHITE;
    visuals.window_fill = Color32::WHITE;
    visuals.code_bg_color = Color32::from_rgb(240, 240, 240);
    visuals.weak_text_color = Some(HIGH_CONTRAST_LIGHT_PALETTE.muted_text);
    visuals.hyperlink_color = HIGH_CONTRAST_LIGHT_PALETTE.info;
    visuals.warn_fg_color = HIGH_CONTRAST_LIGHT_PALETTE.warning;
    visuals.error_fg_color = HIGH_CONTRAST_LIGHT_PALETTE.error;
    visuals.widgets.noninteractive.bg_fill = Color32::WHITE;
    visuals.widgets.noninteractive.bg_stroke = border;
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(243, 243, 243);
    visuals.widgets.inactive.bg_stroke = border;
    visuals.window_stroke = border;
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, Color32::BLACK);
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, Color32::BLACK);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(2.0_f32, Color32::from_rgb(0, 31, 84));
    visuals.widgets.active.fg_stroke = egui::Stroke::new(2.0_f32, Color32::BLACK);
    visuals.selection.bg_fill = Color32::from_rgb(168, 214, 255);
    visuals.selection.stroke = egui::Stroke::new(2.0_f32, Color32::from_rgb(0, 18, 56));
    visuals
}

/// Builds WCAG 2.2 AA curated [`egui::Visuals`] for the requested [`ThemeMode`].
#[must_use]
pub(super) fn build_visuals(mode: ThemeMode) -> egui::Visuals {
    match mode {
        ThemeMode::Dark => dark_visuals(),
        ThemeMode::Light => light_visuals(),
        ThemeMode::HighContrast => high_contrast_dark_visuals(),
        ThemeMode::HighContrastLight => high_contrast_light_visuals(),
    }
}
