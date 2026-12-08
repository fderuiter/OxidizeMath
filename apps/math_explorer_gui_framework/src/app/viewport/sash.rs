//! Pure viewport split sash constants and widget ID helpers.

use eframe::egui;

/// Minimum allowed split ratio (`20%`).
pub const MIN_SPLIT_RATIO: f32 = 0.20;

/// Maximum allowed split ratio (`80%`).
pub const MAX_SPLIT_RATIO: f32 = 0.80;

/// Default equal-halves split ratio (`50%`).
pub const DEFAULT_SPLIT_RATIO: f32 = 0.50;

/// Returns the deterministic widget [`egui::Id`] for the dual-pane viewport split sash.
pub fn split_sash_id() -> egui::Id {
    egui::Id::new("viewport_split_sash")
}

/// Returns the deterministic widget [`egui::Id`] for the `QuadGrid` vertical split sash (`x` axis).
pub fn quad_vertical_sash_id() -> egui::Id {
    egui::Id::new("viewport_quad_vertical_sash")
}

/// Returns the deterministic widget [`egui::Id`] for the `QuadGrid` horizontal split sash (`y` axis).
pub fn quad_horizontal_sash_id() -> egui::Id {
    egui::Id::new("viewport_quad_horizontal_sash")
}

/// Returns `true` if `id` is any dual-pane or quad-grid viewport split sash widget [`egui::Id`].
pub fn is_any_sash_id(id: egui::Id) -> bool {
    id == split_sash_id() || id == quad_vertical_sash_id() || id == quad_horizontal_sash_id()
}
