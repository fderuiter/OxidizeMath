//! Pure-UI viewport layout presets, comparison-sync config, and focus tracking.

/// Split-pane viewport synchronization for comparative simulation views.
pub mod compare_sync;
pub mod focus;
pub mod sash;

use serde::{Deserialize, Serialize};

pub use compare_sync::ComparisonSyncConfig;

/// Temp context key storing the `egui::Rect` of the currently rendering viewport pane.
pub const CURRENT_PANE_RECT_KEY: &str = "CURRENT_PANE_RECT";

/// Supported viewport layout presets.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewportLayout {
    /// Single viewport showing one active tab.
    #[default]
    Single,
    /// Side-by-side view with left and right panes.
    SplitHorizontal,
    /// Stacked view with top and bottom panes.
    SplitVertical,
    /// Four-quadrant grid view (2x2).
    QuadGrid,
}

impl ViewportLayout {
    /// Returns the user-facing preset name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Single => "Single",
            Self::SplitHorizontal => "Split Horizontal",
            Self::SplitVertical => "Split Vertical",
            Self::QuadGrid => "2x2 Quad Grid",
        }
    }

    /// Returns the number of active panes for this layout preset.
    pub fn pane_count(&self) -> usize {
        match self {
            Self::Single => 1,
            Self::SplitHorizontal | Self::SplitVertical => 2,
            Self::QuadGrid => 4,
        }
    }

    /// Returns descriptive labels for each pane in this layout.
    pub fn pane_labels(&self) -> &'static [&'static str] {
        match self {
            Self::Single => &["Main Viewport"],
            Self::SplitHorizontal => &["Left Pane", "Right Pane"],
            Self::SplitVertical => &["Top Pane", "Bottom Pane"],
            Self::QuadGrid => &[
                "Top-Left Pane",
                "Top-Right Pane",
                "Bottom-Left Pane",
                "Bottom-Right Pane",
            ],
        }
    }

    /// Returns descriptive pane label prefixes with trailing colons for zero-allocation menu buttons.
    #[cfg(any(not(target_os = "macos"), test))]
    pub fn pane_label_prefixes(&self) -> &'static [&'static str] {
        match self {
            Self::Single => &["Main Viewport:"],
            Self::SplitHorizontal => &["Left Pane:", "Right Pane:"],
            Self::SplitVertical => &["Top Pane:", "Bottom Pane:"],
            Self::QuadGrid => &[
                "Top-Left Pane:",
                "Top-Right Pane:",
                "Bottom-Left Pane:",
                "Bottom-Right Pane:",
            ],
        }
    }
}
