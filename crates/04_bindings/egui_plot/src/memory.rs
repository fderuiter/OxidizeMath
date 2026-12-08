use std::collections::BTreeMap;

use egui::{Context, Id, Pos2, Vec2b};

use crate::{PlotBounds, PlotTransform};

/// Information about the plot that has to persist between frames.
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone)]
pub struct PlotMemory {
    /// Indicates if the plot uses automatic bounds.
    ///
    /// This is set to `false` whenever the user modifies
    /// the bounds, for example by moving or zooming.
    pub auto_bounds: Vec2b,

    /// Hovered legend item if any.
    pub hovered_legend_item: Option<Id>,

    /// Which items _not_ to show?
    pub hidden_items: ahash::HashSet<Id>,

    /// The transform from last frame.
    pub(crate) transform: PlotTransform,

    /// Allows to remember the first click position when performing a boxed zoom
    pub(crate) last_click_pos_for_zoom: Option<Pos2>,

    /// The thickness of each of the axes the previous frame.
    ///
    /// This is used in the next frame to make the axes thicker
    /// in order to fit the labels, if necessary.
    pub(crate) x_axis_thickness: BTreeMap<usize, f32>,
    pub(crate) y_axis_thickness: BTreeMap<usize, f32>,

    /// Persisted imported datasets overlaid on the plot.
    pub imported_datasets: Vec<ImportedDataset>,

    /// Persisted callout annotations overlaid on the plot.
    #[cfg_attr(feature = "serde", serde(default))]
    pub callouts: Vec<SavedCallout>,

    /// Toggle logarithmic scale transformation on X-axis.
    #[cfg_attr(feature = "serde", serde(default))]
    pub log_x: bool,

    /// Toggle logarithmic scale transformation on Y-axis.
    #[cfg_attr(feature = "serde", serde(default))]
    pub log_y: bool,

    /// Minimum grid line spacing in pixels (grid density).
    #[cfg_attr(feature = "serde", serde(default = "default_grid_density"))]
    pub grid_density: f32,

    /// Visibility of X-axis labels.
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    pub show_x_labels: bool,

    /// Visibility of Y-axis labels.
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    pub show_y_labels: bool,

    /// Visibility of hover crosshairs, point tooltips, and keyboard point focus popups.
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    pub show_hover: bool,

    /// Whether the docked plot action header bar is collapsed.
    #[cfg_attr(feature = "serde", serde(default))]
    pub toolbar_collapsed: bool,

    /// Clamp grid lines to actual data range.
    #[cfg_attr(feature = "serde", serde(default))]
    pub clamp_grid: bool,

    /// Grid line visibility per axis.
    #[cfg_attr(feature = "serde", serde(default = "default_show_grid"))]
    pub show_grid: Vec2b,

    /// Toggle visibility of plot settings modal window.
    #[cfg_attr(feature = "serde", serde(default))]
    pub show_settings_modal: bool,

    /// Last right-click position captured in plot coordinates.
    pub last_right_click_coord: Option<[f64; 2]>,
}

/// Persisted imported CSV dataset overlaid on a plot.
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedDataset {
    /// Name/label of the dataset (e.g. column header or file name).
    pub name: String,
    /// Numerical `[x, y]` coordinates.
    pub points: Vec<[f64; 2]>,
    /// Whether the dataset is currently visible in the plot overlay.
    pub visible: bool,
    /// Whether scatter marker points are rendered for this overlay series.
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    pub show_points: bool,
    /// Whether connected polyline segments are rendered for this overlay series.
    #[cfg_attr(feature = "serde", serde(default))]
    pub show_lines: bool,
}

impl ImportedDataset {
    /// Create a new imported dataset with default visibility (`true`), points (`true`), and lines (`false`).
    pub fn new(name: impl Into<String>, points: Vec<[f64; 2]>) -> Self {
        Self {
            name: name.into(),
            points,
            visible: true,
            show_points: true,
            show_lines: false,
        }
    }
}

/// Persisted callout annotation stored in [`PlotMemory`].
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct SavedCallout {
    /// Target plot coordinate `[x, y]`.
    pub point: [f64; 2],
    /// Callout text label (limited to 128 characters).
    pub label: String,
    /// Screen pixel offset `[dx, dy]` for label placement and leader line.
    pub offset: [f32; 2],
}

impl SavedCallout {
    /// Create a new saved callout annotation, truncating the label to 128 characters.
    pub fn new(point: [f64; 2], label: impl Into<String>, offset: [f32; 2]) -> Self {
        let mut label = label.into();
        if label.trim().is_empty() {
            let x_str = crate::default_format_readout_value(point[0], 2, 4);
            let y_str = crate::default_format_readout_value(point[1], 2, 4);
            label = format!("({x_str}, {y_str})");
        }
        if label.chars().count() > 128 {
            label = label.chars().take(128).collect();
        }
        Self {
            point,
            label,
            offset,
        }
    }
}

/// Persisted canvas callout annotation data.
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasCallout {
    pub target_point: [f64; 2],
    pub label_offset: [f32; 2],
    pub text: String,
}

impl From<CanvasCallout> for SavedCallout {
    fn from(c: CanvasCallout) -> Self {
        Self::new(c.target_point, c.text, c.label_offset)
    }
}

#[cfg(feature = "serde")]
#[inline]
fn default_grid_density() -> f32 {
    8.0
}

#[cfg(feature = "serde")]
#[inline]
fn default_true() -> bool {
    true
}

#[cfg(feature = "serde")]
#[inline]
fn default_show_grid() -> Vec2b {
    Vec2b::new(true, true)
}

impl PlotMemory {
    #[inline]
    pub fn transform(&self) -> PlotTransform {
        self.transform
    }

    #[inline]
    pub fn set_transform(&mut self, t: PlotTransform) {
        self.transform = t;
    }

    #[inline]
    pub fn transform_mut(&mut self) -> &mut PlotTransform {
        &mut self.transform
    }

    #[inline]
    pub fn clear_axis_thickness(&mut self) {
        self.x_axis_thickness.clear();
        self.y_axis_thickness.clear();
    }

    /// Plot-space bounds.
    #[inline]
    pub fn bounds(&self) -> &PlotBounds {
        self.transform.bounds()
    }

    /// Plot-space bounds.
    #[inline]
    pub fn set_bounds(&mut self, bounds: PlotBounds) {
        self.transform.set_bounds(bounds);
    }
}

#[cfg(feature = "serde")]
impl PlotMemory {
    pub fn load(ctx: &Context, id: Id) -> Option<Self> {
        ctx.data_mut(|d| d.get_persisted(id))
    }

    pub fn store(self, ctx: &Context, id: Id) {
        ctx.data_mut(|d| d.insert_persisted(id, self));
    }
}

#[cfg(not(feature = "serde"))]
impl PlotMemory {
    pub fn load(ctx: &Context, id: Id) -> Option<Self> {
        ctx.data_mut(|d| d.get_temp(id))
    }

    pub fn store(self, ctx: &Context, id: Id) {
        ctx.data_mut(|d| d.insert_temp(id, self));
    }
}
