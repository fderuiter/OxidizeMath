use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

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
    pub imported_datasets: Vec<crate::export_types::ImportedDataset>,

    /// Persisted callout annotations overlaid on the plot.
    #[cfg_attr(feature = "serde", serde(default))]
    pub callouts: Vec<crate::SavedCallout>,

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

    /// Transient per-plot memoization cache managed by registered [`crate::hooks::PlotChromeHooks`].
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) runtime_cache: Option<Arc<dyn Any + Send + Sync>>,
}

/// Persisted canvas callout annotation data.
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasCallout {
    pub target_point: [f64; 2],
    pub label_offset: [f32; 2],
    pub text: String,
}

impl From<CanvasCallout> for crate::SavedCallout {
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

    /// Clears the transient per-plot runtime cache.
    #[inline]
    pub fn reset_runtime_cache(&mut self) {
        self.runtime_cache = None;
    }

    /// Borrows the opaque runtime cache slot managed by [`crate::hooks::PlotChromeHooks`].
    #[inline]
    pub fn runtime_cache_slot(&self) -> Option<&(dyn Any + Send + Sync)> {
        self.runtime_cache.as_deref()
    }

    /// Mutably borrows the opaque runtime cache slot managed by [`crate::hooks::PlotChromeHooks`].
    #[inline]
    pub fn runtime_cache_slot_mut(&mut self) -> &mut Option<Arc<dyn Any + Send + Sync>> {
        &mut self.runtime_cache
    }

    /// Clears cached X-axis label thicknesses so they are re-measured on the next frame.
    #[inline]
    pub fn clear_x_axis_thickness(&mut self) {
        self.x_axis_thickness.clear();
    }

    /// Clears cached Y-axis label thicknesses so they are re-measured on the next frame.
    #[inline]
    pub fn clear_y_axis_thickness(&mut self) {
        self.y_axis_thickness.clear();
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
