//! Pure offscreen export primitive and imported-dataset data structures shared between
//! `egui_plot` items and `plot_workbench` exporters.

use std::sync::Arc;

use crate::SharedPoints;

#[cfg(feature = "serde")]
fn default_show_points() -> bool {
    true
}

/// A persisted imported 2D dataset overlaid on a plot.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct ImportedDataset {
    /// Name/label of the dataset (e.g. column header or file name).
    pub name: String,
    /// Numerical `[x, y]` coordinates.
    pub points: Vec<[f64; 2]>,
    /// Whether the dataset is currently visible in the plot overlay.
    pub visible: bool,
    /// Whether scatter marker points are rendered for this overlay series.
    #[cfg_attr(feature = "serde", serde(default = "default_show_points"))]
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

/// Offscreen-drawable plot primitive extracted from [`crate::PlotItem`] instances.
#[derive(Clone, Debug)]
pub enum ExportPrimitive {
    /// Connected polyline or closed polygon series.
    Polyline {
        /// Series name.
        name: String,
        /// Ordered 2D coordinates in plot space.
        points: SharedPoints,
        /// Stroke color (`Color32::TRANSPARENT` falls back to the export palette).
        color: egui::Color32,
        /// Stroke width in UI points.
        stroke_width: f32,
        /// Whether the last point connects back to the first point.
        closed: bool,
        /// Optional interior fill color for closed polygons.
        fill: Option<egui::Color32>,
    },
    /// Discrete scatter marker points.
    Points {
        /// Series name.
        name: String,
        /// 2D marker coordinates in plot space.
        points: SharedPoints,
        /// Marker color (`Color32::TRANSPARENT` falls back to the export palette).
        color: egui::Color32,
        /// Marker radius in UI points.
        radius: f32,
    },
    /// Axis-aligned bar rectangle in plot coordinates.
    Bar {
        /// Series or bar name.
        name: String,
        /// Minimum `[x, y]` corner in plot space.
        min: [f64; 2],
        /// Maximum `[x, y]` corner in plot space.
        max: [f64; 2],
        /// Interior fill color.
        fill: egui::Color32,
        /// Outline stroke color.
        stroke_color: egui::Color32,
        /// Outline stroke width in UI points.
        stroke_width: f32,
    },
    /// Directed vector segment with an arrowhead at `tip`.
    Arrow {
        /// Series name.
        name: String,
        /// Arrow tail `[x, y]` in plot space.
        origin: [f64; 2],
        /// Arrow head `[x, y]` in plot space.
        tip: [f64; 2],
        /// Optional arrowhead wing length in UI points.
        tip_length: Option<f32>,
        /// Arrow stroke color.
        color: egui::Color32,
    },
    /// Five-number summary box-and-whisker element.
    BoxElem {
        /// Series or box name.
        name: String,
        /// `true` when oriented vertically (argument on X, spread on Y).
        vertical: bool,
        /// Coordinate along the independent axis.
        argument: f64,
        /// Lower whisker value.
        lower_whisker: f64,
        /// First quartile (25th percentile) value.
        quartile1: f64,
        /// Median (50th percentile) value.
        median: f64,
        /// Third quartile (75th percentile) value.
        quartile3: f64,
        /// Upper whisker value.
        upper_whisker: f64,
        /// IQR box width along the argument axis.
        box_width: f64,
        /// Whisker end-cap width along the argument axis.
        whisker_width: f64,
        /// IQR box fill color.
        fill: egui::Color32,
        /// Box, median, and whisker stroke color.
        stroke_color: egui::Color32,
        /// Stroke width in UI points.
        stroke_width: f32,
    },
    /// Embedded raster image in plot coordinates or full plot area.
    RasterImage {
        /// Image label.
        name: String,
        /// Raster pixel buffer.
        image: Arc<egui::ColorImage>,
        /// Optional `[min_x, max_x, min_y, max_y]` plot-space bounds.
        bounds: Option<[f64; 4]>,
    },
}

/// Deferred offscreen primitive handle stored during interactive frame rendering and materialized on export.
#[derive(Clone, Debug)]
pub enum DeferredPlotPrimitive {
    /// Zero-copy [`SharedPoints`] polyline or polygon series.
    SharedPolyline {
        /// Series name.
        name: String,
        /// Shared `[x, y]` plot-space coordinates.
        points: SharedPoints,
        /// Stroke color.
        color: egui::Color32,
        /// Stroke width in UI points.
        stroke_width: f32,
        /// Whether the polyline is closed.
        closed: bool,
        /// Optional polygon fill color.
        fill: Option<egui::Color32>,
    },
    /// Zero-copy [`SharedPoints`] scatter marker series.
    SharedPoints {
        /// Series name.
        name: String,
        /// Shared `[x, y]` plot-space coordinates.
        points: SharedPoints,
        /// Marker color.
        color: egui::Color32,
        /// Marker radius in UI points.
        radius: f32,
    },
    /// Zero-copy shared polyline or polygon series.
    Polyline {
        /// Series name.
        name: String,
        /// Shared plot-space points.
        points: Arc<Vec<crate::PlotPoint>>,
        /// Stroke color.
        color: egui::Color32,
        /// Stroke width in UI points.
        stroke_width: f32,
        /// Whether the polyline is closed.
        closed: bool,
        /// Optional polygon fill color.
        fill: Option<egui::Color32>,
    },
    /// Zero-copy batch of disjoint polyline segments sharing stroke style.
    PolylineBatch {
        /// Series name.
        name: String,
        /// Disjoint polyline segments in plot space.
        segments: Arc<Vec<Vec<crate::PlotPoint>>>,
        /// Stroke color.
        color: egui::Color32,
        /// Stroke width in UI points.
        stroke_width: f32,
    },
    /// Zero-copy shared scatter marker series.
    Points {
        /// Series name.
        name: String,
        /// Shared plot-space points.
        points: Arc<Vec<crate::PlotPoint>>,
        /// Marker color.
        color: egui::Color32,
        /// Marker radius in UI points.
        radius: f32,
    },
    /// Zero-copy shared vector field arrows.
    Arrows {
        /// Series name.
        name: String,
        /// Shared arrow tail coordinates.
        origins: Arc<Vec<crate::PlotPoint>>,
        /// Shared arrow head coordinates.
        tips: Arc<Vec<crate::PlotPoint>>,
        /// Optional arrowhead wing length in UI points.
        tip_length: Option<f32>,
        /// Arrow stroke color.
        color: egui::Color32,
    },
    /// Pre-built export primitives (e.g., bars, box plots, or explicit caller primitives).
    Eager(Vec<ExportPrimitive>),
    /// Zero-allocation callback handle materialized only when offscreen export runs.
    Lazy(LazyPlotPrimitives),
}

type LazyPlotPrimitivesFn = dyn Fn(&mut Vec<ExportPrimitive>) + Send + Sync;

/// Reference-counted callback producing [`ExportPrimitive`] items on cold offscreen export paths.
#[derive(Clone)]
pub struct LazyPlotPrimitives(Arc<LazyPlotPrimitivesFn>);

impl LazyPlotPrimitives {
    /// Wraps a lazy primitive emitter closure in a shared handle.
    #[must_use]
    pub fn new(emitter: impl Fn(&mut Vec<ExportPrimitive>) + Send + Sync + 'static) -> Self {
        Self(Arc::new(emitter))
    }

    /// Invokes the lazy emitter callback to append primitives into `out`.
    pub fn materialize_into(&self, out: &mut Vec<ExportPrimitive>) {
        (self.0)(out);
    }
}

impl std::fmt::Debug for LazyPlotPrimitives {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("LazyPlotPrimitives")
            .field(&(Arc::as_ptr(&self.0) as *const () as usize))
            .finish()
    }
}

impl DeferredPlotPrimitive {
    /// Materializes this deferred entry into concrete [`ExportPrimitive`] values.
    pub fn materialize_into(&self, out: &mut Vec<ExportPrimitive>) {
        match self {
            Self::SharedPolyline {
                name,
                points,
                color,
                stroke_width,
                closed,
                fill,
            } => {
                if !points.is_empty() {
                    out.push(ExportPrimitive::Polyline {
                        name: name.clone(),
                        points: points.clone(),
                        color: *color,
                        stroke_width: *stroke_width,
                        closed: *closed,
                        fill: *fill,
                    });
                }
            }
            Self::SharedPoints {
                name,
                points,
                color,
                radius,
            } => {
                if !points.is_empty() {
                    out.push(ExportPrimitive::Points {
                        name: name.clone(),
                        points: points.clone(),
                        color: *color,
                        radius: *radius,
                    });
                }
            }
            Self::Polyline {
                name,
                points,
                color,
                stroke_width,
                closed,
                fill,
            } => {
                if !points.is_empty() {
                    out.push(ExportPrimitive::Polyline {
                        name: name.clone(),
                        points: points.iter().map(|p| [p.x, p.y]).collect(),
                        color: *color,
                        stroke_width: *stroke_width,
                        closed: *closed,
                        fill: *fill,
                    });
                }
            }
            Self::PolylineBatch {
                name,
                segments,
                color,
                stroke_width,
            } => {
                for seg in segments.iter().filter(|seg| !seg.is_empty()) {
                    out.push(ExportPrimitive::Polyline {
                        name: name.clone(),
                        points: seg.iter().map(|p| [p.x, p.y]).collect(),
                        color: *color,
                        stroke_width: *stroke_width,
                        closed: false,
                        fill: None,
                    });
                }
            }
            Self::Points {
                name,
                points,
                color,
                radius,
            } => {
                if !points.is_empty() {
                    out.push(ExportPrimitive::Points {
                        name: name.clone(),
                        points: points.iter().map(|p| [p.x, p.y]).collect(),
                        color: *color,
                        radius: *radius,
                    });
                }
            }
            Self::Arrows {
                name,
                origins,
                tips,
                tip_length,
                color,
            } => {
                for (origin, tip) in origins.iter().zip(tips.iter()) {
                    out.push(ExportPrimitive::Arrow {
                        name: name.clone(),
                        origin: [origin.x, origin.y],
                        tip: [tip.x, tip.y],
                        tip_length: *tip_length,
                        color: *color,
                    });
                }
            }
            Self::Eager(primitives) => out.extend(primitives.iter().cloned()),
            Self::Lazy(lazy) => lazy.materialize_into(out),
        }
    }
}
