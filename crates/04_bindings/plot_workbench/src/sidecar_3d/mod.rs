//! World-coordinate 3D series sidecar for [`egui_plot::Plot`] viewports.
//!
//! Maps projected 2D [`egui_plot::PlotItem`] vertices back to immutable world
//! `[f64; 3]` coordinates so hover tooltips, keyboard point navigation,
//! `Table View`, CSV exports, and JSON exports remain invariant to 3D camera pose.

use std::sync::Arc;

use ahash::HashMap;
use egui::{Color32, Id};
use egui_plot::{PlotUi, SharedPoints};

pub use egui_plot::format::format_world_coord;

/// Extension methods attaching a [`Plot3DSeriesSidecar`] to an [`egui_plot::PlotUi`].
pub trait PlotUi3DExt {
    /// Attaches a world-coordinate 3D series sidecar to this plot frame.
    fn set_3d_sidecar(&mut self, sidecar: Plot3DSeriesSidecar);

    /// Returns a shared reference to the 3D series sidecar if attached.
    fn sidecar_3d(&self) -> Option<&Plot3DSeriesSidecar>;

    /// Returns a mutable reference to the 3D series sidecar, initializing an empty one if needed.
    fn sidecar_3d_mut(&mut self) -> &mut Plot3DSeriesSidecar;
}

impl PlotUi3DExt for PlotUi<'_> {
    fn set_3d_sidecar(&mut self, sidecar: Plot3DSeriesSidecar) {
        self.set_sidecar_3d_any(Arc::new(sidecar));
    }

    fn sidecar_3d(&self) -> Option<&Plot3DSeriesSidecar> {
        self.sidecar_3d_any()
            .and_then(|any| any.downcast_ref::<Plot3DSeriesSidecar>())
    }

    fn sidecar_3d_mut(&mut self) -> &mut Plot3DSeriesSidecar {
        ensure_sidecar_3d_mut(self.sidecar_3d_slot_mut())
    }
}

fn ensure_sidecar_3d_mut(
    slot: &mut Option<Arc<dyn std::any::Any + Send + Sync>>,
) -> &mut Plot3DSeriesSidecar {
    let needs_init = slot
        .as_deref()
        .and_then(|any| any.downcast_ref::<Plot3DSeriesSidecar>())
        .is_none();
    if needs_init {
        *slot = Some(Arc::new(Plot3DSeriesSidecar::default()));
    }
    let arc = slot.as_mut().expect("sidecar slot initialized above");
    if Arc::get_mut(arc).is_none() {
        let cloned = arc
            .downcast_ref::<Plot3DSeriesSidecar>()
            .cloned()
            .unwrap_or_default();
        *arc = Arc::new(cloned);
    }
    Arc::get_mut(arc)
        .expect("sidecar uniquely owned")
        .downcast_mut::<Plot3DSeriesSidecar>()
        .expect("sidecar type verified")
}

/// A logical 3D series pairing projected 2D canvas points with immutable world `(x, y, z)` coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct Plot3DSeries {
    /// Display name of the 3D series.
    pub name: String,
    /// Projected 2D viewport coordinates `[proj_x, proj_y]` matching `world` 1:1.
    pub projected: Vec<[f64; 2]>,
    /// Immutable world-space coordinates `[x, y, z]`.
    pub world: Vec<[f64; 3]>,
    /// Representative series stroke or marker color.
    pub color: Color32,
}

impl Plot3DSeries {
    /// Creates a new logical 3D series.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        projected: Vec<[f64; 2]>,
        world: Vec<[f64; 3]>,
        color: Color32,
    ) -> Self {
        Self {
            name: name.into(),
            projected,
            world,
            color,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Plot3DSeriesSidecarInner {
    item_vertices: HashMap<Id, Vec<[f64; 3]>>,
    fallback_vertices: Vec<([f64; 2], [f64; 3])>,
    series: Vec<Plot3DSeries>,
    series_projected_shared: Vec<SharedPoints>,
}

/// Sidecar attached to [`egui_plot::PlotUi`] storing per-item 3D vertex coordinates and logical 3D series.
///
/// Cloning [`Plot3DSeriesSidecar`] shares an internal reference-counted snapshot in $O(1)$ without
/// duplicating vertex maps or series buffers across idle frames; mutating methods detach via copy-on-write.
#[derive(Clone, Debug, Default)]
pub struct Plot3DSeriesSidecar {
    inner: Arc<Plot3DSeriesSidecarInner>,
}

impl Plot3DSeriesSidecar {
    /// Creates an empty 3D series sidecar.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the raw pointer address of the shared backing storage for zero-copy identity checks.
    #[must_use]
    pub fn shared_ptr(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// Returns `true` when `self` and `other` share the same underlying allocation.
    #[must_use]
    pub fn shares_allocation_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Clears all stored vertices and series, reusing capacity if uniquely owned or allocating a fresh empty snapshot if shared.
    pub fn clear(&mut self) {
        if let Some(inner) = Arc::get_mut(&mut self.inner) {
            inner.item_vertices.clear();
            inner.fallback_vertices.clear();
            inner.series.clear();
            inner.series_projected_shared.clear();
        } else {
            self.inner = Arc::default();
        }
    }

    /// Associates an [`egui_plot::PlotItem`]'s `Id` with its per-vertex world `[x, y, z]` coordinates.
    pub fn register_item_vertices(&mut self, item_id: Id, world_vertices: Vec<[f64; 3]>) {
        Arc::make_mut(&mut self.inner)
            .item_vertices
            .insert(item_id, world_vertices);
    }

    /// Registers a projected-to-world coordinate pair for fallback hover lookup.
    pub fn register_projected_pair(&mut self, projected: [f64; 2], world: [f64; 3]) {
        Arc::make_mut(&mut self.inner)
            .fallback_vertices
            .push((projected, world));
    }

    /// Appends a logical 3D series for `Table View`, keyboard navigation, and dataset exports.
    pub fn push_series(&mut self, series: Plot3DSeries) {
        if !series.world.is_empty() {
            let shared = SharedPoints::from_slice(&series.projected);
            let inner = Arc::make_mut(&mut self.inner);
            inner.series_projected_shared.push(shared);
            inner.series.push(series);
        }
    }

    /// Returns the registered logical 3D series.
    #[must_use]
    pub fn series(&self) -> &[Plot3DSeries] {
        &self.inner.series
    }

    /// Returns `true` if any registered 3D series contains world points.
    #[must_use]
    pub fn has_export_points(&self) -> bool {
        self.inner.series.iter().any(|s| !s.world.is_empty())
    }

    /// Extracts `(name, world_points)` datasets for 3D CSV and JSON serialization.
    #[must_use]
    pub fn export_datasets_3d(&self) -> Vec<(String, Vec<[f64; 3]>)> {
        self.inner
            .series
            .iter()
            .filter(|s| !s.world.is_empty())
            .map(|s| (s.name.clone(), s.world.clone()))
            .collect()
    }

    /// Extracts `(name, projected_points, color)` tuples for 2D compatibility consumers.
    #[must_use]
    pub fn accessible_datasets_2d(&self) -> Vec<(String, Vec<[f64; 2]>, Color32)> {
        self.inner
            .series
            .iter()
            .filter(|s| !s.projected.is_empty())
            .map(|s| (s.name.clone(), s.projected.clone(), s.color))
            .collect()
    }

    /// Extracts `(name, shared_projected_points, color)` tuples for zero-copy 2D plot consumers.
    #[must_use]
    pub fn accessible_shared_datasets_2d(&self) -> Vec<(String, SharedPoints, Color32)> {
        self.inner
            .series
            .iter()
            .zip(&self.inner.series_projected_shared)
            .filter(|(s, _)| !s.projected.is_empty())
            .map(|(s, shared)| (s.name.clone(), shared.clone(), s.color))
            .collect()
    }

    /// Iterates over `(series_name, shared_projected_points)` pairs for deferred 2D dataset capture.
    pub fn iter_shared_projected_2d(&self) -> impl Iterator<Item = (&str, &SharedPoints)> {
        self.inner
            .series
            .iter()
            .zip(&self.inner.series_projected_shared)
            .filter(|(_, shared)| !shared.is_empty())
            .map(|(s, shared)| (s.name.as_str(), shared))
    }

    /// Resolves the immutable world `[x, y, z]` coordinate for a hovered [`egui_plot::PlotItem`] vertex.
    #[must_use]
    pub fn world_point(&self, item_id: Id, index: usize, projected: [f64; 2]) -> Option<[f64; 3]> {
        if let Some(world) = self
            .inner
            .item_vertices
            .get(&item_id)
            .and_then(|verts| verts.get(index))
            .copied()
        {
            return Some(world);
        }
        self.lookup_by_projected(projected)
    }

    fn lookup_by_projected(&self, projected: [f64; 2]) -> Option<[f64; 3]> {
        const MAX_DIST_SQ: f64 = 1e-12;
        for (proj, world) in &self.inner.fallback_vertices {
            let dx = proj[0] - projected[0];
            let dy = proj[1] - projected[1];
            if dx * dx + dy * dy <= MAX_DIST_SQ {
                return Some(*world);
            }
        }
        for s in &self.inner.series {
            for (proj, world) in s.projected.iter().zip(&s.world) {
                let dx = proj[0] - projected[0];
                let dy = proj[1] - projected[1];
                if dx * dx + dy * dy <= MAX_DIST_SQ {
                    return Some(*world);
                }
            }
        }
        None
    }
}

#[derive(Clone)]
enum DeferredDatasets3DEntry {
    Sidecar(Plot3DSeriesSidecar),
    Owned(Vec<(String, Vec<[f64; 3]>)>),
}

const LAST_PLOT_DATASETS_3D_KEY: &str = "PLOT_WORKBENCH_LAST_DATASETS_3D";

#[derive(Clone, Default)]
struct CapturedDatasets3D {
    entries: Vec<DeferredDatasets3DEntry>,
}

/// Clears the `egui::Context`-scoped 3D plot datasets recorded during the current frame.
pub fn clear_last_plot_datasets_3d(ctx: &egui::Context) {
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<CapturedDatasets3D>(Id::new(LAST_PLOT_DATASETS_3D_KEY))
            .entries
            .clear();
    });
}

/// Appends a shared [`Plot3DSeriesSidecar`] handle without cloning vertex arrays during the frame.
pub fn append_last_plot_sidecar_3d(ctx: &egui::Context, sidecar: &Plot3DSeriesSidecar) {
    if !sidecar.has_export_points() {
        return;
    }
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<CapturedDatasets3D>(Id::new(LAST_PLOT_DATASETS_3D_KEY))
            .entries
            .push(DeferredDatasets3DEntry::Sidecar(sidecar.clone()));
    });
}

/// Appends 3D world-coordinate datasets rendered during the current frame.
pub fn append_last_plot_datasets_3d(ctx: &egui::Context, datasets: &[(String, Vec<[f64; 3]>)]) {
    if datasets.is_empty() {
        return;
    }
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<CapturedDatasets3D>(Id::new(LAST_PLOT_DATASETS_3D_KEY))
            .entries
            .push(DeferredDatasets3DEntry::Owned(datasets.to_vec()));
    });
}

/// Returns all 3D world-coordinate datasets rendered during the current frame in `ctx`.
#[must_use]
pub fn get_last_plot_datasets_3d(ctx: &egui::Context) -> Vec<(String, Vec<[f64; 3]>)> {
    ctx.data_mut(|d| {
        let captured =
            d.get_temp_mut_or_default::<CapturedDatasets3D>(Id::new(LAST_PLOT_DATASETS_3D_KEY));
        let mut out = Vec::new();
        for entry in &captured.entries {
            match entry {
                DeferredDatasets3DEntry::Sidecar(sidecar) => {
                    out.extend(sidecar.export_datasets_3d());
                }
                DeferredDatasets3DEntry::Owned(items) => {
                    out.extend_from_slice(items);
                }
            }
        }
        out
    })
}
