#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
//! Shared zero-allocation volumetric `Gaussian3D` extraction, EWA projection, and rasterization
//! shared across `QuantumTab`, `AiTab`, and `MorphogenesisTab`.
// [cite:gaussian_splatting]
// [cite:isosurface_extraction]

#[path = "volumetric_scene_lensing.rs"]
pub mod lensing;
#[path = "volumetric_scene_presets.rs"]
pub mod presets;

use crate::camera::Camera3D;
use crate::math_commons::geometry::covariance_ellipse_ring_points;
use eframe::egui;
pub use oxidizemath::ai::gaussian_splatting::volumetric::VolumeCutFilter;
use oxidizemath::ai::gaussian_splatting::{
    optimization::{determine_density_action, DensityAction},
    projection::{project_scene_with_pixel_spacing_into, SplatCameraProjection},
    rasterize_gaussians_into,
    volumetric::{
        extract_voxel_splats_into as extract_voxel_splats_kernel,
        rotation_from_normal as rotation_from_normal_kernel, VolumetricExtractParams,
        VoxelGridView,
    },
    Gaussian2D, Scene, SplatRasterGrid, SplatRasterWorkspace,
};
use oxidizemath::cs::geometry::isosurface::{Point3D, VoxelGrid};
use oxidizemath::engine_linalg::nalgebra::{Matrix2, Point2, UnitQuaternion, Vector3};
use std::sync::Arc;

/// Raster resolution for real-time CPU/WASM Gaussian splat alpha compositing.
pub const SPLAT_GRID_SIZE: usize = 72;
/// Maximum number of active volumetric splats retained per frame for zero-allocation bounds.
pub const MAX_DYNAMIC_SPLATS: usize = 384;
/// Number of segments per `1.5σ` projected covariance ellipse ring.
const ELLIPSE_SEGMENTS: usize = 24;
/// Number of polyline vertices per closed covariance ellipse ring.
pub const ELLIPSE_POINTS: usize = ELLIPSE_SEGMENTS + 1;
const ELLIPSE_SIGMA: f64 = 1.5;
/// Positional gradient threshold for `determine_density_action`.
pub const GRAD_THRESHOLD: f64 = 0.10;
/// World-space scale threshold for `determine_density_action`.
pub const SCALE_THRESHOLD: f64 = 0.45;
/// Minimum opacity threshold before `determine_density_action` prunes a splat.
pub const OPACITY_THRESHOLD: f64 = 0.05;

/// Summary counts of adaptive Gaussian density control decisions across a 3D scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DensityActionCounts {
    /// Splats exceeding both gradient and world-space scale thresholds.
    pub split: usize,
    /// Splats exceeding gradient threshold while remaining compact.
    pub clone: usize,
    /// Converged splats below gradient threshold with sufficient opacity.
    pub keep: usize,
    /// Nearly transparent splats below the pruning opacity threshold.
    pub prune: usize,
}

/// Pre-allocated buffers for zero-allocation volumetric `Gaussian3D` extraction and rasterization.
pub struct VolumetricSplatWorkspace {
    /// Active 3D Gaussian scene populated in-place up to `MAX_DYNAMIC_SPLATS`.
    pub scene: Scene,
    /// Per-splat scalar field gradient magnitudes paired with `scene.gaussians`.
    pub grad_magnitudes: Vec<f64>,
    /// Depth-sorted 2D projected splats.
    pub projected_splats: Vec<Gaussian2D>,
    /// Optional `1.5σ` covariance ellipse rings for top-opacity splats.
    pub ellipse_rings: Vec<([[f64; 2]; ELLIPSE_POINTS], egui::Color32)>,
    /// Projected 2D splat centers.
    pub splat_centers: Vec<[f64; 2]>,
    /// Pre-allocated RGBA raster buffer (`SPLAT_GRID_SIZE * SPLAT_GRID_SIZE`).
    pub pixel_buffer: Vec<egui::Color32>,
    /// Pre-allocated single-arena 16x16 CSR tile rasterization workspace.
    pub raster_ws: SplatRasterWorkspace,
    /// Latest adaptive density control summary counts.
    pub density_counts: DensityActionCounts,
}

impl VolumetricSplatWorkspace {
    /// Pre-allocates all vectors for up to `max_splats` with zero runtime reallocation.
    pub fn with_capacity(max_splats: usize) -> Self {
        let cap = max_splats.max(16);
        let dual_cap = cap.saturating_mul(2);
        Self {
            scene: Scene {
                gaussians: Vec::with_capacity(cap),
            },
            grad_magnitudes: Vec::with_capacity(cap),
            projected_splats: Vec::with_capacity(dual_cap),
            ellipse_rings: Vec::with_capacity(dual_cap),
            splat_centers: Vec::with_capacity(dual_cap),
            pixel_buffer: vec![egui::Color32::TRANSPARENT; SPLAT_GRID_SIZE * SPLAT_GRID_SIZE],
            raster_ws: SplatRasterWorkspace::new(SPLAT_GRID_SIZE, SPLAT_GRID_SIZE, dual_cap),
            density_counts: DensityActionCounts::default(),
        }
    }

    /// Evaluates `determine_density_action` across `self.scene` and `self.grad_magnitudes` in-place.
    pub fn recompute_density_counts(&mut self, scale_multiplier: f64) -> DensityActionCounts {
        let safe_scale = if scale_multiplier.is_finite() {
            scale_multiplier.clamp(0.1, 10.0)
        } else {
            1.0
        };
        let mut counts = DensityActionCounts::default();
        let len = self.scene.gaussians.len().min(self.grad_magnitudes.len());
        for (g, &grad) in self.scene.gaussians[..len]
            .iter()
            .zip(&self.grad_magnitudes[..len])
        {
            let max_s = g.scale.x.max(g.scale.y).max(g.scale.z) * safe_scale;
            match determine_density_action(
                grad,
                max_s,
                g.opacity,
                GRAD_THRESHOLD,
                SCALE_THRESHOLD,
                OPACITY_THRESHOLD,
            ) {
                DensityAction::Split => counts.split += 1,
                DensityAction::Clone => counts.clone += 1,
                DensityAction::Keep => counts.keep += 1,
                DensityAction::Prune => counts.prune += 1,
            }
        }
        self.density_counts = counts;
        counts
    }
}

/// Aligns a local Z-axis to a unit surface normal `n` for tangentially flattened splat disks.
pub fn rotation_from_normal(normal: Point3D) -> UnitQuaternion<f64> {
    rotation_from_normal_kernel([normal.x as f64, normal.y as f64, normal.z as f64])
}

/// Extracts gradient-aligned `Gaussian3D` splats from `grid` into `ws` with zero heap allocations.
pub fn extract_voxel_splats_into(
    grid: &VoxelGrid,
    min_abs_value: f32,
    signed_palette: bool,
    cut: Option<VolumeCutFilter>,
    ws: &mut VolumetricSplatWorkspace,
) {
    let orig = grid.origin();
    let vs = grid.voxel_size();
    let view = VoxelGridView {
        dims: [grid.width(), grid.height(), grid.depth()],
        origin: [orig.x, orig.y, orig.z],
        voxel_size: [vs.x, vs.y, vs.z],
        data: grid.data(),
    };
    extract_voxel_splats_kernel(
        &view,
        VolumetricExtractParams {
            min_abs_value,
            signed_palette,
            cut,
        },
        &mut ws.scene.gaussians,
        &mut ws.grad_magnitudes,
    );
}

/// Projects `ws.scene` and rasterizes alpha-blended radiance pixels in-place with zero heap allocations.
pub fn project_and_rasterize_workspace(
    ws: &mut VolumetricSplatWorkspace,
    camera: &Camera3D,
    camera_distance: f64,
    viewport_half_extent: f64,
    scale_multiplier: f64,
    max_rings: usize,
) {
    let view_matrix = camera.view_matrix(camera_distance);
    let focal = camera_distance * (camera.zoom as f64);
    let proj = SplatCameraProjection {
        view_matrix,
        focal: (focal, focal),
        scale_multiplier,
    };
    let pixel_size = (2.0 * viewport_half_extent) / (SPLAT_GRID_SIZE as f64);
    project_scene_with_pixel_spacing_into(
        &ws.scene,
        &proj,
        (pixel_size, pixel_size),
        &mut ws.projected_splats,
    );
    ws.ellipse_rings.clear();
    ws.splat_centers.clear();
    let ring_limit = max_rings
        .min(ws.ellipse_rings.capacity())
        .min(ws.projected_splats.len());
    for splat in ws.projected_splats.iter().take(ring_limit) {
        if ws.splat_centers.len() < ws.splat_centers.capacity() {
            ws.splat_centers.push([splat.mean.x, splat.mean.y]);
        }
        let neg_two_conic = -2.0 * splat.conic;
        if let Some(cov2d) = neg_two_conic.try_inverse() {
            ws.ellipse_rings.push((
                covariance_ellipse_ring(splat.mean, &cov2d),
                splat_stroke_color(&splat.color, splat.opacity),
            ));
        }
    }
    rasterize_splats_with_workspace_into(
        &ws.projected_splats,
        [viewport_half_extent; 2],
        [0.0, 0.0],
        &mut ws.raster_ws,
        &mut ws.pixel_buffer,
    );
}

/// Computes a `1.5σ` 2D covariance contour polyline around `mean`.
pub fn covariance_ellipse_ring(
    mean: Point2<f64>,
    cov2d: &Matrix2<f64>,
) -> [[f64; 2]; ELLIPSE_POINTS] {
    covariance_ellipse_ring_points::<ELLIPSE_POINTS>(
        [mean.x, mean.y],
        cov2d[(0, 0)],
        cov2d[(0, 1)],
        cov2d[(1, 1)],
        ELLIPSE_SIGMA,
    )
}

/// Converts normalized RGB + opacity into a premultiplied stroke `Color32`.
pub fn splat_stroke_color(rgb: &Vector3<f64>, opacity: f64) -> egui::Color32 {
    let a = (opacity as f32).clamp(0.12, 0.85);
    let r = (rgb.x as f32).clamp(0.0, 1.0) * a;
    let g = (rgb.y as f32).clamp(0.0, 1.0) * a;
    let b = (rgb.z as f32).clamp(0.0, 1.0) * a;
    egui::Color32::from(egui::Rgba::from_rgba_premultiplied(r, g, b, a))
}

/// Double-buffered `Arc<egui::ColorImage>` pair recycled via `Arc::make_mut` during texture uploads.
pub struct RecycledColorImagePair {
    /// Ping-pong `ColorImage` slots reused without cloning pixel vectors in steady state.
    pub buffers: [Arc<egui::ColorImage>; 2],
    /// Index of the next preferred slot (`0` or `1`).
    pub active_slot: usize,
}

impl RecycledColorImagePair {
    /// Pre-allocates two transparent `grid_size × grid_size` `ColorImage` slots.
    #[must_use]
    pub fn new(grid_size: usize) -> Self {
        let make = || {
            Arc::new(egui::ColorImage {
                size: [grid_size, grid_size],
                source_size: egui::vec2(grid_size as f32, grid_size as f32),
                pixels: vec![egui::Color32::TRANSPARENT; grid_size * grid_size],
            })
        };
        Self {
            buffers: [make(), make()],
            active_slot: 0,
        }
    }

    /// Copies `src_pixels` into an unshared `Arc<egui::ColorImage>` slot and uploads it to `texture`.
    pub fn upload(
        &mut self,
        ctx: &egui::Context,
        name: &str,
        grid_size: usize,
        src_pixels: &[egui::Color32],
        texture: &mut Option<egui::TextureHandle>,
    ) {
        let slot = if Arc::strong_count(&self.buffers[self.active_slot]) == 1 {
            self.active_slot
        } else {
            self.active_slot ^ 1
        };
        let img = Arc::make_mut(&mut self.buffers[slot]);
        img.size = [grid_size, grid_size];
        img.source_size = egui::vec2(grid_size as f32, grid_size as f32);
        if img.pixels.len() == src_pixels.len() {
            img.pixels.copy_from_slice(src_pixels);
        } else {
            img.pixels.clear();
            img.pixels.extend_from_slice(src_pixels);
        }
        let image_data = egui::ImageData::Color(Arc::clone(&self.buffers[slot]));
        if let Some(tex) = texture {
            tex.set(image_data, egui::TextureOptions::LINEAR);
        } else {
            *texture = Some(ctx.load_texture(name, image_data, egui::TextureOptions::LINEAR));
        }
        self.active_slot = slot ^ 1;
    }
}

/// Rasterizes depth-sorted 2D Gaussians into `pixels` using a pre-allocated [`SplatRasterWorkspace`].
pub fn rasterize_splats_with_workspace_into(
    splats: &[Gaussian2D],
    half_extents: [f64; 2],
    pan: [f64; 2],
    raster_ws: &mut SplatRasterWorkspace,
    pixels: &mut [egui::Color32],
) {
    let grid_dim = (pixels.len() as f64).sqrt() as usize;
    if grid_dim == 0 || grid_dim * grid_dim != pixels.len() {
        return;
    }
    let safe_x = if half_extents[0].is_finite() && half_extents[0] > 0.1 {
        half_extents[0]
    } else {
        4.5
    };
    let safe_y = if half_extents[1].is_finite() && half_extents[1] > 0.1 {
        half_extents[1]
    } else {
        4.5
    };
    let grid = SplatRasterGrid::centered_viewport(grid_dim, grid_dim, safe_x, safe_y, pan);
    rasterize_gaussians_into(splats, grid, raster_ws);
    for (dst, src) in pixels.iter_mut().zip(raster_ws.rgba_pixels().iter()) {
        let r = (src[0] as f32).clamp(0.0, 1.0);
        let g = (src[1] as f32).clamp(0.0, 1.0);
        let b = (src[2] as f32).clamp(0.0, 1.0);
        let alpha = (src[3] as f32).clamp(0.0, 1.0).max(r).max(g).max(b);
        *dst = egui::Color32::from(egui::Rgba::from_rgba_premultiplied(r, g, b, alpha));
    }
}
