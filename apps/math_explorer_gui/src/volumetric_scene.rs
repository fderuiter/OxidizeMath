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
use eframe::egui;
use math_commons::geometry::covariance_ellipse_ring_points;
pub use math_explorer::ai::gaussian_splatting::volumetric::VolumeCutFilter;
use math_explorer::ai::gaussian_splatting::{
    optimization::{determine_density_action, DensityAction},
    projection::{project_scene_with_pixel_spacing_into, SplatCameraProjection},
    rendering,
    volumetric::{
        extract_voxel_splats_into as extract_voxel_splats_kernel,
        rotation_from_normal as rotation_from_normal_kernel, VolumetricExtractParams,
        VoxelGridView,
    },
    Gaussian2D, Scene,
};
use math_explorer::applied::isosurface::{Point3D, VoxelGrid};
use nalgebra::{Matrix2, Point2, UnitQuaternion, Vector3};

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
    rasterize_splats_into(
        &ws.projected_splats,
        viewport_half_extent,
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

/// Rasterizes depth-sorted 2D Gaussians into `pixels` (`grid_dim x grid_dim`, inferred from length).
pub fn rasterize_splats_into(
    splats: &[Gaussian2D],
    viewport_half_extent: f64,
    pixels: &mut [egui::Color32],
) {
    rasterize_splats_with_pan_into(splats, viewport_half_extent, [0.0, 0.0], pixels);
}

/// Rasterizes depth-sorted 2D Gaussians into `pixels` shifted by 2D viewport `pan` offsets.
pub fn rasterize_splats_with_pan_into(
    splats: &[Gaussian2D],
    viewport_half_extent: f64,
    pan: [f64; 2],
    pixels: &mut [egui::Color32],
) {
    let grid_dim = (pixels.len() as f64).sqrt() as usize;
    if grid_dim == 0 || grid_dim * grid_dim != pixels.len() {
        return;
    }
    let span = 2.0 * viewport_half_extent;
    let inv_dim = 1.0 / (grid_dim as f64);
    for row_idx in 0..grid_dim {
        let y = pan[1] + viewport_half_extent - span * ((row_idx as f64 + 0.5) * inv_dim);
        let row_base = row_idx * grid_dim;
        for col_idx in 0..grid_dim {
            let x = pan[0] - viewport_half_extent + span * ((col_idx as f64 + 0.5) * inv_dim);
            let (rgb, accum_alpha) = rendering::blend_gaussians_rgba(splats, &Point2::new(x, y));
            let r = (rgb.x as f32).clamp(0.0, 1.0);
            let g = (rgb.y as f32).clamp(0.0, 1.0);
            let b = (rgb.z as f32).clamp(0.0, 1.0);
            let alpha = (accum_alpha as f32).clamp(0.0, 1.0).max(r).max(g).max(b);
            pixels[row_base + col_idx] =
                egui::Color32::from(egui::Rgba::from_rgba_premultiplied(r, g, b, alpha));
        }
    }
}
