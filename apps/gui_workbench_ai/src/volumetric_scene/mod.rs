#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
//! Zero-allocation volumetric `Gaussian3D` extraction, EWA projection, lensing, and rasterization
//! for `AiTab` and cross-workbench volumetric presets.
// [cite:gaussian_splatting]
// [cite:isosurface_extraction]

mod accretion_preset;
pub mod lensing;
pub mod presets;

use crate::camera::Camera3D;
use eframe::egui;
pub use gui_framework::volumetric_scene::{
    build_circle_ring, covariance_ellipse_ring, extrude_2d_slice_to_3d_voxels,
    fill_3d_turing_gyroid_slices, rgba_f64_to_color32_into, safe_viewport_half_extents,
    splat_stroke_color, DensityActionCounts, RecycledColorImagePair, SimpleRng,
    CAUSTIC_RING_POINTS, ELLIPSE_POINTS, GRAD_THRESHOLD, MAX_DYNAMIC_SPLATS, OPACITY_THRESHOLD,
    SCALE_THRESHOLD, SPLAT_GRID_SIZE,
};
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
use oxidizemath::engine_linalg::nalgebra::UnitQuaternion;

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
    let (safe_x, safe_y) = safe_viewport_half_extents(half_extents);
    let grid = SplatRasterGrid::centered_viewport(grid_dim, grid_dim, safe_x, safe_y, pan);
    rasterize_gaussians_into(splats, grid, raster_ws);
    rgba_f64_to_color32_into(raster_ws.rgba_pixels(), pixels);
}
