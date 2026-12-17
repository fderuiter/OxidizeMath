#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
//! Pre-allocated volumetric `Gaussian3D` splat workspace and 3D Turing gyroid seeding adapter
//! for [`super::VolumetricFieldStudioTool`].
// [cite:gaussian_splatting]
// [cite:isosurface_extraction]

use crate::camera::Camera3D;
use crate::volumetric_scene::{
    covariance_ellipse_ring, fill_3d_turing_gyroid_slices, rgba_f64_to_color32_into,
    safe_viewport_half_extents, splat_stroke_color, DensityActionCounts, ELLIPSE_POINTS,
    GRAD_THRESHOLD, OPACITY_THRESHOLD, SCALE_THRESHOLD, SPLAT_GRID_SIZE,
};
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
use oxidizemath::biology::diffusion::FiniteDifference3D;
use oxidizemath::biology::morphogenesis::{SchnakenbergKinetics, TuringSystem};
use oxidizemath::cs::geometry::isosurface::{Point3D, VoxelGrid};
use oxidizemath::engine_linalg::nalgebra::UnitQuaternion;

/// Pre-allocated buffers for zero-allocation volumetric `Gaussian3D` extraction and rasterization.
pub struct VolumetricSplatWorkspace {
    /// Active 3D Gaussian scene populated in-place.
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

    /// Evaluates adaptive density actions across `self.scene` and `self.grad_magnitudes`.
    pub fn recompute_density_counts(&mut self, scale_multiplier: f64) -> DensityActionCounts {
        let safe_scale = scale_multiplier.clamp(0.1, 10.0);
        let scale = if safe_scale.is_finite() {
            safe_scale
        } else {
            1.0
        };
        let mut counts = DensityActionCounts::default();
        for (g, &grad) in self.scene.gaussians.iter().zip(&self.grad_magnitudes) {
            let max_axis = g.scale.x.max(g.scale.y).max(g.scale.z) * scale;
            match determine_density_action(
                grad,
                max_axis,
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

/// Aligns a local Z-axis to a unit surface normal `normal` for tangentially flattened splat disks.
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

/// Projects `ws.scene` and rasterizes alpha-blended radiance pixels in-place.
pub fn project_and_rasterize_workspace(
    ws: &mut VolumetricSplatWorkspace,
    camera: &Camera3D,
    camera_distance: f64,
    viewport_half_extent: f64,
    scale_multiplier: f64,
    max_rings: usize,
) {
    let focal = camera_distance * (camera.zoom as f64);
    let proj = SplatCameraProjection {
        view_matrix: camera.view_matrix(camera_distance),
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
    let limit = max_rings
        .min(ws.ellipse_rings.capacity())
        .min(ws.projected_splats.len());
    for splat in ws.projected_splats.iter().take(limit) {
        if ws.splat_centers.len() < ws.splat_centers.capacity() {
            ws.splat_centers.push([splat.mean.x, splat.mean.y]);
        }
        if let Some(cov2d) = (-2.0 * splat.conic).try_inverse() {
            ws.ellipse_rings.push((
                covariance_ellipse_ring(splat.mean, &cov2d),
                splat_stroke_color(&splat.color, splat.opacity),
            ));
        }
    }
    let (safe_x, safe_y) = safe_viewport_half_extents([viewport_half_extent; 2]);
    let grid = SplatRasterGrid::centered_viewport(
        SPLAT_GRID_SIZE,
        SPLAT_GRID_SIZE,
        safe_x,
        safe_y,
        [0.0, 0.0],
    );
    rasterize_gaussians_into(&ws.projected_splats, grid, &mut ws.raster_ws);
    rgba_f64_to_color32_into(ws.raster_ws.rgba_pixels(), &mut ws.pixel_buffer);
}

/// Seeds a deterministic 3D Schnakenberg gyroid field using triply periodic harmonics.
pub fn seed_3d_turing_gyroid(
    sys: &mut TuringSystem<2, SchnakenbergKinetics, FiniteDifference3D>,
    dim: usize,
    a: f64,
    b: f64,
    seed: u64,
) {
    let n = dim * dim * dim;
    let mut u_buf = vec![0.0_f64; n];
    let mut v_buf = vec![0.0_f64; n];
    fill_3d_turing_gyroid_slices(&mut u_buf, &mut v_buf, dim, a, b, seed);
    sys.u_mut()[..n].copy_from_slice(&u_buf);
    sys.v_mut()[..n].copy_from_slice(&v_buf);
    for _ in 0..6 {
        sys.step(0.008);
    }
}
