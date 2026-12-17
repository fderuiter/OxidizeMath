#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
//! Domain-agnostic volumetric Gaussian splat constants, color-image recycling, covariance ellipse
//! geometry, and deterministic 2D/3D field seeding helpers shared across GUI workbenches.

use crate::math_commons::geometry::covariance_ellipse_ring_points;
use crate::math_commons::math_kernel::types::{flatten_2d_index, flatten_3d_index};
use eframe::egui;
use oxidizemath::engine_linalg::{Mat2 as Matrix2, Point2, Vec3 as Vector3};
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
/// Positional gradient threshold for adaptive Gaussian density control.
pub const GRAD_THRESHOLD: f64 = 0.10;
/// World-space scale threshold for adaptive Gaussian density control.
pub const SCALE_THRESHOLD: f64 = 0.45;
/// Minimum opacity threshold before adaptive Gaussian density control prunes a splat.
pub const OPACITY_THRESHOLD: f64 = 0.05;
/// Number of vertices in a closed gravitational caustic / critical-curve ring polyline.
pub const CAUSTIC_RING_POINTS: usize = 65;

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

/// Deterministic PCG-style PRNG used to seed reproducible initial perturbations across 2D/3D grids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    /// Creates a new deterministic PRNG seeded with `seed`.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Samples a uniform `f64` in `[0.0, 1.0]`.
    pub fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = self.state;
        let x = x ^ (x >> 18);
        let rot = (x >> 27) as u32;
        let val = (x as u32).rotate_right(rot);
        (val as f64) / (u32::MAX as f64)
    }

    /// Samples a uniform `f64` in `[min, max]`.
    pub fn range(&mut self, min: f64, max: f64) -> f64 {
        min + self.next_f64() * (max - min)
    }
}

/// Builds a closed `CAUSTIC_RING_POINTS` polyline circle centered at `center` with `radius`.
#[must_use]
pub fn build_circle_ring(center: [f64; 2], radius: f64) -> [[f64; 2]; CAUSTIC_RING_POINTS] {
    let r = radius.max(0.0);
    let mut pts = [[0.0_f64; 2]; CAUSTIC_RING_POINTS];
    let segs = (CAUSTIC_RING_POINTS - 1) as f64;
    for (idx, slot) in pts.iter_mut().enumerate() {
        let theta = (idx as f64) * std::f64::consts::TAU / segs;
        let (sin_t, cos_t) = theta.sin_cos();
        *slot = [center[0] + r * cos_t, center[1] + r * sin_t];
    }
    pts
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

/// Clamps viewport half-extents to finite positive bounds for splat rasterization.
#[must_use]
pub fn safe_viewport_half_extents(half_extents: [f64; 2]) -> (f64, f64) {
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
    (safe_x, safe_y)
}

/// Converts linear `f64` RGBA radiance pixels into premultiplied `egui::Color32` pixels in-place.
pub fn rgba_f64_to_color32_into(src: &[[f64; 4]], dst: &mut [egui::Color32]) {
    for (out, px) in dst.iter_mut().zip(src.iter()) {
        let r = (px[0] as f32).clamp(0.0, 1.0);
        let g = (px[1] as f32).clamp(0.0, 1.0);
        let b = (px[2] as f32).clamp(0.0, 1.0);
        let alpha = (px[3] as f32).clamp(0.0, 1.0).max(r).max(g).max(b);
        *out = egui::Color32::from(egui::Rgba::from_rgba_premultiplied(r, g, b, alpha));
    }
}

/// Fills 3D `(u, v)` grids with deterministic triply-periodic gyroid harmonics around the
/// Schnakenberg steady state `(a + b, b / (a + b)^2)`.
pub fn fill_3d_turing_gyroid_slices(
    u: &mut [f64],
    v: &mut [f64],
    dim: usize,
    a: f64,
    b: f64,
    seed: u64,
) {
    let u_ss = (a + b).max(0.05);
    let v_ss = b / (u_ss * u_ss);
    let mut rng = SimpleRng::new(seed);
    let k = 2.0 * std::f64::consts::TAU / (dim.max(2) as f64);
    for z in 0..dim {
        let kz = (z as f64) * k;
        for y in 0..dim {
            let ky = (y as f64) * k;
            for x in 0..dim {
                let kx = (x as f64) * k;
                let idx = flatten_3d_index(x, y, z, dim, dim);
                let gyroid = kx.sin() * ky.cos() + ky.sin() * kz.cos() + kz.sin() * kx.cos();
                let jitter = (rng.next_f64() - 0.5) * 0.04;
                u[idx] = (u_ss + 0.22 * gyroid + jitter).max(0.02);
                v[idx] = (v_ss - 0.12 * gyroid - 0.5 * jitter).max(0.02);
            }
        }
    }
}

/// Extrudes a 2D mean-centered scalar slice into a 3D Gaussian-enveloped voxel buffer of depth `depth`.
#[must_use]
pub fn extrude_2d_slice_to_3d_voxels(
    u_slice: &[f64],
    width: usize,
    height: usize,
    depth: usize,
) -> Vec<f32> {
    let n2d = width * height;
    let mean = u_slice.iter().take(n2d).sum::<f64>() / (n2d as f64);
    let center_z = ((depth.saturating_sub(1)) as f32) * 0.5;
    let mut data = vec![0.0_f32; n2d * depth];
    for z in 0..depth {
        let z_env = (-0.6 * ((z as f32) - center_z).powi(2)).exp();
        for y in 0..height {
            for x in 0..width {
                let idx_2d = flatten_2d_index(x, y, width);
                let idx_3d = flatten_3d_index(x, y, z, width, height);
                let delta = (u_slice[idx_2d] - mean) as f32;
                data[idx_3d] = delta * z_env;
            }
        }
    }
    data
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
