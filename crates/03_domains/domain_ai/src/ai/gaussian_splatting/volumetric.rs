//! Zero-allocation volumetric `Gaussian3D` extraction from 3D scalar voxel slices.
//!
//! Operates purely on raw voxel slice views without depending on any peer Tier 3 domain crate.
// [cite:gaussian_splatting]

use super::Gaussian3D;
use engine_linalg::{Point3, Quat as UnitQuaternion, Vec3 as Vector3};
use math_commons::geometry::splat_grid_steps;

/// Half-space cutting plane filter applied during volumetric extraction (`coord[axis] <= max_coord` kept).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeCutFilter {
    /// Axis index (`0 = X`, `1 = Y`, `2 = Z`).
    pub axis: usize,
    /// World-space coordinate along `axis`; points with `coord > max_coord` are clipped away.
    pub max_coord: f64,
}

/// Borrowed view over a row-major `(z, y, x)` 3D scalar voxel field.
#[derive(Clone, Copy, Debug)]
pub struct VoxelGridView<'a> {
    /// Grid dimensions `[width, height, depth]`.
    pub dims: [usize; 3],
    /// World-space origin `[x, y, z]` of voxel `(0, 0, 0)`.
    pub origin: [f32; 3],
    /// World-space voxel spacing `[dx, dy, dz]`.
    pub voxel_size: [f32; 3],
    /// Flattened scalar field values of length `dims[0] * dims[1] * dims[2]`.
    pub data: &'a [f32],
}

/// Extraction thresholds and palette options for [`extract_voxel_splats_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricExtractParams {
    /// Minimum absolute scalar magnitude required to emit a splat.
    pub min_abs_value: f32,
    /// When `true`, uses a diverging blue/orange signed colormap; otherwise a sequential teal palette.
    pub signed_palette: bool,
    /// Optional half-space cutting plane filter.
    pub cut: Option<VolumeCutFilter>,
}

/// Aligns the local `+Z` axis to a surface normal vector for tangentially flattened splat disks.
///
/// # Mathematical Formulation
/// Normalizes $\hat{n} = n / \|n\|_2$ and constructs the shortest-arc unit quaternion mapping
/// $\hat{e}_z = (0, 0, 1)^\top$ to $\hat{n}$, handling the antiparallel case $\hat{n}\cdot\hat{e}_z < -0.9999$
/// via a $\pi$-radian rotation about the $+X$ axis.
///
/// # Arguments
/// * `normal` - Surface normal vector `[nx, ny, nz]`.
///
/// # Returns
/// Unit quaternion aligning local `+Z` with `normal`.
///
/// # Edge Cases & Diagnostics
/// Returns `UnitQuaternion::identity()` when `||normal|| < 1e-6`.
#[must_use]
#[verified_engine::verified]
pub fn rotation_from_normal(normal: [f64; 3]) -> UnitQuaternion<f64> {
    let target = Vector3::new(normal[0], normal[1], normal[2]);
    let norm = target.norm();
    if norm < 1e-6 {
        return UnitQuaternion::identity();
    }
    let unit = target / norm;
    let z_axis = Vector3::z();
    let dot = unit.dot(&z_axis);
    if dot < -0.999_9 {
        UnitQuaternion::from_axis_angle(Vector3::x(), core::f64::consts::PI)
    } else {
        let axis = z_axis.cross(&unit);
        let w = 1.0 + dot;
        let q = UnitQuaternion::new(w, axis.x, axis.y, axis.z);
        let q_norm = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
        if q_norm > 1e-12 {
            UnitQuaternion::new(q.w / q_norm, q.x / q_norm, q.y / q_norm, q.z / q_norm)
        } else {
            UnitQuaternion::identity()
        }
    }
}

/// Maps a scalar voxel value and normalized relative intensity into linear RGB splat color.
///
/// # Mathematical Formulation
/// Evaluates a piecewise-linear diverging palette (cyan/blue for `val >= 0`, amber/red for
/// `val < 0`) when `signed_palette` is `true`, or a sequential teal-emerald ramp otherwise.
///
/// # Arguments
/// * `val` - Signed scalar voxel value.
/// * `rel` - Normalized relative intensity in `[0, 1]`.
/// * `signed_palette` - Selects diverging signed vs. sequential unsigned palette.
///
/// # Returns
/// Linear RGB color vector in `[0, 1]^3`.
///
/// # Edge Cases & Diagnostics
/// Pure arithmetic without allocations or panics.
#[must_use]
#[verified_engine::verified]
pub fn map_volumetric_splat_color(val: f32, rel: f64, signed_palette: bool) -> Vector3<f64> {
    if signed_palette {
        if val >= 0.0 {
            Vector3::new(0.18 + 0.25 * rel, 0.62 + 0.32 * rel, 0.96)
        } else {
            Vector3::new(0.96, 0.42 + 0.30 * rel, 0.20 + 0.18 * rel)
        }
    } else {
        Vector3::new(0.16 + 0.72 * rel, 0.82 - 0.18 * rel, 0.58 + 0.36 * rel)
    }
}

fn central_diff_normal_and_mag(
    grid: &VoxelGridView<'_>,
    x: usize,
    y: usize,
    z: usize,
) -> ([f64; 3], f64) {
    let [w, h, d] = grid.dims;
    let get = |xi: usize, yi: usize, zi: usize| -> f64 { grid.data[(zi * h + yi) * w + xi] as f64 };
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(w - 1);
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(h - 1);
    let zm = z.saturating_sub(1);
    let zp = (z + 1).min(d - 1);
    let dx = ((xp - xm).max(1) as f64) * (grid.voxel_size[0] as f64).max(1e-9);
    let dy = ((yp - ym).max(1) as f64) * (grid.voxel_size[1] as f64).max(1e-9);
    let dz = ((zp - zm).max(1) as f64) * (grid.voxel_size[2] as f64).max(1e-9);
    let gx = (get(xp, y, z) - get(xm, y, z)) / dx;
    let gy = (get(x, yp, z) - get(x, ym, z)) / dy;
    let gz = (get(x, y, zp) - get(x, y, zm)) / dz;
    let mag = (gx * gx + gy * gy + gz * gz).sqrt();
    if mag > 1e-12 {
        ([gx / mag, gy / mag, gz / mag], mag)
    } else {
        ([0.0, 0.0, 1.0], 0.0)
    }
}

/// Extracts gradient-aligned `Gaussian3D` splats from `grid` into preallocated output vectors.
///
/// # Mathematical Formulation
/// Subsamples the 3D voxel field via [`splat_grid_steps`], filters by `|v| >= max(min_abs_value, 0.14 * peak)`
/// and optional half-space `cut`, estimates local surface normal and gradient magnitude by central
/// differences, and emits flattened disk Gaussians aligned to the gradient normal.
///
/// # Arguments
/// * `grid` - Borrowed 3D scalar voxel grid view.
/// * `params` - Extraction thresholds, palette mode, and optional cut filter.
/// * `gaussians` - Preallocated output buffer cleared and populated up to its capacity.
/// * `grad_magnitudes` - Preallocated output buffer cleared and populated with normalized gradient magnitudes.
///
/// # Returns
/// Populates `gaussians` and `grad_magnitudes` in place with matching lengths.
///
/// # Edge Cases & Diagnostics
/// Performs zero heap allocations when `gaussians` and `grad_magnitudes` are preallocated; returns
/// immediately on empty grids or zero-capacity buffers.
#[verified_engine::verified]
pub fn extract_voxel_splats_into(
    grid: &VoxelGridView<'_>,
    params: VolumetricExtractParams,
    gaussians: &mut Vec<Gaussian3D>,
    grad_magnitudes: &mut Vec<f64>,
) {
    gaussians.clear();
    grad_magnitudes.clear();
    let cap = gaussians.capacity().min(grad_magnitudes.capacity());
    let [w, h, d] = grid.dims;
    let expected = w.saturating_mul(h).saturating_mul(d);
    if cap == 0 || expected == 0 || grid.data.len() < expected {
        return;
    }
    let peak = grid.data[..expected]
        .iter()
        .fold(1e-6_f32, |m, &v| m.max(v.abs()));
    let threshold = params.min_abs_value.max(peak * 0.14);
    let (z_start, z_step, xy_step) = splat_grid_steps(w, h, d, cap);
    let vs = grid.voxel_size;
    let orig = grid.origin;
    let base_r = ((vs[0].max(vs[1]).max(vs[2])) as f64) * (xy_step as f64) * 0.72;

    for z in (z_start..d).step_by(z_step) {
        let wz = (orig[2] + (z as f32) * vs[2]) as f64;
        for y in (0..h).step_by(xy_step) {
            let wy = (orig[1] + (y as f32) * vs[1]) as f64;
            for x in (0..w).step_by(xy_step) {
                if gaussians.len() >= cap {
                    return;
                }
                let wx = (orig[0] + (x as f32) * vs[0]) as f64;
                let coords = [wx, wy, wz];
                if let Some(c) = params.cut
                    && coords[c.axis.min(2)] > c.max_coord
                {
                    continue;
                }
                let val = grid.data[(z * h + y) * w + x];
                if val.abs() < threshold {
                    continue;
                }
                let (normal, grad_mag) = central_diff_normal_and_mag(grid, x, y, z);
                let rel = (val.abs() / peak).clamp(0.0, 1.0) as f64;
                let color = map_volumetric_splat_color(val, rel, params.signed_palette);
                let normal_compress = if grad_mag > 1e-3 { 0.45 } else { 0.85 };
                gaussians.push(Gaussian3D {
                    mean: Point3::new(wx, wy, wz),
                    scale: Vector3::new(base_r, base_r, base_r * normal_compress),
                    rotation: rotation_from_normal(normal),
                    opacity: (0.12 + 0.76 * rel).clamp(0.03, 0.92),
                    color,
                });
                grad_magnitudes.push(grad_mag / (peak as f64));
            }
        }
    }
}
