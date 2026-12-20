//! Volumetric solid mesh component merging, vertex sanitization, millimeter scaling,
//! and 1D radial node counting.
// [cite:isosurface_extraction]

use oxidize_core::mesh::{Mesh, Point3D, VertexColor, scale_mesh_to_millimeters};
use thiserror::Error;

/// Default low-elevation sRGB ramp endpoint for positive volumetric lobes.
pub const POS_LOW_RGB: [u8; 3] = [44, 152, 242];
/// Default high-elevation sRGB ramp endpoint for positive volumetric lobes.
pub const POS_HIGH_RGB: [u8; 3] = [88, 224, 252];
/// Default low-elevation sRGB ramp endpoint for negative volumetric lobes.
pub const NEG_LOW_RGB: [u8; 3] = [236, 98, 52];
/// Default high-elevation sRGB ramp endpoint for negative volumetric lobes.
pub const NEG_HIGH_RGB: [u8; 3] = [252, 168, 84];
/// Default low-elevation sRGB ramp endpoint for implicit CAD solids.
pub const IMPLICIT_LOW_RGB: [u8; 3] = [38, 168, 236];
/// Default high-elevation sRGB ramp endpoint for implicit CAD solids.
pub const IMPLICIT_HIGH_RGB: [u8; 3] = [84, 230, 176];

/// Typed errors returned by volumetric solid mesh post-processing helpers.
#[derive(Debug, Clone, PartialEq, Eq, Error, math_diagnostics::Diagnostic)]
pub enum VolumetricMeshError {
    /// Mesh contained no triangles at the requested isosurface threshold.
    #[error("No solid volume at current level / iso_threshold to export.")]
    EmptyVolume,
    /// Millimeter normalization failed.
    #[error("Millimeter mesh scaling error: {0}")]
    ScalingFailed(String),
}

/// Appends `src` vertices, normals, and offset triangle indices onto `dst`.
pub fn append_mesh_component(src: &Mesh, dst: &mut Mesh) {
    if src.indices.is_empty() {
        return;
    }
    let offset = dst.vertices.len();
    dst.vertices.extend_from_slice(&src.vertices);
    dst.normals.extend_from_slice(&src.normals);
    dst.indices
        .extend(src.indices.iter().map(|&idx| offset + idx));
}

/// Appends `src` onto `dst_mesh` with sanitized vertices/normals and Z-gradient vertex colors.
pub fn append_colored_mesh_component(
    src: &Mesh,
    low_rgb: [u8; 3],
    high_rgb: [u8; 3],
    viewport_extent: f32,
    dst_mesh: &mut Mesh,
    dst_colors: &mut Vec<VertexColor>,
) {
    if src.indices.is_empty() {
        return;
    }
    let base_vertex = dst_mesh.vertices.len();
    let span = (2.0 * viewport_extent).max(1e-3);
    for (idx, &v) in src.vertices.iter().enumerate() {
        let clean_v = sanitize_mesh_point(v);
        let raw_n = src
            .normals
            .get(idx)
            .copied()
            .unwrap_or(Point3D::new(0.0, 0.0, 1.0));
        dst_mesh.vertices.push(clean_v);
        dst_mesh.normals.push(sanitize_unit_normal(raw_n));
        let t = ((clean_v.z + viewport_extent) / span).clamp(0.0, 1.0);
        dst_colors.push(VertexColor::new(
            lerp_channel(low_rgb[0], high_rgb[0], t),
            lerp_channel(low_rgb[1], high_rgb[1], t),
            lerp_channel(low_rgb[2], high_rgb[2], t),
        ));
    }
    for &idx in &src.indices {
        dst_mesh.indices.push(base_vertex + idx);
    }
}

/// Replaces any non-finite coordinate of `p` with `0.0`.
#[must_use]
pub fn sanitize_mesh_point(p: Point3D) -> Point3D {
    Point3D::new(
        if p.x.is_finite() { p.x } else { 0.0 },
        if p.y.is_finite() { p.y } else { 0.0 },
        if p.z.is_finite() { p.z } else { 0.0 },
    )
}

/// Sanitizes and normalizes a vertex normal, falling back to `+Z` on degenerate inputs.
#[must_use]
pub fn sanitize_unit_normal(n: Point3D) -> Point3D {
    let clean = sanitize_mesh_point(n);
    let u = clean.normalize();
    if u.magnitude() > 0.5 {
        u
    } else {
        Point3D::new(0.0, 0.0, 1.0)
    }
}

/// Validates non-empty volume and scales `mesh` to `export_size_mm` millimeters.
pub fn scale_volumetric_mesh_mm(
    mesh: &mut Mesh,
    export_size_mm: f32,
) -> Result<(), VolumetricMeshError> {
    if mesh.indices.is_empty() {
        return Err(VolumetricMeshError::EmptyVolume);
    }
    scale_mesh_to_millimeters(mesh, export_size_mm)
        .map_err(|e| VolumetricMeshError::ScalingFailed(e.to_string()))
}

/// Counts sign-change radial nodes along a 1D ray of scalar samples (`|val| > eps`).
#[must_use]
pub fn count_radial_nodes_1d(samples: &[f32], eps: f32) -> usize {
    let mut prev_nonzero = 0.0_f32;
    let mut crossings = 0usize;
    for &val in samples {
        if val.abs() > eps {
            if prev_nonzero != 0.0 && (val > 0.0) != (prev_nonzero > 0.0) {
                crossings += 1;
            }
            prev_nonzero = val;
        }
    }
    crossings
}

fn lerp_channel(low: u8, high: u8, t: f32) -> u8 {
    let lo = f32::from(low);
    let hi = f32::from(high);
    (lo + (hi - lo) * t).round().clamp(0.0, 255.0) as u8
}
