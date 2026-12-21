//! Thin GUI compatibility shim delegating parametric manifold mesh generation to
//! `oxidizemath::pure_math::differential_geometry::mesh_export`.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use crate::oxidize_core::mesh::Mesh;
use oxidizemath::pure_math::differential_geometry::mesh_export as core_mesh;
use oxidizemath::pure_math::differential_geometry::surface::ParametricSurface;

pub(super) use core_mesh::{
    clamp_grid_res, has_direct_periodic_seams, has_klein_seam_topology, has_polar_singularities,
    is_standard_tau_domain,
};
pub use core_mesh::{DEFAULT_WALL_THICKNESS, MAX_WALL_THICKNESS, MIN_WALL_THICKNESS};

/// Builds a closed genus-0 manifold mesh for polar surfaces (`v` in `[0, PI]`, welded poles).
pub fn polar_surface_to_manifold_mesh(
    surface: &dyn ParametricSurface,
    u_res: usize,
    v_res: usize,
) -> Result<Mesh, crate::GuiError> {
    core_mesh::polar_surface_to_manifold_mesh(surface, u_res, v_res).map_err(crate::GuiError::from)
}

/// Builds a closed genus-1 manifold mesh for doubly periodic surfaces (`u, v` in `[0, 2*PI)`).
pub fn periodic_surface_to_manifold_mesh(
    surface: &dyn ParametricSurface,
    u_res: usize,
    v_res: usize,
) -> Result<Mesh, crate::GuiError> {
    core_mesh::periodic_surface_to_manifold_mesh(surface, u_res, v_res)
        .map_err(crate::GuiError::from)
}

/// Extrudes a normal-offset solid shell (`wall_thickness` in `[0.05, 0.50]`) stitching Klein seams.
pub fn extrude_surface_wall_shell(
    surface: &dyn ParametricSurface,
    u_res: usize,
    v_res: usize,
    wall_thickness: f64,
) -> Result<Mesh, crate::GuiError> {
    core_mesh::extrude_surface_wall_shell(surface, u_res, v_res, wall_thickness)
        .map_err(crate::GuiError::from)
}

/// Extrudes an open rectangular `(u, v)` surface patch into a closed genus-0 solid slab.
pub fn extrude_open_patch_wall_shell(
    surface: &dyn ParametricSurface,
    u_range: (f64, f64),
    v_range: (f64, f64),
    u_res: usize,
    v_res: usize,
    wall_thickness: f64,
) -> Result<Mesh, crate::GuiError> {
    core_mesh::extrude_open_patch_wall_shell(
        surface,
        u_range,
        v_range,
        u_res,
        v_res,
        wall_thickness,
    )
    .map_err(crate::GuiError::from)
}

/// Dispatches `surface` over `(u_range, v_range)` to polar welding, periodic welding, Klein shell,
/// or rim-stitched open slab extrusion.
pub fn surface_to_mesh_with_domain_and_thickness(
    surface: &dyn ParametricSurface,
    u_range: (f64, f64),
    v_range: (f64, f64),
    u_res: usize,
    v_res: usize,
    wall_thickness: f64,
) -> Result<Mesh, crate::GuiError> {
    core_mesh::surface_to_mesh_with_domain_and_thickness(
        surface,
        u_range,
        v_range,
        u_res,
        v_res,
        wall_thickness,
    )
    .map_err(crate::GuiError::from)
}

#[cfg(test)]
#[path = "export_utils_tests.rs"]
mod tests;

#[cfg(test)]
pub use tests::{count_open_and_nonmanifold_edges, euler_characteristic, signed_volume};
