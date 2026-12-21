pub mod buckled_export;
pub mod buckled_flow;
/// Triangulated three-dimensional surface mesh representation (`Surface`).
pub mod cortical_mesh;
pub mod cotangent_mesh;
/// Submodule providing `heat_equation` types, traits, and algorithms.
pub mod heat_equation;
/// Intrinsic hyperbolic geometry on the Poincaré and Beltrami-Klein disks via $\mathrm{SU}(1,1)$.
pub mod hyperbolic;
/// Discretized 3D manifold mesh builders paired with cotangent Laplacians.
pub mod manifold_mesh;
/// Submodule providing `mean_curvature_flow` types, traits, and algorithms.
pub mod mean_curvature_flow;
/// Watertight parametric surface manifold mesh builders for `.stl`, `.ply`, and `.obj` export.
pub mod mesh_export;
/// Submodule providing `operators` types, traits, and algorithms.
pub mod operators;
/// Submodule providing `surface` types, traits, and algorithms.
pub mod surface;
/// Zero-allocation CSR spatial grids and symmetric cortical thickness kernels.
pub mod thickness;

pub use buckled_export::{
    BuckledParametricSurface, BuckledSurfaceSpec, build_buckled_colored_mesh, build_buckled_mesh,
    map_scalars_to_vertex_colors,
};
pub use cortical_mesh::{Surface, mean_vertex_height};
pub use cotangent_mesh::CotangentLaplacian;
pub use manifold_mesh::{
    MAX_MANIFOLD_VERTICES, ManifoldGeometry, build_open_or_klein_manifold, build_periodic_manifold,
    build_polar_manifold, cortical_shell_point_and_thickness, recompute_vertex_normals,
};
pub use mesh_export::{
    DEFAULT_WALL_THICKNESS, MAX_WALL_THICKNESS, MIN_WALL_THICKNESS, MeshExportError,
    clamp_grid_res, extrude_open_patch_wall_shell, extrude_surface_wall_shell,
    has_direct_periodic_seams, has_klein_seam_topology, has_polar_singularities,
    is_standard_tau_domain, periodic_surface_to_manifold_mesh, polar_surface_to_manifold_mesh,
    surface_to_mesh_with_domain_and_thickness,
};
pub use thickness::{
    FlatSpatialGrid, SpatialGrid, ThicknessWorkspace, cortical_thickness, cortical_thickness_batch,
    cortical_thickness_batch_into, cortical_thickness_indexed, cortical_thickness_into,
    cortical_thickness_map, cortical_thickness_map_into, cortical_thickness_mesh,
    cortical_thickness_with_grid,
};

// [cite:modular_polynomials_review]
