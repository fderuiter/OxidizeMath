//! Headless 3D volumetric WebGPU WGSL emitters and solid mesh composition utilities.
// [cite:isosurface_extraction]

/// Volumetric solid mesh component composition, sanitization, millimeter scaling, and radial node counting.
pub mod mesh_ops;
/// Standalone WebGPU `@compute @workgroup_size(4, 4, 4)` and `@fragment` WGSL builders.
pub mod wgsl;

#[cfg(test)]
mod tests;

pub use mesh_ops::{
    IMPLICIT_HIGH_RGB, IMPLICIT_LOW_RGB, NEG_HIGH_RGB, NEG_LOW_RGB, POS_HIGH_RGB, POS_LOW_RGB,
    VolumetricMeshError, append_colored_mesh_component, append_mesh_component,
    count_radial_nodes_1d, sanitize_mesh_point, sanitize_unit_normal, scale_volumetric_mesh_mm,
};
pub use wgsl::{
    CustomAst3DComputeSpec, ImplicitCadComputeSpec, Quantum3DComputeSpec, Turing3DComputeSpec,
    VOLUMETRIC_STUDIO_VIEWPORT_EXTENT, VolumetricClosureMode, VolumetricComputeSpec,
    VolumetricFragmentSpec, VolumetricWgslError, build_volumetric_compute_wgsl,
    build_volumetric_fragment_wgsl, emit_custom_ast_compute_wgsl, emit_implicit_cad_compute_wgsl,
    emit_quantum_3d_compute_wgsl, emit_turing_3d_compute_wgsl,
};
