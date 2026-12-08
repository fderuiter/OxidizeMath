// [cite:cs]
//! 3D computational geometry: volumetric Marching Cubes `isosurface` extraction and
//! `FlatBvh` spatial hierarchy re-exports.

/// Volumetric scalar-field Marching Cubes isosurface and watertight solid extraction.
pub mod isosurface;

pub use oxidize_core::mesh::{BvhQueryStats, FlatBvh};
