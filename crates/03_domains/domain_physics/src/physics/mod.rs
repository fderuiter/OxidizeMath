#![doc = include_str!("README.md")]

/// Galactic rotation curves, dark-matter halo profiles, and scaling relations.
pub mod astrophysics;
pub mod chaos;
pub mod fluid_dynamics;
/// Geometric ray tracing, polarized Fresnel refraction, caustics, Fraunhofer diffraction, and optical sensing.
pub mod optics;
pub mod stat_mech;
/// Headless 3D volumetric WebGPU WGSL emitters and solid mesh composition utilities.
pub mod volumetric;

/// Error types for physics simulation modules.
pub use crate::error;

// [cite:favorite_child]
