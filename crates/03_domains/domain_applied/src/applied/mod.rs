//! # Applied Mathematics
//!
//! This module serves as a collection of mathematical models applied to specific
//! engineering, visualization, and algorithmic domains.
//!
//! ## Domains
//!
//! - **Control & Engineering**: `engineering`.
//! - **Scientific Visualization**: `isosurface`.
//! - **General Algorithms**: `algorithms`.

/// Closed-loop stabilization and UPO control primitives (`upo_control`).
pub mod engineering;

/// Algorithms for extracting surfaces from volumetric data, such as Marching Cubes.
pub mod isosurface;

/// General purpose algorithms, including Sorting and other utility structures.
pub mod algorithms;

/// Error types for applied mathematics modules.
pub use crate::error;

// [cite:clinical_trials_statistics]
