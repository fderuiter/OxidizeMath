//! # Applied Mathematics
//!
//! This module serves as a collection of mathematical models applied to specific
//! engineering, visualization, game-theoretic, and algorithmic domains.
//!
//! ## Domains
//!
//! - **Control & Engineering**: `engineering`.
//! - **Scientific Visualization**: `isosurface`.
//! - **Social Science (Satire)**: `favoritism`.
//! - **Game Theory & Mechanism Design**: `game_theory`.
//! - **General Algorithms**: `algorithms`.

/// Closed-loop stabilization and UPO control primitives (`upo_control`).
pub mod engineering;

/// A satirical yet rigorously implemented model to calculate a "Favoritism Score"
/// for children based on wealth, social utility, and proximity.
pub mod favoritism;

/// Applied Game Theory, including Mean Field Games and Evolutionary Dynamics.
pub mod game_theory;

/// Algorithms for extracting surfaces from volumetric data, such as Marching Cubes.
pub mod isosurface;

/// General purpose algorithms, including Sorting and other utility structures.
pub mod algorithms;

/// Error types for applied mathematics modules.
pub use crate::error;

// [cite:clinical_trials_statistics]
