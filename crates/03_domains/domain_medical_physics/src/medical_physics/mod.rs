#![doc = include_str!("README.md")]

/// Radiotherapy dose kernels, IMRT beamlet optimization, stereoscopic SGRT optical motion, and respiratory gating.
pub mod medical;
/// Magnetic resonance imaging Bloch spin dynamics, RF pulse excitation, and k-space reconstruction.
pub mod mri;

/// Error types for medical physics and MRI simulation modules.
pub use crate::error;
