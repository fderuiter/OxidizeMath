//! # Clinical Biostatistics, Pharmacokinetics & Neuroimaging
//!
//! Vertical Tier 3 domain crate hosting clinical trials statistics, compartmental
//! pharmacokinetics, composite-endpoint win-ratio analysis, and FreeSurfer cortical
//! reconstruction and GLM inference.

/// Statistical design and analysis for clinical trials (sample size, survival analysis, hypothesis testing).
pub mod clinical_trials;
/// Neuroimaging pipeline for cortical reconstruction, thickness measurement, and GLM statistics.
pub mod freesurfer;
/// Modeling of drug absorption, distribution, metabolism, and excretion (ADME).
pub mod pharmacokinetics;
/// Statistical methods for comparing composite endpoints using the Win Ratio approach.
pub mod win_ratio;

/// Error types for `domain_medicine` modules.
pub use crate::error;

// [cite:clinical_trials_statistics]
