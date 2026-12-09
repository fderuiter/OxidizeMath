// [cite:engine_prob]
//! Zero-allocation `#![no_std]` Markov Chain Monte Carlo (Random-Walk MH, leapfrog HMC,
//! iterative NUTS), mean-field ADVI, and split-$\hat{R}$ / ESS convergence diagnostics.

pub mod advi;
pub mod diagnostics;
pub mod hmc;
pub mod mh;
pub mod nuts;

pub use advi::{AdviConfig, AdviReport, advi_scratch_len, mean_field_advi_into};
pub use diagnostics::{ChainDiagnostics, effective_sample_size, split_r_hat, summarize_chains};
#[cfg(feature = "symbolic")]
pub use hmc::TapeLogDensity;
pub use hmc::{HmcConfig, HmcReport, LogDensityGrad, hmc_sample_into, hmc_scratch_len};
pub use mh::{MhConfig, MhReport, RandomWalkMh, mh_scratch_len};
pub use nuts::{NutsConfig, NutsReport, nuts_sample_into, nuts_scratch_len};
