// [cite:engine_prob]
#![no_std]
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(test, feature = "std"))]
extern crate std;

/// Conjugate Bayesian models (Beta-Binomial, Gamma-Poisson, Normal-Normal,
/// Normal-Inverse-Gamma, Dirichlet-Multinomial).
///
/// # Example
///
/// ```rust
/// use engine_prob::BetaBinomial;
///
/// let prior = BetaBinomial::new(1.0, 1.0).unwrap();
/// let post = prior.update(7, 10).unwrap();
/// assert!((post.posterior_mean() - 8.0 / 12.0).abs() < 1e-12);
/// ```
pub mod conjugate;
/// Continuous univariate probability distributions (`Normal`, `StudentT`, `ChiSquared`,
/// `Beta`, `Gamma`, `Exponential`, `Uniform`, `LogNormal`, `Weibull`, `Gpd`, `Gev`).
///
/// # Example
///
/// ```rust
/// use engine_prob::{ContinuousDistribution, Normal, Quantile};
///
/// let n = Normal::standard();
/// let q = n.quantile(0.975).unwrap();
/// assert!((n.cdf(q) - 0.975).abs() < 1e-10);
/// ```
pub mod continuous;
/// Discrete probability distributions (`Bernoulli`, `Binomial`, `Poisson`, `Geometric`,
/// `NegativeBinomial`, `Categorical`, `Zip`).
///
/// # Example
///
/// ```rust
/// use engine_prob::{DiscreteDistribution, Poisson};
///
/// let p = Poisson::new(3.0).unwrap();
/// assert!((p.mean().unwrap() - 3.0).abs() < 1e-12);
/// ```
pub mod discrete;
/// Structured `#![no_std]` probability and Bayesian inference error diagnostics.
pub mod error;
/// Preallocated zero-allocation MCMC (MH, HMC, NUTS), mean-field ADVI, and diagnostics.
pub mod mcmc;
/// Exact 1D Wasserstein (`W_1`) and log-stabilized entropic Sinkhorn optimal transport.
pub mod ot;
/// Core distribution, log-density, quantile, and seeded sampling traits.
pub mod traits;

pub use conjugate::{
    BetaBinomial, CredibleInterval, DirichletMultinomial, GammaPoisson, NormalInverseGamma,
    NormalNormal, PosteriorPredictiveSummary,
};
pub use continuous::{
    Beta, ChiSquared, Exponential, Gamma, Gev, Gpd, LogNormal, Normal, StudentT, Uniform, Weibull,
};
#[cfg(feature = "alloc")]
pub use discrete::CategoricalOwned;
pub use discrete::{Bernoulli, Binomial, Categorical, Geometric, NegativeBinomial, Poisson, Zip};
pub use error::ProbError;
#[cfg(feature = "symbolic")]
pub use mcmc::TapeLogDensity;
pub use mcmc::{
    AdviConfig, AdviReport, ChainDiagnostics, HmcConfig, HmcReport, LogDensityGrad, MhConfig,
    MhReport, NutsConfig, NutsReport, RandomWalkMh, advi_scratch_len, effective_sample_size,
    hmc_sample_into, hmc_scratch_len, mean_field_advi_into, mh_scratch_len, nuts_sample_into,
    nuts_scratch_len, split_r_hat, summarize_chains,
};
pub use ot::{
    SinkhornConfig, SinkhornResult, sinkhorn_ot_into, sinkhorn_scratch_len,
    wasserstein_1d_f32_inplace, wasserstein_1d_into, wasserstein_1d_sorted,
};
pub use traits::{
    ContinuousDistribution, DiscreteDistribution, LogDensity, Quantile, SeededSampler,
};

#[cfg(test)]
mod invariant_tests;
