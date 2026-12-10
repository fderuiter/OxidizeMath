// [cite:engine_prob]
//! Discrete `#![no_std]` probability distributions over non-negative integers.

pub mod bernoulli_binomial;
pub mod categorical;
pub mod poisson_nb;

pub use bernoulli_binomial::{Bernoulli, Binomial, Geometric};
pub use categorical::Categorical;
#[cfg(feature = "alloc")]
pub use categorical::CategoricalOwned;
pub use poisson_nb::{NegativeBinomial, Poisson, Zip};

/// Log binomial coefficient $\ln \binom{n}{k} = \ln\Gamma(n+1) - \ln\Gamma(k+1) - \ln\Gamma(n-k+1)$.
pub(crate) fn ln_choose(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    if k == 0 || k == n {
        return 0.0;
    }
    let nf = n as f64;
    let kf = k as f64;
    math_commons::special_functions::ln_gamma(nf + 1.0)
        - math_commons::special_functions::ln_gamma(kf + 1.0)
        - math_commons::special_functions::ln_gamma(nf - kf + 1.0)
}
