//! Numerical Integration Strategies (1D quadrature and hyperrectangle QMC/MC integration).
//!
//! Provides a common interface for scalar quadrature (`ClenshawCurtis`, `Trapezoidal` with
//! Richardson $O(h^2)$ error estimation) alongside a preallocated [`MultivariateIntegrator`]
//! over hyperrectangles $[a_1, b_1] \times \dots \times [a_d, b_d]$ backed by Joe-Kuo Sobol,
//! prime-base Halton, Latin Hypercube, or IID Monte Carlo sampling.

#[cfg(feature = "statistics")]
use crate::pure_math::statistics::monte_carlo::{
    MonteCarloError, MonteCarloWorkspace, SamplingMethod,
};
#[cfg(feature = "statistics")]
use crate::pure_math::statistics::qmc::{MAX_HALTON_DIM, MAX_SOBOL_DIM};
use math_commons::quadrature::{clenshaw_curtis_integrate, gauss_kronrod_integrate};
#[cfg(feature = "statistics")]
use oxidize_core::rng::OxidizeRng;

/// Result of an integration operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntegrationResult {
    /// The estimated value of the integral.
    pub value: f64,
    /// The estimated absolute or standard error.
    pub error: f64,
}

/// Numerical quadrature interface approximating definite integrals $I(f) = \int_a^b f(x)\,dx \approx \sum_{i=1}^n w_i f(x_i)$.
///
/// Reference: Davis & Rabinowitz (1984), *Methods of Numerical Integration*, DOI: 10.1016/C2013-0-10566-1; [`docs/math_specs/pure_math.md`](../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Positive quadrature weights $w_i > 0$ summing to $b - a$ guarantee bounded rounding amplification $\sum_i |w_i| = |b - a|$.
///
/// # Domain of Validity
/// Valid for Riemann-integrable functions $f$ on finite intervals $(a, b)$ without interior non-integrable singularities.
pub trait Integrator: Send + Sync {
    /// Integrates the function `f` over the interval `[min, max]` with a target error `eps`.
    #[verified_engine::verified]
    fn integrate<F>(&self, f: F, min: f64, max: f64, eps: f64) -> IntegrationResult
    where
        F: Fn(f64) -> f64;
}

/// Adaptive Clenshaw-Curtis Chebyshev-Lobatto quadrature integration backed by `math_commons::quadrature`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClenshawCurtis;

impl Integrator for ClenshawCurtis {
    #[verified_engine::verified]
    fn integrate<F>(&self, f: F, min: f64, max: f64, eps: f64) -> IntegrationResult
    where
        F: Fn(f64) -> f64,
    {
        let result = clenshaw_curtis_integrate(f, min, max, eps);
        IntegrationResult {
            value: result.integral,
            error: result.error_estimate,
        }
    }
}

/// Adaptive 15-point Gauss-Kronrod ($G_7, K_{15}$) quadrature integration backed by `math_commons::quadrature`.
///
/// Approximates $I(f) = \int_a^b f(x)\,dx$ via embedded 7-point Gauss-Legendre and 15-point Kronrod rules.
///
/// Reference: Piessens et al. (1983), *QUADPACK*, Springer, DOI: 10.1007/978-3-642-61786-7; [`docs/math_specs/pure_math.md`](../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Strictly positive Kronrod weights on $(-1, 1)$ guarantee $\sum_i |w_i| = |b - a|$ and zero heap allocations via bounded stack bisection.
///
/// # Domain of Validity
/// Valid for Riemann-integrable functions $f$ on finite intervals $[a, b]$.
#[derive(Debug, Clone, Copy, Default)]
pub struct GaussKronrod;

impl Integrator for GaussKronrod {
    #[verified_engine::verified]
    fn integrate<F>(&self, f: F, min: f64, max: f64, eps: f64) -> IntegrationResult
    where
        F: Fn(f64) -> f64,
    {
        let result = gauss_kronrod_integrate(f, min, max, eps);
        IntegrationResult {
            value: result.integral,
            error: result.error_estimate,
        }
    }
}

/// Trapezoidal Rule Integration with $O(h^2)$ Richardson extrapolation error estimation.
#[derive(Debug, Clone, Copy)]
pub struct Trapezoidal {
    /// Number of steps (segments) to use.
    pub steps: usize,
}

impl Trapezoidal {
    /// Creates a new Trapezoidal integrator with the specified number of steps.
    #[verified_engine::verified]
    pub fn new(steps: usize) -> Self {
        Self { steps }
    }
}

impl Default for Trapezoidal {
    #[verified_engine::verified]
    fn default() -> Self {
        Self { steps: 100 }
    }
}

impl Integrator for Trapezoidal {
    #[verified_engine::verified]
    fn integrate<F>(&self, f: F, min: f64, max: f64, _eps: f64) -> IntegrationResult
    where
        F: Fn(f64) -> f64,
    {
        if self.steps == 0 || (max - min).abs() == 0.0 {
            return IntegrationResult {
                value: 0.0,
                error: 0.0,
            };
        }

        let h = (max - min) / (self.steps as f64);
        let ends = 0.5 * (f(min) + f(max));
        if self.steps >= 2 && self.steps.is_multiple_of(2) {
            let mut even_sum = 0.0;
            let mut odd_sum = 0.0;
            for i in 1..self.steps {
                let y = f(min + (i as f64) * h);
                if i.is_multiple_of(2) {
                    even_sum += y;
                } else {
                    odd_sum += y;
                }
            }
            let fine = (ends + even_sum + odd_sum) * h;
            let coarse = (ends + even_sum) * (2.0 * h);
            return IntegrationResult {
                value: fine,
                error: (fine - coarse).abs() / 3.0,
            };
        }

        let mut interior = 0.0;
        for i in 1..self.steps {
            interior += f(min + (i as f64) * h);
        }
        let coarse = (ends + interior) * h;
        let mut mid_sum = 0.0;
        for i in 0..self.steps {
            mid_sum += f(min + ((i as f64) + 0.5) * h);
        }
        let refined = 0.5 * (coarse + h * mid_sum);
        IntegrationResult {
            value: coarse,
            error: (4.0 / 3.0) * (refined - coarse).abs(),
        }
    }
}

/// Sampling engine backing [`MultivariateIntegrator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultivariateRule {
    /// Cranley-Patterson randomized Joe-Kuo Sobol low-discrepancy integration (`1..=64` dims).
    Sobol,
    /// Scrambled + Cranley-Patterson randomized prime-base Halton integration (`1..=64` dims).
    Halton,
    /// Scrambled + Cranley-Patterson randomized base-2 Niederreiter integration (`1..=64` dims).
    Niederreiter,
    /// Stratified Latin Hypercube integration (`1..=64` dims).
    LatinHypercube,
    /// Standard IID Monte Carlo integration (`1..=64` dims).
    MonteCarlo,
}

/// Preallocated hyperrectangle integrator approximating $\int_{\prod_{j=1}^d [a_j, b_j]} f(\mathbf{x})\,d\mathbf{x} \approx \operatorname{vol}(\Omega)\frac{1}{N}\sum_{i=1}^N f(\mathbf{a} + \mathbf{u}_i \odot (\mathbf{b} - \mathbf{a}))$.
///
/// Reference: Joe & Kuo (2008), *SIAM J. Sci. Comput.* 30(5), 2635–2654, DOI: 10.1137/070709359; Cranley & Patterson (1976), DOI: 10.1137/0713071; [`docs/math_specs/pure_math.md`](../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Equal-weight sample averaging with Welford/replicate variance estimation avoids catastrophic cancellation and executes with zero post-construction heap allocations.
///
/// # Domain of Validity
/// Requires finite hyperrectangle bounds $a_j \le b_j$, positive sample count $N \ge 1$, and dimension $1 \le d \le 32$ for Sobol or $1 \le d \le 64$ for Halton, LHS, and IID Monte Carlo.
#[cfg(feature = "statistics")]
#[derive(Debug, Clone)]
pub struct MultivariateIntegrator {
    rule: MultivariateRule,
    n_samples: usize,
    seed: u64,
    scaled_buf: Vec<f64>,
    widths_buf: Vec<f64>,
    workspace: MonteCarloWorkspace,
}

#[cfg(feature = "statistics")]
impl MultivariateIntegrator {
    /// Constructs a preallocated hyperrectangle integrator with the specified [`MultivariateRule`].
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn with_rule(
        rule: MultivariateRule,
        dimension: usize,
        n_samples: usize,
    ) -> Result<Self, MonteCarloError> {
        if matches!(rule, MultivariateRule::Sobol) && (dimension == 0 || dimension > MAX_SOBOL_DIM)
        {
            return Err(MonteCarloError::InvalidDimension {
                dimension,
                max_dimension: MAX_SOBOL_DIM,
            });
        }
        if dimension == 0 || dimension > MAX_HALTON_DIM {
            return Err(MonteCarloError::InvalidDimension {
                dimension,
                max_dimension: MAX_HALTON_DIM,
            });
        }
        let workspace = MonteCarloWorkspace::new(n_samples, dimension)?;
        Ok(Self {
            rule,
            n_samples,
            seed: 0x5EED_C0DE_2026,
            scaled_buf: vec![0.0; dimension],
            widths_buf: vec![0.0; dimension],
            workspace,
        })
    }

    /// Constructs a Joe-Kuo Sobol hyperrectangle integrator (`1..=64` dimensions).
    #[verified_engine::verified]
    pub fn new_sobol(dimension: usize, n_samples: usize) -> Result<Self, MonteCarloError> {
        Self::with_rule(MultivariateRule::Sobol, dimension, n_samples)
    }

    /// Constructs a base-2 Niederreiter hyperrectangle integrator (`1..=64` dimensions).
    #[verified_engine::verified]
    pub fn new_niederreiter(dimension: usize, n_samples: usize) -> Result<Self, MonteCarloError> {
        Self::with_rule(MultivariateRule::Niederreiter, dimension, n_samples)
    }

    /// Constructs a prime-base Halton hyperrectangle integrator (`1..=64` dimensions).
    #[verified_engine::verified]
    pub fn new_halton(dimension: usize, n_samples: usize) -> Result<Self, MonteCarloError> {
        Self::with_rule(MultivariateRule::Halton, dimension, n_samples)
    }

    /// Constructs a stratified Latin Hypercube hyperrectangle integrator.
    #[verified_engine::verified]
    pub fn new_latin_hypercube(
        dimension: usize,
        n_samples: usize,
    ) -> Result<Self, MonteCarloError> {
        Self::with_rule(MultivariateRule::LatinHypercube, dimension, n_samples)
    }

    /// Constructs a standard IID Monte Carlo hyperrectangle integrator.
    #[verified_engine::verified]
    pub fn new_monte_carlo(dimension: usize, n_samples: usize) -> Result<Self, MonteCarloError> {
        Self::with_rule(MultivariateRule::MonteCarlo, dimension, n_samples)
    }

    /// Overrides the deterministic `OxidizeRng` seed used for Cranley-Patterson shifts or draws.
    #[must_use]
    #[verified_engine::verified]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Coordinate dimensionality of the integrator.
    #[inline]
    #[verified_engine::verified]
    pub fn dimension(&self) -> usize {
        self.workspace.dimension()
    }

    /// Configured sample budget per integration call.
    #[inline]
    #[verified_engine::verified]
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Integrates `f` directly over the open unit hypercube `(0, 1)^d` with zero heap allocations.
    #[verified_engine::verified]
    pub fn integrate_unit_cube<F>(&mut self, f: F) -> Result<IntegrationResult, MonteCarloError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let mut rng = OxidizeRng::new(self.seed);
        let method = match self.rule {
            MultivariateRule::Sobol => SamplingMethod::RandomizedSobol,
            MultivariateRule::Halton => SamplingMethod::RandomizedHalton,
            MultivariateRule::Niederreiter => SamplingMethod::RandomizedNiederreiter,
            MultivariateRule::LatinHypercube => SamplingMethod::LatinHypercube,
            MultivariateRule::MonteCarlo => SamplingMethod::Iid,
        };
        let est = self
            .workspace
            .estimate_with_method(method, self.n_samples, &mut rng, f)?;
        Ok(IntegrationResult {
            value: est.mean,
            error: est.standard_error,
        })
    }

    /// Integrates `f` over the hyperrectangle `[lower[0], upper[0]] x ... x [lower[d-1], upper[d-1]]`.
    #[verified_engine::verified]
    pub fn integrate<F>(
        &mut self,
        lower: &[f64],
        upper: &[f64],
        mut f: F,
    ) -> Result<IntegrationResult, MonteCarloError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let dim = self.dimension();
        if lower.len() != dim {
            return Err(MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: lower.len(),
            });
        }
        if upper.len() != dim {
            return Err(MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: upper.len(),
            });
        }

        let mut volume = 1.0;
        for j in 0..dim {
            let lo = lower[j];
            let hi = upper[j];
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(MonteCarloError::InvalidBounds {
                    dimension: j,
                    lower: lo,
                    upper: hi,
                });
            }
            let width = hi - lo;
            self.widths_buf[j] = width;
            volume *= width;
        }
        if volume == 0.0 {
            return Ok(IntegrationResult {
                value: 0.0,
                error: 0.0,
            });
        }

        let mut rng = OxidizeRng::new(self.seed);
        let method = match self.rule {
            MultivariateRule::Sobol => SamplingMethod::RandomizedSobol,
            MultivariateRule::Halton => SamplingMethod::RandomizedHalton,
            MultivariateRule::Niederreiter => SamplingMethod::RandomizedNiederreiter,
            MultivariateRule::LatinHypercube => SamplingMethod::LatinHypercube,
            MultivariateRule::MonteCarlo => SamplingMethod::Iid,
        };
        let scaled = &mut self.scaled_buf;
        let widths = &self.widths_buf;
        let est = self
            .workspace
            .estimate_with_method(method, self.n_samples, &mut rng, |u| {
                for j in 0..dim {
                    scaled[j] = lower[j] + u[j] * widths[j];
                }
                f(scaled)
            })?;
        Ok(IntegrationResult {
            value: est.mean * volume,
            error: est.standard_error * volume,
        })
    }
}

#[cfg(test)]
mod tests;

// [cite:graph_parameters_rust]
