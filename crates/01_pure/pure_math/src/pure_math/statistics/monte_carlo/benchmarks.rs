//! Standard Monte Carlo, control-variate, and self-normalized importance sampling (SNIS)
//! benchmark kernels with closed-form reference expectations.
// [cite:clinical_trials_statistics]

use super::stats::{normal_cdf_fast, normal_inv_cdf_fast};

/// Canonical Monte Carlo integration benchmarks with exact analytical expectations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonteCarloBenchmarkKind {
    /// 3D smooth separable exponential integrand $f(u) = \exp(u_1 + u_2 + u_3)$ on $[0, 1]^3$.
    SmoothSeparable3D,
    /// 4D discounted geometric-average Black-Scholes basket call option ($S_0 = K = 100, r = 0.05, \sigma = 0.30$).
    DiscountedBasketCall4D,
    /// 1D heavy-tailed log-normal wealth return $\exp(\sigma Z - \frac{1}{2}\sigma^2)$ with $\sigma = 1.15$.
    SkewedWealthReturn,
}

impl MonteCarloBenchmarkKind {
    /// Closed-form analytical expectation $\mathbb{E}[f(U)]$ for RMSE convergence diagnostics.
    ///
    /// ## Mathematical Formulation
    /// - `SmoothSeparable3D`: $(e - 1)^3$.
    /// - `SkewedWealthReturn`: $\mathbb{E}[\exp(\sigma Z - \frac{1}{2}\sigma^2)] = 1$.
    /// - `DiscountedBasketCall4D`: Black-Scholes geometric-basket call price with effective
    ///   volatility $\sigma_g = \sigma / 2$ and forward $F_g = S_0 \exp(r - \frac{1}{2}\sigma^2 + \frac{1}{2}\sigma_g^2)$.
    ///
    /// ## Complexity
    /// - **Time**: $\mathcal{O}(1)$ elementary operations.
    /// - **Space**: $\mathcal{O}(1)$ stack memory.
    ///
    /// ## Error Bounds & Conditioning
    /// Exact to double precision for `SmoothSeparable3D` and `SkewedWealthReturn`, and within
    /// `normal_cdf_fast` accuracy ($\approx 1.5 \times 10^{-7}$) for `DiscountedBasketCall4D`.
    #[must_use]
    #[verified_engine::verified]
    pub fn exact_value(self) -> f64 {
        match self {
            Self::SmoothSeparable3D => (std::f64::consts::E - 1.0).powi(3),
            Self::SkewedWealthReturn => 1.0,
            Self::DiscountedBasketCall4D => {
                let (s0, strike, rate, sigma) = (100.0_f64, 100.0_f64, 0.05_f64, 0.30_f64);
                let sigma_g = 0.5 * sigma;
                let fwd_g = s0 * (rate - 0.5 * sigma * sigma + 0.5 * sigma_g * sigma_g).exp();
                let d1 = ((fwd_g / strike).ln() + 0.5 * sigma_g * sigma_g) / sigma_g;
                let d2 = d1 - sigma_g;
                (-rate).exp() * (fwd_g * normal_cdf_fast(d1) - strike * normal_cdf_fast(d2))
            }
        }
    }

    /// Known analytical mean $\mu_g = \mathbb{E}[g(U)]$ of the paired control variate.
    #[must_use]
    #[verified_engine::verified]
    pub const fn control_mean(self) -> f64 {
        match self {
            Self::SmoothSeparable3D => 1.5,
            Self::DiscountedBasketCall4D | Self::SkewedWealthReturn => 0.0,
        }
    }
}

/// Evaluates the IID integrand $f(u)$ for `bench` on a uniform sample slice `u` in $[0, 1]^d$.
#[must_use]
#[verified_engine::verified]
pub fn evaluate_benchmark_iid(bench: MonteCarloBenchmarkKind, u: &[f64]) -> f64 {
    match bench {
        MonteCarloBenchmarkKind::SmoothSeparable3D => u.iter().take(3).map(|&x| x.exp()).product(),
        MonteCarloBenchmarkKind::SkewedWealthReturn => {
            let z = normal_inv_cdf_fast(u[0].clamp(1e-12, 1.0 - 1e-12));
            let sigma = 1.15;
            (sigma * z - 0.5 * sigma * sigma).exp()
        }
        MonteCarloBenchmarkKind::DiscountedBasketCall4D => {
            let (s0, strike, rate, sigma) = (100.0_f64, 100.0_f64, 0.05_f64, 0.30_f64);
            let drift = rate - 0.5 * sigma * sigma;
            let mut sum_z = 0.0;
            for &uj in u.iter().take(4) {
                sum_z += normal_inv_cdf_fast(uj.clamp(1e-12, 1.0 - 1e-12));
            }
            let geo_spot = s0 * (drift + 0.25 * sigma * sum_z).exp();
            (-rate).exp() * (geo_spot - strike).max(0.0)
        }
    }
}

/// Evaluates the paired `(f(u), g(u))` integrand and zero/known-mean control variate for `bench`.
#[must_use]
#[verified_engine::verified]
pub fn evaluate_benchmark_control(bench: MonteCarloBenchmarkKind, u: &[f64]) -> (f64, f64) {
    let fx = evaluate_benchmark_iid(bench, u);
    let gx = match bench {
        MonteCarloBenchmarkKind::SmoothSeparable3D => u.iter().take(3).sum(),
        MonteCarloBenchmarkKind::SkewedWealthReturn => {
            normal_inv_cdf_fast(u[0].clamp(1e-12, 1.0 - 1e-12))
        }
        MonteCarloBenchmarkKind::DiscountedBasketCall4D => {
            0.25 * u
                .iter()
                .take(4)
                .map(|&uj| normal_inv_cdf_fast(uj.clamp(1e-12, 1.0 - 1e-12)))
                .sum::<f64>()
        }
    };
    (fx, gx)
}

/// Evaluates the exponentially/Gaussian tilted self-normalized importance sampling (SNIS)
/// pair `(f(x), w(x))` with tilt parameter `tilt` on uniform draw `u`.
///
/// ## Mathematical Formulation
/// Maps uniform draws $u \in (0, 1)^d$ through an exponentially tilted or mean-shifted proposal
/// $q_\theta$ and returns $(f(x), p(x) / q_\theta(x))$ up to a normalizing constant.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(d)$ with $d \le 4$.
/// - **Space**: $\mathcal{O}(1)$ stack memory (zero heap allocations).
///
/// ## Error Bounds & Conditioning
/// Uniform inputs are clamped to $[10^{-12}, 1 - 10^{-12}]$ prior to inverse-CDF mapping to
/// prevent infinite tail samples.
#[must_use]
#[verified_engine::verified]
pub fn evaluate_benchmark_snis(bench: MonteCarloBenchmarkKind, u: &[f64], tilt: f64) -> (f64, f64) {
    match bench {
        MonteCarloBenchmarkKind::SmoothSeparable3D => {
            if tilt.abs() < 1e-6 {
                return (evaluate_benchmark_iid(bench, u), 1.0);
            }
            let exp_m1 = tilt.exp() - 1.0;
            let mut sum_x = 0.0;
            for &uj in u.iter().take(3) {
                sum_x += (1.0 + uj * exp_m1).ln() / tilt;
            }
            let unnorm_weight = (-tilt * sum_x).exp();
            (sum_x.exp(), unnorm_weight)
        }
        MonteCarloBenchmarkKind::SkewedWealthReturn => {
            let z_prop = normal_inv_cdf_fast(u[0].clamp(1e-12, 1.0 - 1e-12)) + tilt;
            let sigma = 1.15;
            let fx = (sigma * z_prop - 0.5 * sigma * sigma).exp();
            let weight = (-tilt * z_prop + 0.5 * tilt * tilt).exp();
            (fx, weight)
        }
        MonteCarloBenchmarkKind::DiscountedBasketCall4D => {
            let (s0, strike, rate, sigma) = (100.0_f64, 100.0_f64, 0.05_f64, 0.30_f64);
            let drift = rate - 0.5 * sigma * sigma;
            let shift = 0.5 * tilt;
            let mut sum_z = 0.0;
            let mut log_w = 0.0;
            for &uj in u.iter().take(4) {
                let zj = normal_inv_cdf_fast(uj.clamp(1e-12, 1.0 - 1e-12)) + shift;
                sum_z += zj;
                log_w += -shift * zj + 0.5 * shift * shift;
            }
            let geo_spot = s0 * (drift + 0.25 * sigma * sum_z).exp();
            let fx = (-rate).exp() * (geo_spot - strike).max(0.0);
            (fx, log_w.exp())
        }
    }
}
