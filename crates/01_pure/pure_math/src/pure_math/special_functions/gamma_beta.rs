//! Gamma, Beta, error function (`erfc`/`erfc_inv`), and regularized incomplete Gamma/Beta
//! special functions delegating to `#![no_std]` [`math_commons::special_functions`].
// [cite:attention_is_all_you_need_rust]

/// Natural logarithm of the Gamma function $\ln\Gamma(x)$ for $x > 0$ via the Lanczos approximation.
#[must_use]
#[verified_engine::verified]
pub fn ln_gamma(x: f64) -> f64 {
    math_commons::special_functions::ln_gamma(x)
}

/// Gamma Function $\Gamma(x) = \int_0^\infty t^{x-1} e^{-t} dt$.
#[must_use]
#[verified_engine::verified]
pub fn gamma_function(x: f64) -> f64 {
    math_commons::special_functions::gamma_function(x)
}

/// Natural logarithm of the Beta function $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a + b)$.
#[must_use]
#[verified_engine::verified]
pub fn ln_beta(a: f64, b: f64) -> f64 {
    math_commons::special_functions::ln_beta(a, b)
}

/// Beta Function $B(m, n) = \int_0^1 t^{m-1} (1-t)^{n-1} dt$.
#[must_use]
#[verified_engine::verified]
pub fn beta_function(m: f64, n: f64) -> f64 {
    math_commons::special_functions::beta_function(m, n)
}

/// Computes factorial using Gamma function: $n! = \Gamma(n + 1)$.
#[must_use]
#[verified_engine::verified]
pub fn factorial(n: u64) -> f64 {
    math_commons::special_functions::factorial(n)
}

/// Complementary error function $\operatorname{erfc}(x) = \frac{2}{\sqrt{\pi}} \int_x^\infty e^{-t^2} dt$.
#[must_use]
#[verified_engine::verified]
pub fn erfc(x: f64) -> f64 {
    math_commons::special_functions::erfc(x)
}

/// Inverse complementary error function $\operatorname{erfc}^{-1}(y)$ for $y \in [0, 2]$.
#[must_use]
#[verified_engine::verified]
pub fn erfc_inv(y: f64) -> f64 {
    math_commons::special_functions::erfc_inv(y)
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t} dt$.
#[must_use]
#[verified_engine::verified]
pub fn reg_lower_incomplete_gamma(a: f64, x: f64) -> f64 {
    math_commons::special_functions::reg_lower_incomplete_gamma(a, x)
}

/// Regularized incomplete Beta function $I_x(a, b) = \frac{1}{B(a, b)} \int_0^x t^{a-1}(1-t)^{b-1} dt$.
#[must_use]
#[verified_engine::verified]
pub fn reg_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    math_commons::special_functions::reg_incomplete_beta(a, b, x)
}
