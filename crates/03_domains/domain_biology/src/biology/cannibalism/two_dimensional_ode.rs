//! Lumped two-dimensional ordinary differential equation model for normal and cannibalistic cohorts.

// dN/dt = beta_N(N, C) * N + beta_C(N, C) * C - K(N) * N - phi(N, C) - mu_N(N, C) * N
// dC/dt = K(N) * N - mu_C(N, C) * C

use super::death_rate::sanitize_density;
use engine_diffeq::{OdeSystem as EngineOdeSystem, Rk4Stepper, ScalarWorkspace};
use engine_linalg::Vec2;
use pure_math::pure_math::analysis::ode::OdeSystem;

/// Two-compartment ordinary differential equation model for normal ($N$) and cannibalistic ($C$) cohorts.
///
/// $$
/// \frac{dN}{dt} = (\beta_N - k_N - \mu_N) N + \beta_C C - \phi, \qquad \frac{dC}{dt} = k_N N - \mu_C C
/// $$
///
/// Reference: Cushing (1991), DOI: 10.1007/BF02460617;
/// [`docs/math_specs/domain_applied.md`](../../../../../../docs/math_specs/domain_applied.md).
///
/// # Stability
/// [`CannibalismModel::step_rk4`] advances via explicit 4th-order Runge-Kutta and projects negative overshoot
/// onto the positive orthant $N, C \ge 0$ to prevent unphysical extinction oscillations when $\phi > 0$.
///
/// # Domain of Validity
/// Valid for non-negative demographic rates $\beta_N, \beta_C, k_N, \phi, \mu_N, \mu_C \ge 0$ and $N, C \ge 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CannibalismModel {
    /// Birth rate of normal individuals ($\beta_N$)
    pub beta_n: f64,
    /// Birth rate contribution from cannibalistic individuals ($\beta_C$)
    pub beta_c: f64,
    /// Rate at which normal individuals transition to cannibals ($k_N$)
    pub k_n: f64,
    /// Constant loss term for normal individuals due to cannibalism ($\phi$)
    pub phi_n_c: f64,
    /// Mortality rate of normal individuals ($\mu_N$)
    pub mu_n: f64,
    /// Mortality rate of cannibalistic individuals ($\mu_C$)
    pub mu_c: f64,
}

impl CannibalismModel {
    /// Creates a new `CannibalismModel` with the specified parameters.
    #[verified_engine::verified]
    pub fn new(beta_n: f64, beta_c: f64, k_n: f64, phi_n_c: f64, mu_n: f64, mu_c: f64) -> Self {
        Self {
            beta_n,
            beta_c,
            k_n,
            phi_n_c,
            mu_n,
            mu_c,
        }
    }

    /// Advances `(N(t), C(t))` by one 4th-order [`Rk4Stepper`] step with non-negative population clamping.
    #[verified_engine::verified]
    pub fn step_rk4(&self, t: f64, state: &Vec2<f64>, dt: f64) -> Vec2<f64> {
        let mut y = [sanitize_density(state[0]), sanitize_density(state[1])];
        if !dt.is_finite() || dt <= 0.0 || (y[0] == 0.0 && y[1] == 0.0) {
            return Vec2::new(y[0], y[1]);
        }
        let mut scratch = [0.0_f64; Rk4Stepper::scratch_len(2)];
        let mut ws = ScalarWorkspace::new(&mut scratch);
        let _ = Rk4Stepper::new().try_step(self, t, dt, &mut y, &mut ws);
        Vec2::new(sanitize_density(y[0]), sanitize_density(y[1]))
    }
}

impl EngineOdeSystem<f64> for CannibalismModel {
    fn state_dim(&self) -> usize {
        2
    }

    #[verified_engine::verified]
    fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
        let n = y[0];
        let c = y[1];
        out[0] = self.beta_n * n + self.beta_c * c - self.k_n * n - self.phi_n_c - self.mu_n * n;
        out[1] = self.k_n * n - self.mu_c * c;
    }
}

/// Implementation of the ODE System trait.
///
/// State vector components:
/// - index 0: Normal population ($N$)
/// - index 1: Cannibal population ($C$)
impl OdeSystem<Vec2<f64>> for CannibalismModel {
    #[verified_engine::verified]
    fn derivative(&self, _t: f64, state: &Vec2<f64>) -> Vec2<f64> {
        let n = state[0];
        let c = state[1];

        let dndt = self.beta_n * n + self.beta_c * c - self.k_n * n - self.phi_n_c - self.mu_n * n;
        let dcdt = self.k_n * n - self.mu_c * c;

        Vec2::new(dndt, dcdt)
    }
}
