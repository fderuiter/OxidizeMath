//! Physics strategies for Mean Field Games.
//!
//! This module defines the `Hamiltonian` trait, allowing the solver to be
//! extended with different kinetic energy models (e.g., standard quadratic,
//! relativistic, or non-linear control costs).

/// Represents the Hamiltonian $H(p)$ and its derivative.
///
/// In Mean Field Games, the Hamiltonian corresponds to the Legendre transform
/// of the Lagrangian (running cost of control).
///
/// - **HJB Equation**: $\partial_t u = H(\nabla u) - \nu \Delta u - F$
/// - **Fokker-Planck Equation**: $\partial_t m + \nabla \cdot (m v) - \nu \Delta m = 0$
///   where $v = -\partial_p H(p)$.
pub trait Hamiltonian {
    /// Evaluates the Hamiltonian $H(p)$ at momentum $p$.
    #[verified_engine::verified]
    fn evaluate(&self, p: f64) -> f64;

    /// Evaluates the derivative $\partial_p H(p)$.
    ///
    /// This determines the advection velocity (drift) in the Fokker-Planck equation:
    /// $v = - \partial_p H(p)$.
    #[verified_engine::verified]
    fn derivative(&self, p: f64) -> f64;

    /// Returns the mobility coefficient $c \ge 0$ when this Hamiltonian has exact quadratic form
    /// $H(p) = \frac{1}{2} c p^2$, enabling the branchless closed-form Godunov fast path.
    ///
    /// $$
    /// H_G(D^- u, D^+ u) = \frac{c}{2} \max\!\bigl(\max(D^- u, 0)^2,\, \min(D^+ u, 0)^2\bigr)
    /// $$
    ///
    /// Reference: Achdou & Capuzzo-Dolcetta (2010), DOI: 10.1137/090758477;
    /// [`docs/math_specs/domain_applied.md`](../../../../../../../docs/math_specs/domain_applied.md).
    ///
    /// # Stability
    /// For $c \ge 0$, the closed-form formula is algebraically identical to the monotone Godunov
    /// numerical Hamiltonian and preserves CFL monotonicity without per-cell branching.
    ///
    /// # Domain of Validity
    /// Returns `Some(c)` only when $H(p) = \frac{1}{2} c p^2$ with finite $c \ge 0$; returns
    /// `None` for general convex Hamiltonians.
    #[inline]
    #[verified_engine::verified]
    fn quadratic_coeff(&self) -> Option<f64> {
        None
    }
}

/// Standard Quadratic Hamiltonian: $H(p) = \frac{p^2}{2m}$.
///
/// Corresponds to $L(\alpha) = \frac{m \alpha^2}{2}$.
///
/// Note: The struct field is named `mass` to represent the mass parameter $m$,
/// not to be confused with the population density $m(x)$.
#[derive(Debug, Clone, Copy)]
pub struct QuadraticHamiltonian {
    /// Inertial mass coefficient $m > 0$ scaling kinetic control effort $H(p) = p^2 / (2m)$.
    pub mass: f64,
}

impl Default for QuadraticHamiltonian {
    #[verified_engine::verified]
    fn default() -> Self {
        Self { mass: 1.0 }
    }
}

impl QuadraticHamiltonian {
    /// Constructs a quadratic Hamiltonian $H(p) = p^2 / (2m)$ with inertial `mass`.
    #[verified_engine::verified]
    pub fn new(mass: f64) -> Self {
        Self { mass }
    }
}

impl Hamiltonian for QuadraticHamiltonian {
    #[verified_engine::verified]
    fn evaluate(&self, p: f64) -> f64 {
        (p * p) / (2.0 * self.mass)
    }

    #[verified_engine::verified]
    fn derivative(&self, p: f64) -> f64 {
        p / self.mass
    }

    #[inline]
    #[verified_engine::verified]
    fn quadratic_coeff(&self) -> Option<f64> {
        if self.mass.is_finite() && self.mass > 0.0 {
            Some(1.0 / self.mass)
        } else {
            None
        }
    }
}
