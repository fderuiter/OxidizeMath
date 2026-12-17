//! Nonlinear Lorenz [`KalmanSystem`](engine_diffeq::kalman::KalmanSystem) observer and analytical $3 \times 3$ ODE Jacobian.

use engine_diffeq::ekf::{
    MIN_COV_DIAG, MIN_MEASUREMENT_VARIANCE, array_to_dmat, array_to_dvec, diag_dmat,
    rk4_step_with_jacobian, scalar_obs_dvec_dmat,
};
use engine_diffeq::kalman::KalmanSystem;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Continuous-time Lorenz vector field and analytical $3 \times 3$ Jacobian at effective Rayleigh number `rho_eff`.
///
/// # Examples
/// ```rust
/// # use domain_physics::__doctest_facade as oxidizemath;
/// use oxidizemath::physics::chaos::lorenz_rhs_and_jac;
///
/// let (rhs, jac) = lorenz_rhs_and_jac(&[1.0, 2.0, 3.0], 10.0, 28.0, 8.0 / 3.0);
/// assert!((rhs[0] - 10.0).abs() < 1.0e-12);
/// assert!((jac[0][0] + 10.0).abs() < 1.0e-12);
/// ```
#[must_use]
#[verified_engine::verified]
pub fn lorenz_rhs_and_jac(
    state: &[f64; 3],
    sigma: f64,
    rho_eff: f64,
    beta: f64,
) -> ([f64; 3], [[f64; 3]; 3]) {
    debug_assert!(sigma.is_finite() && rho_eff.is_finite() && beta.is_finite());
    let (x, y, z) = (state[0], state[1], state[2]);
    let rhs = [sigma * (y - x), x * (rho_eff - z) - y, x * y - beta * z];
    let jac = [[-sigma, sigma, 0.0], [rho_eff - z, -1.0, -x], [y, x, -beta]];
    (rhs, jac)
}

/// Nonlinear 3D [`KalmanSystem`] observer for the Lorenz attractor from scalar $x(t)$ measurements.
///
/// Propagates state $\mathbf{x} = [x, y, z]^\top$ and discrete tangent sensitivity $\Phi_k = \partial \psi_{\Delta t}/\partial \mathbf{x}$
/// along $\dot{x} = \sigma(y - x)$, $\dot{y} = x(\rho_{\text{eff}} - z) - y$, $\dot{z} = xy - \beta z$ with scalar
/// observation $h(\mathbf{x}) = x$ per Lorenz (1963), *J. Atmos. Sci.* 20(2), 130-141
/// (`DOI: 10.1175/1520-0469(1963)020<0130:DNF>2.0.CO;2`) and Ott, Grebogi & Yorke (1990),
/// *Phys. Rev. Lett.* 64(11), 1196-1199 (`DOI: 10.1103/PhysRevLett.64.1196`).
///
/// # Stability
/// Uses fourth-order Runge-Kutta variational propagation and clamps process/measurement variances
/// above positive floors (`MIN_COV_DIAG` / `MIN_MEASUREMENT_VARIANCE`) to keep innovation and
/// Joseph-form covariances SPD.
///
/// # Domain of Validity
/// Valid for finite parameters $(\sigma, \rho_{\text{eff}}, \beta)$ and integration steps
/// $0 < \Delta t \le 0.05$ below the chaotic folding timescale.
///
/// # Examples
/// ```rust
/// # use domain_physics::__doctest_facade as oxidizemath;
/// use oxidizemath::physics::chaos::LorenzKalmanModel;
///
/// let model = LorenzKalmanModel {
///     sigma: 10.0,
///     rho_eff: 28.0,
///     beta: 8.0 / 3.0,
///     q_var: 0.02,
///     r_var: 0.5,
/// };
/// assert!(model.q_diag(0.01)[0] > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LorenzKalmanModel {
    /// Prandtl number $\sigma$.
    pub sigma: f64,
    /// Effective Rayleigh parameter $\rho_0 + \Delta\rho$.
    pub rho_eff: f64,
    /// Geometric damping parameter $\beta$.
    pub beta: f64,
    /// Process noise spectral intensity $q$.
    pub q_var: f64,
    /// Scalar measurement noise variance $R$.
    pub r_var: f64,
}

impl KalmanSystem<f64> for LorenzKalmanModel {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn predict_state(&self, state: &DVector<f64>, dt: f64) -> (DVector<f64>, DMatrix<f64>) {
        if state.len() < 3 {
            return (DVector::zeros(3), DMatrix::identity(3, 3));
        }
        let s = [state[0], state[1], state[2]];
        let (nx, jac) = rk4_step_with_jacobian(&s, dt, |x| {
            lorenz_rhs_and_jac(x, self.sigma, self.rho_eff, self.beta)
        });
        (array_to_dvec(&nx), array_to_dmat(&jac))
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn predict_measurement(&self, state: &DVector<f64>) -> (DVector<f64>, DMatrix<f64>) {
        let x = state.get(0).copied().unwrap_or(0.0);
        scalar_obs_dvec_dmat::<3>(x, 0)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn process_noise(&self, dt: f64) -> DMatrix<f64> {
        diag_dmat(&self.q_diag(dt))
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn measurement_noise(&self) -> DMatrix<f64> {
        DMatrix::from_element(1, 1, self.r_var.max(MIN_MEASUREMENT_VARIANCE))
    }
}

impl LorenzKalmanModel {
    /// Diagonal process noise entries for `dt`.
    #[must_use]
    #[verified_engine::verified]
    pub fn q_diag(&self, dt: f64) -> [f64; 3] {
        debug_assert!(dt.is_finite());
        let q = (self.q_var * dt.max(1.0e-4)).max(MIN_COV_DIAG);
        [q, q * 1.5, q * 1.5]
    }
}

// [cite:algorithms]

#[cfg(test)]
mod tests {
    use super::{LorenzKalmanModel, lorenz_rhs_and_jac};
    use engine_diffeq::ekf::FastEkf;
    use engine_diffeq::kalman::KalmanSystem;
    use engine_linalg::DenseVector as DVector;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    fn fast_ekf_lorenz_runs_with_zero_allocations() {
        let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model = LorenzKalmanModel {
            sigma: 10.0,
            rho_eff: 28.0,
            beta: 8.0 / 3.0,
            q_var: 0.02,
            r_var: 0.25,
        };
        let mut ekf = FastEkf::from_validated_builder(model, 0.01, [1.0, 1.0, 20.0], [2.0; 3]);
        let q_diag = model.q_diag(0.01);
        let (out, _) = VerifiedEngine::run_verified(|| {
            for step in 0..8 {
                ekf.predict_rk4(0.01, &q_diag, |x| {
                    lorenz_rhs_and_jac(x, 10.0, 28.0, 8.0 / 3.0)
                });
                ekf.update_unit_obs(0, 1.0 + 0.05 * f64::from(step), 0.25);
            }
            ekf.std_dev(0)
        });
        assert!(out > 0.0 && out.is_finite());
    }

    #[test]
    fn lorenz_kalman_handles_short_state_slices_safely() {
        let model = LorenzKalmanModel {
            sigma: 10.0,
            rho_eff: 28.0,
            beta: 8.0 / 3.0,
            q_var: 0.02,
            r_var: 0.25,
        };
        for len in 0..3 {
            let short = DVector::from_element(len, 1.0);
            let (nx, jac) = model.predict_state(&short, 0.01);
            assert_eq!(nx.len(), 3);
            assert_eq!((jac.nrows(), jac.ncols()), (3, 3));
            let (z, h) = model.predict_measurement(&short);
            assert_eq!(z.len(), 1);
            assert_eq!((h.nrows(), h.ncols()), (1, 3));
        }
        assert_eq!(model.process_noise(0.01).nrows(), 3);
        assert_eq!(model.measurement_noise().nrows(), 1);
    }
}
