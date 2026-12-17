//! Nonlinear SEIR compartmental [`KalmanSystem`](engine_diffeq::kalman::KalmanSystem) observer and analytical $4 \times 4$ ODE Jacobian.

use engine_diffeq::ekf::{
    MIN_COV_DIAG, MIN_MEASUREMENT_VARIANCE, array_to_dmat, array_to_dvec, diag_dmat,
    rk4_step_with_jacobian, scalar_obs_dvec_dmat,
};
use engine_diffeq::kalman::KalmanSystem;
use engine_linalg::{DenseMatrix, DenseVector};

/// Continuous-time SEIR vector field and analytical $4 \times 4$ Jacobian at effective transmission `beta_eff`.
///
/// # Examples
/// ```rust
/// # use domain_epidemiology::__doctest_facade as oxidizemath;
/// use oxidizemath::epidemiology::compartmental::seir_rhs_and_jac;
///
/// let (rhs, _jac) = seir_rhs_and_jac(&[990.0, 5.0, 5.0, 0.0], 1000.0, 0.4, 0.2, 0.1);
/// assert!((rhs[0] + rhs[1] + rhs[2] + rhs[3]).abs() < 1.0e-12);
/// ```
#[must_use]
#[verified_engine::verified]
pub fn seir_rhs_and_jac(
    state: &[f64; 4],
    pop_n: f64,
    beta_eff: f64,
    sigma: f64,
    gamma: f64,
) -> ([f64; 4], [[f64; 4]; 4]) {
    debug_assert!(pop_n.is_finite() && beta_eff.is_finite());
    let (s, e, inf) = (state[0], state[1], state[2]);
    let inv_n = 1.0 / pop_n.max(1.0);
    let inf_flow = beta_eff * s * inf * inv_n;
    let d_s = beta_eff * inf * inv_n;
    let d_i = beta_eff * s * inv_n;
    let rhs = [
        -inf_flow,
        inf_flow - sigma * e,
        sigma * e - gamma * inf,
        gamma * inf,
    ];
    let jac = [
        [-d_s, 0.0, -d_i, 0.0],
        [d_s, -sigma, d_i, 0.0],
        [0.0, sigma, -gamma, 0.0],
        [0.0, 0.0, gamma, 0.0],
    ];
    (rhs, jac)
}

/// Nonlinear 4D [`KalmanSystem`] observer for epidemic SEIR dynamics from scalar infectious $I(t)$ counts.
///
/// Propagates compartmental state $\mathbf{x} = [S, E, I, R]^\top$ under bilinear mass-action transmission
/// $\dot{S} = -\beta_{\text{eff}} S I / N$, $\dot{E} = \beta_{\text{eff}} S I / N - \sigma E$,
/// $\dot{I} = \sigma E - \gamma I$, $\dot{R} = \gamma I$ with scalar surveillance $h(\mathbf{x}) = I$
/// per Kermack & McKendrick (1927), *Proc. R. Soc. Lond. A* 115(772), 700-721
/// (`DOI: 10.1098/rspa.1927.0118`).
///
/// # Stability
/// Clamps population $N \ge 1$ in the transmission denominator and enforces strictly positive
/// diagonal process and measurement noise floors so covariance updates remain well-conditioned.
///
/// # Domain of Validity
/// Valid for non-negative compartment populations $S, E, I, R \ge 0$ with $N > 0$, finite rates
/// $\beta_{\text{eff}}, \sigma, \gamma \ge 0$, and step sizes $0 < \Delta t \le 1.0$.
///
/// # Examples
/// ```rust
/// # use domain_epidemiology::__doctest_facade as oxidizemath;
/// use oxidizemath::epidemiology::compartmental::SeirKalmanModel;
///
/// let model = SeirKalmanModel {
///     pop_n: 1000.0,
///     beta_eff: 0.35,
///     sigma: 0.2,
///     gamma: 0.1,
///     q_var: 0.05,
///     r_var: 4.0,
/// };
/// assert!(model.q_diag(0.1)[2] > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeirKalmanModel {
    /// Total conserved population $N$.
    pub pop_n: f64,
    /// Throttled transmission rate $\beta_{\text{eff}} = \beta_0(1 - u_t)$.
    pub beta_eff: f64,
    /// Incubation progression rate $\sigma$.
    pub sigma: f64,
    /// Recovery rate $\gamma$.
    pub gamma: f64,
    /// Process noise intensity.
    pub q_var: f64,
    /// Measurement noise variance on infectious count $I(t)$.
    pub r_var: f64,
}

impl KalmanSystem<f64> for SeirKalmanModel {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn predict_state(
        &self,
        state: &DenseVector<f64>,
        dt: f64,
    ) -> (DenseVector<f64>, DenseMatrix<f64>) {
        if state.len() < 4 {
            return (DenseVector::zeros(4), DenseMatrix::identity(4, 4));
        }
        let s = [state[0], state[1], state[2], state[3]];
        let (nx, jac) = rk4_step_with_jacobian(&s, dt, |x| {
            seir_rhs_and_jac(x, self.pop_n, self.beta_eff, self.sigma, self.gamma)
        });
        (array_to_dvec(&nx), array_to_dmat(&jac))
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn predict_measurement(
        &self,
        state: &DenseVector<f64>,
    ) -> (DenseVector<f64>, DenseMatrix<f64>) {
        let inf = state.get(2).copied().unwrap_or(0.0);
        scalar_obs_dvec_dmat::<4>(inf, 2)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn process_noise(&self, dt: f64) -> DenseMatrix<f64> {
        diag_dmat(&self.q_diag(dt))
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn measurement_noise(&self) -> DenseMatrix<f64> {
        DenseMatrix::from_element(1, 1, self.r_var.max(MIN_MEASUREMENT_VARIANCE))
    }
}

impl SeirKalmanModel {
    /// Diagonal process noise entries for `dt`.
    #[must_use]
    #[verified_engine::verified]
    pub fn q_diag(&self, dt: f64) -> [f64; 4] {
        debug_assert!(dt.is_finite());
        let scale = (self.q_var * 80.0 * dt.max(1.0e-4)).max(MIN_COV_DIAG);
        [scale * 1.5, scale * 2.0, scale, scale * 0.5]
    }
}

// [cite:graph_parameters_rust]

#[cfg(test)]
mod tests {
    use super::{SeirKalmanModel, seir_rhs_and_jac};
    use engine_diffeq::kalman::KalmanSystem;
    use engine_linalg::DenseVector;

    #[test]
    fn seir_kalman_handles_short_state_slices_safely() {
        let model = SeirKalmanModel {
            pop_n: 1000.0,
            beta_eff: 0.35,
            sigma: 0.2,
            gamma: 0.1,
            q_var: 0.05,
            r_var: 4.0,
        };
        for len in 0..4 {
            let short = DenseVector::from_element(len, 1.0);
            let (nx, jac) = model.predict_state(&short, 0.1);
            assert_eq!(nx.len(), 4);
            assert_eq!((jac.nrows(), jac.ncols()), (4, 4));
            let (z, h) = model.predict_measurement(&short);
            assert_eq!(z.len(), 1);
            assert_eq!((h.nrows(), h.ncols()), (1, 4));
        }
        assert_eq!(model.process_noise(0.1).nrows(), 4);
        assert_eq!(model.measurement_noise().nrows(), 1);
    }

    #[test]
    #[verified_engine::verified]
    fn seir_rhs_guards_zero_and_negative_population() {
        for bad_pop in [0.0, -100.0] {
            let (rhs, jac) = seir_rhs_and_jac(&[500.0, 10.0, 5.0, 0.0], bad_pop, 0.4, 0.2, 0.1);
            assert!(rhs.iter().all(|v| v.is_finite()));
            assert!(jac.iter().flatten().all(|v| v.is_finite()));
        }
    }
}
