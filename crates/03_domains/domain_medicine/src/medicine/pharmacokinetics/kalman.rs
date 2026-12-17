//! Nonlinear ADME pharmacokinetic [`KalmanSystem`](engine_diffeq::kalman::KalmanSystem) observer, analytical ODE Jacobian, and unified covariance floor.

use engine_diffeq::ekf::{
    MIN_COV_DIAG, MIN_MEASUREMENT_VARIANCE, array_to_dmat, array_to_dvec, diag_dmat,
    rk4_step_with_jacobian, scalar_obs_dvec_dmat,
};
use engine_diffeq::kalman::KalmanSystem;
use engine_linalg::{DenseMatrix, DenseVector};

/// Canonical minimum diagonal process-covariance floor for ADME pharmacokinetic EKF models.
///
/// Unified with [`engine_diffeq::ekf::MIN_COV_DIAG`] (`1.0e-12`) across [`PkKalmanModel`] and
/// [`super::PkClosedLoopTwin`].
pub const PK_MIN_COV_DIAG: f64 = MIN_COV_DIAG;

/// Continuous-time nonlinear ADME pharmacokinetic vector field (`[A_g, C_p, k_e]`) and $3 \times 3$ Jacobian.
///
/// # Examples
/// ```rust
/// # use domain_medicine::__doctest_facade as oxidizemath;
/// use oxidizemath::medicine::pharmacokinetics::pk_rhs_and_jac;
///
/// let (rhs, jac) = pk_rhs_and_jac(&[100.0, 2.0, 0.25], 1.2, 20.0);
/// assert!((rhs[0] + 120.0).abs() < 1.0e-12);
/// assert!((jac[1][2] + 2.0).abs() < 1.0e-12);
/// ```
#[must_use]
#[verified_engine::verified]
pub fn pk_rhs_and_jac(state: &[f64; 3], ka: f64, volume: f64) -> ([f64; 3], [[f64; 3]; 3]) {
    debug_assert!(ka.is_finite() && volume.is_finite());
    let (ag, cp, ke) = (state[0], state[1], state[2]);
    let inv_v = 1.0 / volume.max(1.0e-3);
    let rhs = [-ka * ag, ka * inv_v * ag - ke * cp, 0.0];
    let jac = [[-ka, 0.0, 0.0], [ka * inv_v, -ke, -cp], [0.0, 0.0, 0.0]];
    (rhs, jac)
}

/// Computes diagonal process-noise entries for `[A_g, C_p, k_e]` over `dt` using [`PK_MIN_COV_DIAG`].
#[must_use]
#[verified_engine::verified]
pub fn pk_q_diag(q_var: f64, dt: f64) -> [f64; 3] {
    debug_assert!(q_var.is_finite() && dt.is_finite());
    let base = (q_var * dt.max(1.0e-4)).max(PK_MIN_COV_DIAG);
    [base * 4.0, base * 0.04, (base * 0.008).max(1.0e-6)]
}

/// Nonlinear 3D [`KalmanSystem`] observer for ADME pharmacokinetics (`[A_g, C_p, k_e]`).
///
/// Propagates gut depot $A_g$, plasma concentration $C_p$, and latent elimination rate $k_e$ via
/// $\dot{A}_g = -k_a A_g$, $\dot{C}_p = \frac{k_a}{V} A_g - k_e C_p$, $\dot{k}_e = 0$ after bolus
/// impulse $A_g^+ = A_g + F D$ with assay observation $h(\mathbf{x}) = C_p$ per Bateman (1910),
/// *Proc. Cambridge Philos. Soc.* 15, 423-427 and Jazwinski (1970, `ISBN: 978-0-12-381550-7`,
/// `docs/math_specs/`). See also `DOI: 10.1007/BF01062108` (Sheiner et al., 1979).
///
/// # Stability
/// Guards apparent volume $V \ge 10^{-3}\,\text{L}$ against division by zero and maintains positive
/// random-walk process variance on $k_e$ using [`PK_MIN_COV_DIAG`] for joint state-parameter
/// observability during elimination.
///
/// # Domain of Validity
/// Valid for finite $k_a > 0$, $V > 0$, bioavailability $F \in (0, 1]$, non-negative bolus $D \ge 0$,
/// and sampling intervals $0 < \Delta t \le 2.0\,\text{h}$.
///
/// # Examples
/// ```rust
/// # use domain_medicine::__doctest_facade as oxidizemath;
/// use oxidizemath::medicine::pharmacokinetics::PkKalmanModel;
///
/// let model = PkKalmanModel {
///     ka: 1.2,
///     volume: 20.0,
///     bioavail: 0.85,
///     dose_bolus_mg: 100.0,
///     q_var: 0.05,
///     r_var: 0.04,
/// };
/// assert!(model.q_diag(0.5)[0] > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PkKalmanModel {
    /// First-order gut absorption rate $k_a$ (`1/h`).
    pub ka: f64,
    /// Apparent volume of distribution $V$ (`L`).
    pub volume: f64,
    /// Oral bioavailability fraction $F \in (0, 1]$.
    pub bioavail: f64,
    /// Oral dose bolus administered at the start of the interval (`mg`).
    pub dose_bolus_mg: f64,
    /// Process noise scale.
    pub q_var: f64,
    /// Plasma concentration assay variance $R$.
    pub r_var: f64,
}

impl KalmanSystem<f64> for PkKalmanModel {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn predict_state(
        &self,
        state: &DenseVector<f64>,
        dt: f64,
    ) -> (DenseVector<f64>, DenseMatrix<f64>) {
        if state.len() < 3 {
            return (DenseVector::zeros(3), DenseMatrix::identity(3, 3));
        }
        let dosed = [
            state[0] + self.bioavail * self.dose_bolus_mg,
            state[1],
            state[2],
        ];
        let (nx, jac) =
            rk4_step_with_jacobian(&dosed, dt, |x| pk_rhs_and_jac(x, self.ka, self.volume));
        (array_to_dvec(&nx), array_to_dmat(&jac))
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn predict_measurement(
        &self,
        state: &DenseVector<f64>,
    ) -> (DenseVector<f64>, DenseMatrix<f64>) {
        let cp = state.get(1).copied().unwrap_or(0.0);
        scalar_obs_dvec_dmat::<3>(cp, 1)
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

impl PkKalmanModel {
    /// Diagonal process noise entries for `[A_g, C_p, k_e]` over `dt`.
    #[must_use]
    #[verified_engine::verified]
    pub fn q_diag(&self, dt: f64) -> [f64; 3] {
        pk_q_diag(self.q_var, dt)
    }
}

// [cite:pharmacokinetics]

#[cfg(test)]
mod tests {
    use super::{PkKalmanModel, pk_q_diag, pk_rhs_and_jac};
    use engine_diffeq::kalman::KalmanSystem;
    use engine_linalg::DenseVector;

    #[test]
    fn pk_kalman_handles_short_state_slices_safely() {
        let model = PkKalmanModel {
            ka: 1.2,
            volume: 20.0,
            bioavail: 0.85,
            dose_bolus_mg: 100.0,
            q_var: 0.05,
            r_var: 0.04,
        };
        for len in 0..3 {
            let short = DenseVector::from_element(len, 1.0);
            let (nx, jac) = model.predict_state(&short, 0.5);
            assert_eq!(nx.len(), 3);
            assert_eq!((jac.nrows(), jac.ncols()), (3, 3));
            let (z, h) = model.predict_measurement(&short);
            assert_eq!(z.len(), 1);
            assert_eq!((h.nrows(), h.ncols()), (1, 3));
        }
        assert_eq!(model.process_noise(0.5).nrows(), 3);
        assert_eq!(model.measurement_noise().nrows(), 1);
        assert_eq!(model.q_diag(0.5), pk_q_diag(0.05, 0.5));
    }

    #[test]
    #[verified_engine::verified]
    fn pk_rhs_guards_zero_and_negative_volumes() {
        for bad_vol in [0.0, -5.0, 1.0e-12] {
            let (rhs, jac) = pk_rhs_and_jac(&[100.0, 2.0, 0.25], 1.2, bad_vol);
            assert!(rhs.iter().all(|v| v.is_finite()));
            assert!(jac.iter().flatten().all(|v| v.is_finite()));
        }
    }
}
