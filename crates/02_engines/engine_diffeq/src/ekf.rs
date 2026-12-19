//! Zero-allocation `#![no_std]` stack Extended Kalman Filter (`FastEkf`) and 4th-order
//! Runge-Kutta variational tangent integrator (`rk4_step_with_jacobian`).
// [cite:engine_diffeq]

use engine_linalg::{
    add_scaled_vec_array, identity_array, identity_plus_scaled_array, mat_mul_array,
    mat_mul_transpose_right_array, sqrt_f64,
};

#[cfg(feature = "alloc")]
use crate::error::KalmanError;
#[cfg(feature = "alloc")]
use crate::kalman::{KalmanFilter, KalmanSystem};
#[cfg(feature = "alloc")]
use math_scalars::{DenseMatrix, DenseVector};

/// Minimum scalar measurement variance floor preventing singular innovation covariance when `sensor_noise == 0.0`.
pub const MIN_MEASUREMENT_VARIANCE: f64 = 1.0e-8;
/// Minimum diagonal covariance floor preventing degenerate or negative posterior variance.
pub const MIN_COV_DIAG: f64 = 1.0e-12;

/// Propagates an `N`-dimensional ODE state and its discrete 4th-order Runge-Kutta variational
/// tangent Jacobian $F_k = \partial f_{\text{RK4}} / \partial x$ on the stack with zero heap allocations.
///
/// Reference: Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Matches the 4th-order RK4 stability region $|1 + z + z^2/2 + z^3/6 + z^4/24| \le 1$ for both
/// state propagation and the coupled variational tangent equation $\dot{\Phi} = J(x)\Phi$.
///
/// # Domain of Validity
/// Finite state vector `state`, finite step size `dt`, and smooth `rhs_and_jac` returning
/// finite derivatives and $N \times N$ analytical Jacobians.
///
/// # Examples
/// ```rust
/// use engine_diffeq::rk4_step_with_jacobian;
///
/// let (next_x, jac) = rk4_step_with_jacobian(&[1.0_f64], 0.1, |x| ([-2.0 * x[0]], [[-2.0]]));
/// assert!((next_x[0] - (-0.2_f64).exp()).abs() < 1.0e-5);
/// assert!((jac[0][0] - (-0.2_f64).exp()).abs() < 1.0e-5);
/// ```
#[must_use]
#[verified_engine::verified]
pub fn rk4_step_with_jacobian<const N: usize, F>(
    state: &[f64; N],
    dt: f64,
    rhs_and_jac: F,
) -> ([f64; N], [[f64; N]; N])
where
    F: Fn(&[f64; N]) -> ([f64; N], [[f64; N]; N]),
{
    debug_assert!(dt.is_finite());
    let half = 0.5 * dt;
    let sixth = dt / 6.0;

    let (k1, a1) = rhs_and_jac(state);
    let x2 = add_scaled_vec_array(state, &k1, half);
    let phi2 = identity_plus_scaled_array(&a1, half);
    let (k2, a2) = rhs_and_jac(&x2);
    let big_k2 = mat_mul_array(&a2, &phi2);

    let x3 = add_scaled_vec_array(state, &k2, half);
    let phi3 = identity_plus_scaled_array(&big_k2, half);
    let (k3, a3) = rhs_and_jac(&x3);
    let big_k3 = mat_mul_array(&a3, &phi3);

    let x4 = add_scaled_vec_array(state, &k3, dt);
    let phi4 = identity_plus_scaled_array(&big_k3, dt);
    let (k4, a4) = rhs_and_jac(&x4);
    let big_k4 = mat_mul_array(&a4, &phi4);

    let mut next_x = *state;
    let mut jac = identity_array::<f64, N>();
    for (i, nx_slot) in next_x.iter_mut().enumerate() {
        *nx_slot += sixth * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        for (j, jac_slot) in jac[i].iter_mut().enumerate() {
            *jac_slot +=
                sixth * (a1[i][j] + 2.0 * big_k2[i][j] + 2.0 * big_k3[i][j] + big_k4[i][j]);
        }
    }
    (next_x, jac)
}

/// Zero-allocation `#![no_std]` stack Extended Kalman Filter for fixed state dimension `N`.
///
/// Propagates state mean $\hat{x}$ and symmetrized covariance $P$ with RK4 variational tangent
/// linearization and scalar unit-observation updates with diagonal variance floors.
///
/// Reference: Kalman (1960), DOI: 10.1115/1.3662552;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Symmetrizes $P$ after every predict and update step and enforces `MIN_COV_DIAG` and
/// `MIN_MEASUREMENT_VARIANCE` floors to prevent singular scalar innovation updates.
///
/// # Domain of Validity
/// Finite initial state, positive diagonal prior variances, finite step size `dt`, and
/// valid observation index `obs_idx < N`.
///
/// # Examples
/// ```rust
/// use engine_diffeq::FastEkf;
///
/// let mut ekf = FastEkf::new([0.0, 1.0], [1.0, 1.0]);
/// ekf.predict_rk4(0.1, &[1.0e-4, 1.0e-4], |x| ([x[1], -x[0]], [[0.0, 1.0], [-1.0, 0.0]]));
/// ekf.update_unit_obs(0, 0.11, 1.0e-2);
/// assert!(ekf.state[0].is_finite());
/// assert!(ekf.std_dev(0) > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastEkf<const N: usize> {
    /// Posterior state estimate $\hat{x}_{k|k}$.
    pub state: [f64; N],
    /// Posterior error covariance $P_{k|k}$.
    pub cov: [[f64; N]; N],
    /// Latest scalar measurement residual $y_k = z_k - h(\hat{x}_{k|k-1})$.
    pub last_innovation: f64,
    /// Latest scalar innovation variance $S_k = H P_{k|k-1} H^T + R$.
    pub last_innovation_var: f64,
}

impl<const N: usize> FastEkf<N> {
    /// Constructs a stack-resident [`FastEkf`] directly from initial state and diagonal covariance.
    #[must_use]
    #[verified_engine::verified]
    pub fn new(init_state: [f64; N], init_cov_diag: [f64; N]) -> Self {
        let mut ekf = Self {
            state: [0.0; N],
            cov: [[0.0; N]; N],
            last_innovation: 0.0,
            last_innovation_var: MIN_MEASUREMENT_VARIANCE,
        };
        ekf.reset_in_place(init_state, init_cov_diag);
        ekf
    }

    /// Validates dimensions via [`KalmanFilter::builder`] at startup and constructs a stack-resident mirror.
    ///
    /// # Errors
    /// Returns [`KalmanError`] if [`KalmanFilter::builder`] dimension checks fail.
    #[cfg(feature = "alloc")]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn try_from_validated_builder<M: KalmanSystem<f64>>(
        model: M,
        dt: f64,
        init_state: [f64; N],
        init_cov_diag: [f64; N],
    ) -> Result<Self, KalmanError> {
        let kf = KalmanFilter::builder(model, dt)
            .initial_state(DenseVector::from_column_slice(&init_state))
            .initial_covariance(DenseMatrix::from_diagonal(&DenseVector::from_column_slice(
                &init_cov_diag,
            )))
            .build()?;
        let mut state = [0.0; N];
        let mut cov = [[0.0; N]; N];
        for (i, (s_slot, cov_row)) in state.iter_mut().zip(cov.iter_mut()).enumerate() {
            *s_slot = kf.state[i];
            for (j, c_slot) in cov_row.iter_mut().enumerate() {
                *c_slot = kf.covariance[(i, j)];
            }
        }
        Ok(Self {
            state,
            cov,
            last_innovation: 0.0,
            last_innovation_var: MIN_MEASUREMENT_VARIANCE,
        })
    }

    /// Validates dimensions via [`KalmanFilter::builder`] at startup, falling back to [`Self::new`].
    #[cfg(feature = "alloc")]
    #[must_use]
    #[verified_engine::verified]
    pub fn from_validated_builder<M: KalmanSystem<f64>>(
        model: M,
        dt: f64,
        init_state: [f64; N],
        init_cov_diag: [f64; N],
    ) -> Self {
        Self::try_from_validated_builder(model, dt, init_state, init_cov_diag)
            .unwrap_or_else(|_| Self::new(init_state, init_cov_diag))
    }

    /// Resets state and diagonal covariance in place without heap allocations.
    #[verified_engine::verified]
    pub fn reset_in_place(&mut self, init_state: [f64; N], init_cov_diag: [f64; N]) {
        self.state = init_state;
        self.cov = [[0.0; N]; N];
        for (i, (row, &d)) in self.cov.iter_mut().zip(init_cov_diag.iter()).enumerate() {
            row[i] = d.max(MIN_COV_DIAG);
        }
        self.last_innovation = 0.0;
        self.last_innovation_var = MIN_MEASUREMENT_VARIANCE;
    }

    /// Executes EKF state and covariance prediction $P_{k|k-1} = F P_{k-1|k-1} F^T + Q$ on the stack.
    #[verified_engine::verified]
    pub fn predict_rk4<F>(&mut self, dt: f64, q_diag: &[f64; N], rhs_and_jac: F)
    where
        F: Fn(&[f64; N]) -> ([f64; N], [[f64; N]; N]),
    {
        debug_assert!(dt.is_finite());
        let (nx, f_mat) = rk4_step_with_jacobian(&self.state, dt, rhs_and_jac);
        self.state = nx;
        let fp = mat_mul_array(&f_mat, &self.cov);
        let mut next_cov = mat_mul_transpose_right_array(&fp, &f_mat);
        for (i, (row, &q)) in next_cov.iter_mut().zip(q_diag.iter()).enumerate() {
            row[i] += q.max(MIN_COV_DIAG);
        }
        symmetrize_cov(&mut next_cov, false);
        self.cov = next_cov;
    }

    /// Updates state and covariance from scalar observation $z_k = x_{\text{obs}} + v_k$ on the stack
    /// using the symmetric PSD Bucy-Joseph covariance form.
    #[verified_engine::verified]
    pub fn update_unit_obs(&mut self, obs_idx: usize, z_meas: f64, r_var: f64) {
        debug_assert!(obs_idx < N);
        if obs_idx >= N || !z_meas.is_finite() || !r_var.is_finite() {
            return;
        }
        let r_safe = r_var.max(MIN_MEASUREMENT_VARIANCE);
        let y = z_meas - self.state[obs_idx];
        let s_raw = self.cov[obs_idx][obs_idx] + r_safe;
        if !y.is_finite() || !s_raw.is_finite() {
            return;
        }
        let s = s_raw.max(MIN_COV_DIAG);
        let mut k_gain = [0.0; N];
        let mut next_state = self.state;
        for i in 0..N {
            let kg = self.cov[i][obs_idx] / s;
            let st = self.state[i] + kg * y;
            if !kg.is_finite() || !st.is_finite() {
                return;
            }
            k_gain[i] = kg;
            next_state[i] = st;
        }
        let mut next_cov = bucy_joseph_unit_cov(&self.cov, &k_gain, obs_idx, r_safe, s);
        if !all_finite_mat_array(&next_cov) {
            return;
        }
        symmetrize_cov(&mut next_cov, true);
        if !all_finite_mat_array(&next_cov) {
            return;
        }
        self.state = next_state;
        self.cov = next_cov;
        self.last_innovation = y;
        self.last_innovation_var = s;
    }

    /// Posterior `1-sigma` standard deviation $\sqrt{P_{ii}}$ for state component `idx`.
    #[must_use]
    #[verified_engine::verified]
    pub fn std_dev(&self, idx: usize) -> f64 {
        debug_assert!(idx < N);
        if idx < N {
            sqrt_f64(self.cov[idx][idx].max(0.0))
        } else {
            0.0
        }
    }
}

#[verified_engine::verified]
fn bucy_joseph_unit_cov<const N: usize>(
    cov: &[[f64; N]; N],
    k_gain: &[f64; N],
    obs_idx: usize,
    r_safe: f64,
    s: f64,
) -> [[f64; N]; N] {
    let mut i_kh = identity_array::<f64, N>();
    for (i, (row, &kg)) in i_kh.iter_mut().zip(k_gain.iter()).enumerate() {
        row[obs_idx] = if i == obs_idx { r_safe / s } else { -kg };
    }
    let i_kh_p = mat_mul_array(&i_kh, cov);
    let mut next_cov = mat_mul_transpose_right_array(&i_kh_p, &i_kh);
    for (row, &ki) in next_cov.iter_mut().zip(k_gain.iter()) {
        let r_ki = r_safe * ki;
        for (slot, &kj) in row.iter_mut().zip(k_gain.iter()) {
            *slot += r_ki * kj;
        }
    }
    next_cov
}

#[verified_engine::verified]
fn all_finite_mat_array<const N: usize>(mat: &[[f64; N]; N]) -> bool {
    for row in mat {
        for &val in row {
            if !val.is_finite() {
                return false;
            }
        }
    }
    true
}

#[verified_engine::verified]
fn symmetrize_cov<const N: usize>(cov: &mut [[f64; N]; N], clamp_diag: bool) {
    let copy = *cov;
    for (i, row) in cov.iter_mut().enumerate() {
        for (j, slot) in row.iter_mut().enumerate() {
            if i == j {
                if clamp_diag {
                    *slot = copy[i][i].max(MIN_COV_DIAG);
                }
            } else {
                *slot = 0.5 * (copy[i][j] + copy[j][i]);
            }
        }
    }
}

/// Converts a fixed-size stack array into a dynamic [`DenseVector<f64>`].
#[cfg(feature = "alloc")]
#[must_use]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn array_to_dvec<const N: usize>(arr: &[f64; N]) -> DenseVector<f64> {
    let out = DenseVector::from_column_slice(arr);
    debug_assert_eq!(out.len(), N);
    out
}

/// Converts a row-major fixed-size matrix array into a dynamic [`DenseMatrix<f64>`].
#[cfg(feature = "alloc")]
#[must_use]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn array_to_dmat<const N: usize>(mat: &[[f64; N]; N]) -> DenseMatrix<f64> {
    let out = DenseMatrix::from_fn(N, N, |r, c| mat[r][c]);
    debug_assert_eq!(out.nrows(), N);
    out
}

/// Builds an $N \times N$ diagonal [`DenseMatrix<f64>`] from a fixed-size diagonal slice.
#[cfg(feature = "alloc")]
#[must_use]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn diag_dmat<const N: usize>(diag: &[f64; N]) -> DenseMatrix<f64> {
    let out = DenseMatrix::from_diagonal(&DenseVector::from_column_slice(diag));
    debug_assert_eq!(out.nrows(), N);
    out
}

/// Builds a scalar measurement vector `[val]` and $1 \times N$ unit observation Jacobian selecting `obs_idx`.
#[cfg(feature = "alloc")]
#[must_use]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn scalar_obs_dvec_dmat<const N: usize>(
    val: f64,
    obs_idx: usize,
) -> (DenseVector<f64>, DenseMatrix<f64>) {
    debug_assert!(obs_idx < N);
    let mut h = DenseMatrix::zeros(1, N);
    if obs_idx < N {
        h[(0, obs_idx)] = 1.0;
    }
    (DenseVector::from_element(1, val), h)
}

#[cfg(test)]
#[path = "ekf_tests.rs"]
mod tests;
