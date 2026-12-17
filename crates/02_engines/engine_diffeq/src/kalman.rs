//! Generic Discrete-Time Linear and Extended Kalman Filter (`EKF`).
//!
//! Dimension-agnostic state estimation for linear and nonlinear state-space systems
//! backed by `math_scalars::DenseMatrix` and `math_scalars::DenseVector` under `alloc`/`no_std`.
// [cite:engine_diffeq]

#[cfg(feature = "linalg")]
pub use crate::ekf::{FastEkf, MIN_COV_DIAG, MIN_MEASUREMENT_VARIANCE, rk4_step_with_jacobian};
use crate::error::KalmanError;
pub use crate::fast_cv::FastCvKalman;
use math_scalars::{DenseMatrix, DenseVector, RealField};

/// Defines the linear state-space dynamics model for the discrete-time Kalman Filter.
///
/// State Evolution: $\mathbf{x}_k = \mathbf{F}_k \mathbf{x}_{k-1} + \mathbf{w}_k$, Measurement: $\mathbf{z}_k = \mathbf{H}_k \mathbf{x}_k + \mathbf{v}_k$,
/// with $\mathbf{w}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}_k)$ and $\mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_k)$.
///
/// Reference: Kalman (1960), DOI: 10.1115/1.3662552; see
/// [`docs/math_specs/domain_applied.md`](../../../../docs/math_specs/domain_applied.md).
///
/// # Stability
/// Positive-semidefinite $\mathbf{Q}_k \succeq 0$ and strictly positive-definite $\mathbf{R}_k \succ 0$
/// keep the innovation covariance $\mathbf{S}_k = \mathbf{H}_k \mathbf{P}_{k|k-1} \mathbf{H}_k^\top + \mathbf{R}_k$ invertible.
///
/// # Domain of Validity
/// Finite matrices of conformable state dimension $n \ge 1$ and measurement dimension $m \ge 1$,
/// with positive time step `dt` $> 0$.
pub trait KalmanModel<T: RealField + Copy> {
    /// Returns the State Transition Matrix ($F_k$) of size $(n \times n)$.
    #[verified_engine::verified]
    fn transition_matrix(&self, dt: T) -> DenseMatrix<T>;
    /// Returns the Measurement Matrix ($H_k$) of size $(m \times n)$.
    #[verified_engine::verified]
    fn measurement_matrix(&self) -> DenseMatrix<T>;
    /// Returns the Process Noise Covariance ($Q_k$) of size $(n \times n)$.
    #[verified_engine::verified]
    fn process_noise(&self, dt: T) -> DenseMatrix<T>;
    /// Returns the Measurement Noise Covariance ($R_k$) of size $(m \times m)$.
    #[verified_engine::verified]
    fn measurement_noise(&self) -> DenseMatrix<T>;
}

/// Defines a generalized linear or nonlinear Extended Kalman Filter (`EKF`) state-space system.
///
/// Propagates nonlinear dynamics $\mathbf{x}_k = f(\mathbf{x}_{k-1}) + \mathbf{w}_k$ and observations
/// $\mathbf{z}_k = h(\mathbf{x}_k) + \mathbf{v}_k$ via first-order Jacobians
/// $\mathbf{F}_k = \left.\frac{\partial f}{\partial \mathbf{x}}\right|_{\hat{\mathbf{x}}_{k-1|k-1}}$
/// and $\mathbf{H}_k = \left.\frac{\partial h}{\partial \mathbf{x}}\right|_{\hat{\mathbf{x}}_{k|k-1}}$.
///
/// Reference: Kalman (1960), DOI: 10.1115/1.3662552 (`kalman1960new`); see
/// [`docs/math_specs/domain_applied.md`](../../../../docs/math_specs/domain_applied.md).
///
/// # Stability
/// Local EKF covariance propagation remains accurate when higher-order Hessian terms of $f$ and $h$
/// are small over the uncertainty ellipsoid $\mathbf{P}_{k|k-1}$ and step `dt`.
///
/// # Domain of Validity
/// Differentiable state transition $f: \mathbb{R}^n \to \mathbb{R}^n$ and measurement map
/// $h: \mathbb{R}^n \to \mathbb{R}^m$ with finite Jacobians and positive-definite innovation covariance.
pub trait KalmanSystem<T: RealField + Copy> {
    /// Predicts the next state $x_k$ and returns the transition Jacobian $F_k$.
    ///
    /// # Arguments
    /// * `state` - The current state estimate $\hat{x}_{k-1|k-1}$.
    /// * `dt` - The time step $\Delta t$.
    ///
    /// # Returns
    /// A tuple `(predicted_state, transition_jacobian)`.
    #[verified_engine::verified]
    fn predict_state(&self, state: &DenseVector<T>, dt: T) -> (DenseVector<T>, DenseMatrix<T>);
    /// Predicts the measurement $z_k$ and returns the measurement Jacobian $H_k$.
    ///
    /// # Arguments
    /// * `state` - The predicted state estimate $\hat{x}_{k|k-1}$.
    ///
    /// # Returns
    /// A tuple `(predicted_measurement, measurement_jacobian)`.
    #[verified_engine::verified]
    fn predict_measurement(&self, state: &DenseVector<T>) -> (DenseVector<T>, DenseMatrix<T>);
    /// Returns the Process Noise Covariance $Q_k$.
    #[verified_engine::verified]
    fn process_noise(&self, dt: T) -> DenseMatrix<T>;
    /// Returns the Measurement Noise Covariance $R_k$.
    #[verified_engine::verified]
    fn measurement_noise(&self) -> DenseMatrix<T>;
}

impl<T: RealField + Copy, M: KalmanModel<T>> KalmanSystem<T> for M {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn predict_state(&self, state: &DenseVector<T>, dt: T) -> (DenseVector<T>, DenseMatrix<T>) {
        let f = self.transition_matrix(dt);
        let x_pred = &f * state;
        (x_pred, f)
    }
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn predict_measurement(&self, state: &DenseVector<T>) -> (DenseVector<T>, DenseMatrix<T>) {
        let h = self.measurement_matrix();
        let z_pred = &h * state;
        (z_pred, h)
    }
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn process_noise(&self, dt: T) -> DenseMatrix<T> {
        KalmanModel::process_noise(self, dt)
    }
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn measurement_noise(&self) -> DenseMatrix<T> {
        KalmanModel::measurement_noise(self)
    }
}

/// Minimum-variance discrete-time linear and Extended Kalman Filter (`EKF`) estimator.
///
/// Propagates state mean $\hat{\mathbf{x}}$ and error covariance $\mathbf{P}$ via predict-update recursion:
///
/// $$\hat{\mathbf{x}}_{k|k-1} = f(\hat{\mathbf{x}}_{k-1|k-1}), \quad \mathbf{P}_{k|k-1} = \mathbf{F}_k \mathbf{P}_{k-1|k-1}\mathbf{F}_k^\top + \mathbf{Q}_k, \quad \mathbf{K}_k = \mathbf{P}_{k|k-1}\mathbf{H}_k^\top\left(\mathbf{H}_k\mathbf{P}_{k|k-1}\mathbf{H}_k^\top + \mathbf{R}_k\right)^{-1}$$
/// $$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k)\mathbf{P}_{k|k-1}(\mathbf{I} - \mathbf{K}_k \mathbf{H}_k)^\top + \mathbf{K}_k \mathbf{R}_k \mathbf{K}_k^\top$$
///
/// Reference: Kalman (1960), DOI: 10.1115/1.3662552; see
/// [`docs/math_specs/domain_applied.md`](../../../../docs/math_specs/domain_applied.md).
///
/// # Stability
/// Exact MMSE optimal for linear-Gaussian systems; propagates posterior covariance via the symmetrized
/// Bucy-Joseph quadratic form to preserve symmetry and positive-semidefiniteness under diffuse priors,
/// returns [`KalmanError::MatrixInversionError`] if $\mathbf{S}_k$ becomes singular, and requires small
/// linearization error over `dt` in EKF mode.
///
/// # Domain of Validity
/// State vector `state` $\in \mathbb{R}^n$ aligned with symmetric positive-semidefinite
/// `covariance` $\mathbf{P} \in \mathbb{R}^{n \times n}$ and invertible innovation covariance $\mathbf{S}_k \succ 0$.
#[derive(Debug, Clone)]
pub struct KalmanFilter<T: RealField + Copy, M: KalmanSystem<T>> {
    /// State vector estimate ($\hat{x}$).
    pub state: DenseVector<T>,
    /// State covariance matrix ($P$).
    pub covariance: DenseMatrix<T>,
    /// The physics/system model strategy.
    pub model: M,
    /// Time step for the filter (if fixed).
    pub dt: T,
}

/// Builder for [`KalmanFilter`].
///
/// Ensures valid initialization by enforcing dimension checks between state and covariance.
pub struct KalmanFilterBuilder<T: RealField + Copy, M: KalmanSystem<T>> {
    state: Option<DenseVector<T>>,
    covariance: Option<DenseMatrix<T>>,
    model: M,
    dt: T,
}

impl<T: RealField + Copy, M: KalmanSystem<T>> KalmanFilterBuilder<T, M> {
    #[verified_engine::verified]
    fn new(model: M, dt: T) -> Self {
        Self {
            state: None,
            covariance: None,
            model,
            dt,
        }
    }

    /// Sets the initial state vector.
    #[verified_engine::verified]
    pub fn initial_state(mut self, state: DenseVector<T>) -> Self {
        self.state = Some(state);
        self
    }

    /// Sets the initial covariance matrix.
    #[verified_engine::verified]
    pub fn initial_covariance(mut self, covariance: DenseMatrix<T>) -> Self {
        self.covariance = Some(covariance);
        self
    }

    /// Builds the [`KalmanFilter`], validating dimensions.
    ///
    /// # Errors
    /// Returns [`KalmanError::Math`] if state and covariance dimensions do not align.
    /// Returns [`KalmanError::InitializationError`] if state or covariance are missing.
    #[verified_engine::verified]
    pub fn build(self) -> Result<KalmanFilter<T, M>, KalmanError> {
        let state = self
            .state
            .ok_or(KalmanError::InitializationError("initial_state"))?;
        let covariance = self
            .covariance
            .ok_or(KalmanError::InitializationError("initial_covariance"))?;
        if state.len() != covariance.nrows() || covariance.nrows() != covariance.ncols() {
            return Err(KalmanError::Math(
                math_commons::error::MathError::DimensionMismatch {
                    expected: math_commons::math_kernel::types::Dimension(state.len()),
                    actual: math_commons::math_kernel::types::Dimension(
                        covariance.nrows().saturating_mul(covariance.ncols()),
                    ),
                },
            ));
        }
        Ok(KalmanFilter {
            state,
            covariance,
            model: self.model,
            dt: self.dt,
        })
    }
}

impl<T: RealField + Copy, M: KalmanSystem<T>> KalmanFilter<T, M> {
    /// Returns a new builder for constructing a [`KalmanFilter`].
    #[verified_engine::verified]
    pub fn builder(model: M, dt: T) -> KalmanFilterBuilder<T, M> {
        KalmanFilterBuilder::new(model, dt)
    }

    /// Performs the **Prediction Step**.
    ///
    /// Projects the current state estimate and covariance forward in time:
    /// $$ \hat{x}_{k|k-1} = f(\hat{x}_{k-1|k-1}), \quad P_{k|k-1} = F_k P_{k-1|k-1} F_k^T + Q_k $$
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn predict(&mut self) {
        if !self.dt.is_finite() || self.dt <= T::zero() {
            return;
        }
        let n = self.state.len();
        if self.covariance.nrows() != n || self.covariance.ncols() != n {
            return;
        }
        let (x_pred, f) = self.model.predict_state(&self.state, self.dt);
        let q = self.model.process_noise(self.dt);
        if x_pred.len() != n
            || f.nrows() != n
            || f.ncols() != n
            || q.nrows() != n
            || q.ncols() != n
            || !all_finite_vec(&x_pred)
            || !all_finite_mat(&f)
            || !all_finite_mat(&q)
        {
            return;
        }
        let mut next_cov = &(&f * &self.covariance) * &f.transpose() + q;
        symmetrize_in_place(&mut next_cov);
        if !all_finite_mat(&next_cov) {
            return;
        }
        self.state = x_pred;
        self.covariance = next_cov;
    }

    /// Performs the **Update Step** with a new measurement $z_k$.
    ///
    /// # Errors
    /// Returns [`KalmanError::Math`] on measurement/Jacobian/noise dimension mismatch or non-finite
    /// innovations, or [`KalmanError::MatrixInversionError`] if the innovation covariance $S_k$ is singular.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn update(&mut self, measurement: &DenseVector<T>) -> Result<(), KalmanError> {
        let n = self.state.len();
        if self.covariance.nrows() != n || self.covariance.ncols() != n {
            return Err(dim_mismatch(
                n,
                self.covariance
                    .nrows()
                    .saturating_mul(self.covariance.ncols()),
            ));
        }
        let (z_pred, h) = self.model.predict_measurement(&self.state);
        let r = self.model.measurement_noise();
        validate_update_dimensions(n, measurement, &z_pred, &h, &r)?;
        if !all_finite_vec(measurement)
            || !all_finite_vec(&z_pred)
            || !all_finite_mat(&h)
            || !all_finite_mat(&r)
        {
            return Err(non_finite_kalman_err());
        }
        let y = measurement - &z_pred;
        if !all_finite_vec(&y) {
            return Err(non_finite_kalman_err());
        }
        let h_t = h.transpose();
        let s = &(&h * &self.covariance) * &h_t + r.clone();
        if !all_finite_mat(&s) {
            return Err(KalmanError::MatrixInversionError);
        }
        let s_inv = s.try_inverse().ok_or(KalmanError::MatrixInversionError)?;
        if !all_finite_mat(&s_inv) {
            return Err(KalmanError::MatrixInversionError);
        }
        let k = &(&self.covariance * &h_t) * &s_inv;
        let next_state = &self.state + &(&k * &y);
        let i_kh = DenseMatrix::identity(n, n) - &k * &h;
        let mut next_cov =
            &(&i_kh * &self.covariance) * &i_kh.transpose() + &(&k * &r) * &k.transpose();
        symmetrize_in_place(&mut next_cov);
        if !all_finite_vec(&next_state) || !all_finite_mat(&next_cov) {
            return Err(non_finite_kalman_err());
        }
        self.state = next_state;
        self.covariance = next_cov;
        Ok(())
    }
}

#[inline]
#[verified_engine::verified]
fn dim_mismatch(expected: usize, actual: usize) -> KalmanError {
    KalmanError::Math(math_commons::error::MathError::DimensionMismatch {
        expected: math_commons::math_kernel::types::Dimension(expected),
        actual: math_commons::math_kernel::types::Dimension(actual),
    })
}

#[inline]
#[verified_engine::verified]
fn non_finite_kalman_err() -> KalmanError {
    KalmanError::Math(math_commons::error::MathError::NumericalError {
        reason: "numerical computation failure",
    })
}

#[verified_engine::verified]
fn validate_update_dimensions<T: RealField + Copy>(
    n: usize,
    measurement: &DenseVector<T>,
    z_pred: &DenseVector<T>,
    h: &DenseMatrix<T>,
    r: &DenseMatrix<T>,
) -> Result<(), KalmanError> {
    let m = z_pred.len();
    if measurement.len() != m {
        return Err(dim_mismatch(m, measurement.len()));
    }
    if m == 0 && n > 0 {
        return Err(KalmanError::MatrixInversionError);
    }
    if h.nrows() != m {
        return Err(dim_mismatch(m, h.nrows()));
    }
    if h.ncols() != n {
        return Err(dim_mismatch(n, h.ncols()));
    }
    if r.nrows() != m {
        return Err(dim_mismatch(m, r.nrows()));
    }
    if r.ncols() != m {
        return Err(dim_mismatch(m, r.ncols()));
    }
    Ok(())
}

#[verified_engine::verified]
fn all_finite_vec<T: RealField + Copy>(vec: &DenseVector<T>) -> bool {
    vec.iter().all(|v| v.is_finite())
}

#[verified_engine::verified]
fn all_finite_mat<T: RealField + Copy>(mat: &DenseMatrix<T>) -> bool {
    mat.iter().all(|v| v.is_finite())
}

#[verified_engine::verified]
fn symmetrize_in_place<T: RealField + Copy>(mat: &mut DenseMatrix<T>) {
    let n = mat.nrows();
    debug_assert_eq!(n, mat.ncols());
    let half = T::one() / (T::one() + T::one());
    for i in 0..n {
        for j in (i + 1)..n {
            let sym = (mat[(i, j)] + mat[(j, i)]) * half;
            mat[(i, j)] = sym;
            mat[(j, i)] = sym;
        }
    }
}

#[cfg(test)]
#[path = "kalman_tests.rs"]
mod tests;
