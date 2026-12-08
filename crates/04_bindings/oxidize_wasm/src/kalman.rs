//! Zero-allocation `#[wasm_bindgen]` Kalman and Extended Kalman Filter workspace wrapping `engine_diffeq`.
// [cite:engine_diffeq]

use crate::error::WasmSdkError;
use engine_diffeq::{FastCvKalman, FastEkf};
use wasm_bindgen::prelude::*;

/// Zero-allocation 2-state Constant-Velocity Kalman Filter exposed to JavaScript/TypeScript.
///
/// # Example
///
/// ```rust
/// use oxidize_wasm::WasmKalmanWorkspace;
///
/// let mut kf = WasmKalmanWorkspace::try_new_cv(0.0, 1.0, 0.1, 1e-3, 1e-2).expect("valid CV filter");
/// kf.predict_cv();
/// kf.update_cv(0.11).expect("valid measurement");
/// assert!(kf.position().is_finite());
/// assert!(kf.velocity().is_finite());
/// ```
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct WasmKalmanWorkspace {
    cv: FastCvKalman,
    ekf2: FastEkf<2>,
}

#[wasm_bindgen]
impl WasmKalmanWorkspace {
    /// Constructs a 2-state Constant-Velocity Kalman filter and paired 2D oscillator EKF.
    #[wasm_bindgen(js_name = tryNewCv)]
    pub fn try_new_cv(
        init_pos: f64,
        init_vel: f64,
        dt: f64,
        process_noise: f64,
        meas_noise: f64,
    ) -> Result<Self, WasmSdkError> {
        if !init_pos.is_finite()
            || !init_vel.is_finite()
            || !dt.is_finite()
            || dt <= 0.0
            || !process_noise.is_finite()
            || process_noise < 0.0
            || !meas_noise.is_finite()
            || meas_noise <= 0.0
        {
            return Err(WasmSdkError::invalid_argument(
                "E_KALMAN_PARAM",
                "Kalman parameters must be finite with dt > 0, process_noise >= 0, meas_noise > 0",
                1,
                0,
            ));
        }
        let cv = FastCvKalman::new(
            [init_pos, init_vel],
            [[1.0, 0.0], [0.0, 1.0]],
            dt,
            process_noise,
            meas_noise,
        );
        let ekf2 = FastEkf::new([init_pos, init_vel], [1.0, 1.0]);
        Ok(Self { cv, ekf2 })
    }

    /// Advances the 2-state Constant-Velocity Kalman filter by one prediction step.
    #[wasm_bindgen(js_name = predictCv)]
    pub fn predict_cv(&mut self) {
        self.cv.predict();
    }

    /// Updates the 2-state Constant-Velocity Kalman filter with scalar position measurement `z`.
    #[wasm_bindgen(js_name = updateCv)]
    pub fn update_cv(&mut self, z: f64) -> Result<(), WasmSdkError> {
        if !z.is_finite() {
            return Err(WasmSdkError::invalid_argument(
                "E_KALMAN_MEAS",
                "Measurement must be finite",
                1,
                0,
            ));
        }
        self.cv.update(z);
        Ok(())
    }

    /// Advances the 2D harmonic oscillator [`FastEkf`] via RK4 variational tangent propagation.
    #[wasm_bindgen(js_name = stepEkfHarmonic)]
    pub fn step_ekf_harmonic(
        &mut self,
        omega_sq: f64,
        dt: f64,
        q_var: f64,
        z_pos: f64,
        r_var: f64,
    ) -> Result<f64, WasmSdkError> {
        if !omega_sq.is_finite()
            || !dt.is_finite()
            || dt <= 0.0
            || !q_var.is_finite()
            || !z_pos.is_finite()
            || !r_var.is_finite()
        {
            return Err(WasmSdkError::invalid_argument(
                "E_EKF_PARAM",
                "EKF step parameters must be finite with dt > 0",
                1,
                0,
            ));
        }
        self.ekf2.predict_rk4(dt, &[q_var, q_var], |x| {
            ([x[1], -omega_sq * x[0]], [[0.0, 1.0], [-omega_sq, 0.0]])
        });
        self.ekf2.update_unit_obs(0, z_pos, r_var);
        Ok(self.ekf2.state[0])
    }

    /// Current Constant-Velocity posterior position estimate.
    #[wasm_bindgen(js_name = position)]
    #[must_use]
    pub fn position(&self) -> f64 {
        self.cv.state[0]
    }

    /// Current Constant-Velocity posterior velocity estimate.
    #[wasm_bindgen(js_name = velocity)]
    #[must_use]
    pub fn velocity(&self) -> f64 {
        self.cv.state[1]
    }

    /// Current 2D EKF posterior position standard deviation.
    #[wasm_bindgen(js_name = ekfPositionStdDev)]
    #[must_use]
    pub fn ekf_position_std_dev(&self) -> f64 {
        self.ekf2.std_dev(0)
    }
}
