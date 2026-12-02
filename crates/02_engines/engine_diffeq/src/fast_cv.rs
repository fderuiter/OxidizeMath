//! Zero-allocation 2-state Constant-Velocity scalar Kalman filter (`FastCvKalman`).
// [cite:engine_diffeq]

/// Stack-resident 2-state Constant-Velocity Kalman filter for real-time respiratory and kinematic tracking.
///
/// Propagates `[position, velocity]` and its $2 \times 2$ covariance matrix on stack registers
/// without dynamic heap allocations.
///
/// # Examples
/// ```rust
/// use engine_diffeq::FastCvKalman;
///
/// let mut kf = FastCvKalman::with_unit_covariance(0.0, 0.025, 3.0e-4, 2.0e-5);
/// kf.predict();
/// kf.update(0.004);
/// assert!(kf.state[0] > 0.0);
/// assert!(kf.predict_ahead(0.05).is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastCvKalman {
    /// State vector `[amplitude_m, velocity_m_s]`.
    pub state: [f64; 2],
    /// State error covariance `[[p00, p01], [p10, p11]]`.
    pub cov: [[f64; 2]; 2],
    /// Discretization interval in seconds.
    pub dt: f64,
    /// Process noise variance $Q$.
    pub process_var: f64,
    /// Measurement noise variance $R$.
    pub meas_var: f64,
}

impl FastCvKalman {
    /// Constructs a [`FastCvKalman`] from explicit initial `[position, velocity]` and $2 \times 2$ covariance.
    #[must_use]
    #[verified_engine::verified]
    pub const fn new(
        state: [f64; 2],
        cov: [[f64; 2]; 2],
        dt: f64,
        process_var: f64,
        meas_var: f64,
    ) -> Self {
        Self {
            state,
            cov,
            dt,
            process_var,
            meas_var,
        }
    }

    /// Constructs a [`FastCvKalman`] at `[initial_amplitude, 0.0]` with identity $2 \times 2$ initial covariance.
    #[must_use]
    #[verified_engine::verified]
    pub const fn with_unit_covariance(
        initial_amplitude: f64,
        dt: f64,
        process_var: f64,
        meas_var: f64,
    ) -> Self {
        Self {
            state: [initial_amplitude, 0.0],
            cov: [[1.0, 0.0], [0.0, 1.0]],
            dt,
            process_var,
            meas_var,
        }
    }

    /// Executes the exact constant-velocity predict step on stack scalars.
    #[verified_engine::verified]
    pub fn predict(&mut self) {
        let dt = self.dt;
        if !dt.is_finite() || dt <= 0.0 || !self.process_var.is_finite() || self.process_var < 0.0 {
            return;
        }
        self.state[0] += dt * self.state[1];
        let (p00, p01, p10, p11) = (
            self.cov[0][0],
            self.cov[0][1],
            self.cov[1][0],
            self.cov[1][1],
        );
        let p_off = 0.5 * (p01 + p10);
        let q = self.process_var * dt;
        let fp00 = p00 + dt * p_off;
        let fp01 = p_off + dt * p11;
        self.cov = [[fp00 + dt * fp01 + q, fp01], [fp01, p11 + q]];
    }

    /// Executes the exact scalar position measurement update (`H = [1, 0]`) on stack scalars
    /// using the closed-form $2 \times 2$ Bucy-Joseph covariance update.
    #[verified_engine::verified]
    pub fn update(&mut self, z_m: f64) {
        let (p00, p11) = (self.cov[0][0], self.cov[1][1]);
        let p_off = 0.5 * (self.cov[0][1] + self.cov[1][0]);
        let r = self.meas_var;
        let s = p00 + r;
        if !z_m.is_finite() || !r.is_finite() || r < 0.0 || !s.is_finite() || s <= 0.0 {
            return;
        }
        let inv_s = 1.0 / s;
        let y = z_m - self.state[0];
        if !inv_s.is_finite() || !y.is_finite() {
            return;
        }
        let (k0, k1) = (p00 * inv_s, p_off * inv_s);
        let next_x0 = self.state[0] + k0 * y;
        let next_x1 = self.state[1] + k1 * y;
        let a0 = 1.0 - k0;
        let ap00 = a0 * p00;
        let ap10 = p_off - k1 * p00;
        let ap11 = p11 - k1 * p_off;
        let c00 = ap00 * a0 + k0 * k0 * r;
        let off = a0 * ap10 + k0 * k1 * r;
        let c11 = ap11 - k1 * ap10 + k1 * k1 * r;
        if !(next_x0.is_finite()
            && next_x1.is_finite()
            && c00.is_finite()
            && off.is_finite()
            && c11.is_finite())
        {
            return;
        }
        self.state = [next_x0, next_x1];
        self.cov = [[c00, off], [off, c11]];
    }

    /// Extrapolates position `horizon_s` seconds ahead using constant-velocity kinematics.
    #[must_use]
    #[verified_engine::verified]
    pub fn predict_ahead(&self, horizon_s: f64) -> f64 {
        debug_assert!(horizon_s.is_finite());
        self.state[0] + self.state[1] * horizon_s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn fast_cv_kalman_tracks_linear_ramp() {
        let mut kf = FastCvKalman::with_unit_covariance(0.0, 0.025, 3.0e-4, 2.0e-5);
        for k in 1..=40 {
            let z = 0.02 * f64::from(k) * 0.025;
            kf.predict();
            kf.update(z);
        }
        let pred = kf.predict_ahead(0.05);
        let vel_err = kf.state[1] - 0.02;
        assert!((-2.0e-3..=2.0e-3).contains(&vel_err));
        assert!(pred > kf.state[0]);
    }

    #[test]
    #[verified_engine::verified]
    fn fast_cv_zero_and_invalid_dt_skip_mutation_and_scale_noise() {
        for bad_dt in [0.0, -0.025, f64::NAN, f64::INFINITY] {
            let mut kf = FastCvKalman::with_unit_covariance(1.5, bad_dt, 0.2, 1.0e-3);
            let before = kf;
            kf.predict();
            assert_eq!(kf.state[0].to_bits(), before.state[0].to_bits());
            assert_eq!(kf.cov[0][0].to_bits(), before.cov[0][0].to_bits());
            assert_eq!(kf.cov[1][1].to_bits(), before.cov[1][1].to_bits());
        }

        let mut stepped = FastCvKalman::with_unit_covariance(0.0, 0.05, 0.4, 1.0e-3);
        stepped.predict();
        let vel_var_gain = stepped.cov[1][1] - 1.0;
        assert!((vel_var_gain - 0.02).abs() < 1.0e-15);
        assert_eq!(stepped.cov[0][1].to_bits(), stepped.cov[1][0].to_bits());
    }

    #[test]
    #[verified_engine::verified]
    fn fast_cv_diffuse_prior_preserves_symmetry_spd_and_forward_response() {
        let mut kf = FastCvKalman::new(
            [0.0, 0.0],
            [[2.0e15, 1.0e15], [1.0e15, 1.0e15]],
            0.5,
            1.0e-3,
            1.0,
        );
        kf.predict();
        kf.update(10.0);
        assert_eq!(kf.cov[0][1].to_bits(), kf.cov[1][0].to_bits());
        assert!(kf.cov[0][0] > 0.0 && kf.cov[1][1] > 0.0);
        let det1 = kf.cov[0][0] * kf.cov[1][1] - kf.cov[0][1] * kf.cov[1][0];
        assert!(det1 > 0.0);

        let prev_pos = kf.state[0];
        kf.update(14.0);
        assert!(kf.state[0] > prev_pos);
        assert_eq!(kf.cov[0][1].to_bits(), kf.cov[1][0].to_bits());
        let det2 = kf.cov[0][0] * kf.cov[1][1] - kf.cov[0][1] * kf.cov[1][0];
        assert!(det2 > 0.0);

        let snap = kf;
        kf.update(f64::NAN);
        assert_eq!(kf, snap);
    }
}
