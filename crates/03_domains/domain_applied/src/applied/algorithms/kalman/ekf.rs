//! Re-exports of zero-allocation stack Extended Kalman Filter ([`FastEkf`]) and
//! 4th-order Runge-Kutta variational tangent integrator ([`rk4_step_with_jacobian`])
//! unified in [`engine_diffeq::ekf`].
#![cfg_attr(any(), verified(opt_out = "reexport_facade"))]

pub use engine_diffeq::ekf::{
    FastEkf, MIN_COV_DIAG, MIN_MEASUREMENT_VARIANCE, rk4_step_with_jacobian,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::applied::algorithms::kalman::{LorenzKalmanModel, lorenz_rhs_and_jac};
    use verified_engine::engine::VerifiedEngine;

    #[test]
    fn fast_ekf_lorenz_runs_with_zero_allocations() {
        let _guard = crate::VERIFIED_ENGINE_TEST_LOCK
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
}
