//! Re-exports of zero-allocation stack Extended Kalman Filter ([`FastEkf`]) and
//! 4th-order Runge-Kutta variational tangent integrator ([`rk4_step_with_jacobian`])
//! unified in [`engine_diffeq::ekf`].

pub use engine_diffeq::ekf::{
    FastEkf, MIN_COV_DIAG, MIN_MEASUREMENT_VARIANCE, rk4_step_with_jacobian,
};
