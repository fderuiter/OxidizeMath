//! Standalone zero-dependency Rust 2024 Dormand-Prince 5(4) adaptive step templates
//! emitted alongside `rk4_step` by [`super::code_export`].

pub(super) const SCALAR_DOPRI5_RUST: &str = "\
/// Embedded Dormand-Prince 5(4) adaptive step returning `(y_5th_order, error_norm, dt_next)`.
pub fn dopri5_step(t: f64, y: f64, dt: f64, rtol: f64, atol: f64) -> (f64, f64, f64) {
    let k1 = rhs(t, y);
    let k2 = rhs(t + 0.2 * dt, y + 0.2 * dt * k1);
    let k3 = rhs(t + 0.3 * dt, y + dt * ((3.0 / 40.0) * k1 + (9.0 / 40.0) * k2));
    let k4 = rhs(t + 0.8 * dt, y + dt * ((44.0 / 45.0) * k1 - (56.0 / 15.0) * k2 + (32.0 / 9.0) * k3));
    let k5 = rhs(t + (8.0 / 9.0) * dt, y + dt * ((19372.0 / 6561.0) * k1 - (25360.0 / 2187.0) * k2 + (64448.0 / 6561.0) * k3 - (212.0 / 729.0) * k4));
    let k6 = rhs(t + dt, y + dt * ((9017.0 / 3168.0) * k1 - (355.0 / 33.0) * k2 + (46732.0 / 5247.0) * k3 + (49.0 / 176.0) * k4 - (5103.0 / 18656.0) * k5));
    let y5 = y + dt * ((35.0 / 384.0) * k1 + (500.0 / 1113.0) * k3 + (125.0 / 192.0) * k4 - (2187.0 / 6784.0) * k5 + (11.0 / 84.0) * k6);
    let k7 = rhs(t + dt, y5);
    let err_raw = dt * ((71.0 / 57600.0) * k1 - (71.0 / 16695.0) * k3 + (71.0 / 1920.0) * k4 - (17253.0 / 339200.0) * k5 + (22.0 / 525.0) * k6 - (1.0 / 40.0) * k7);
    let scale = atol + rtol * y.abs().max(y5.abs());
    let err = (err_raw / scale).abs();
    let fac = if err > 0.0 { (0.9 * err.powf(-0.2)).clamp(0.2, 5.0) } else { 5.0 };
    (y5, err, dt * fac)
}";

pub(super) const COUPLED_2D_DOPRI5_RUST: &str = "\
/// Embedded Dormand-Prince 5(4) adaptive step returning `(state_5th_order, error_norm, dt_next)`.
pub fn dopri5_step(t: f64, y: [f64; 2], dt: f64, rtol: f64, atol: f64) -> ([f64; 2], f64, f64) {
    let add = |a: [f64; 2], b: [f64; 2], s: f64| [a[0] + s * b[0], a[1] + s * b[1]];
    let k1 = rhs(t, y);
    let k2 = rhs(t + 0.2 * dt, add(y, k1, 0.2 * dt));
    let k3 = rhs(t + 0.3 * dt, add(add(y, k1, (3.0 / 40.0) * dt), k2, (9.0 / 40.0) * dt));
    let k4 = rhs(t + 0.8 * dt, add(add(add(y, k1, (44.0 / 45.0) * dt), k2, (-56.0 / 15.0) * dt), k3, (32.0 / 9.0) * dt));
    let k5 = rhs(t + (8.0 / 9.0) * dt, add(add(add(add(y, k1, (19372.0 / 6561.0) * dt), k2, (-25360.0 / 2187.0) * dt), k3, (64448.0 / 6561.0) * dt), k4, (-212.0 / 729.0) * dt));
    let k6 = rhs(t + dt, add(add(add(add(add(y, k1, (9017.0 / 3168.0) * dt), k2, (-355.0 / 33.0) * dt), k3, (46732.0 / 5247.0) * dt), k4, (49.0 / 176.0) * dt), k5, (-5103.0 / 18656.0) * dt));
    let mut y5 = [0.0; 2];
    let mut err_sq = 0.0_f64;
    for i in 0..2 {
        y5[i] = y[i] + dt * ((35.0 / 384.0) * k1[i] + (500.0 / 1113.0) * k3[i] + (125.0 / 192.0) * k4[i] - (2187.0 / 6784.0) * k5[i] + (11.0 / 84.0) * k6[i]);
    }
    let k7 = rhs(t + dt, y5);
    for i in 0..2 {
        let e = dt * ((71.0 / 57600.0) * k1[i] - (71.0 / 16695.0) * k3[i] + (71.0 / 1920.0) * k4[i] - (17253.0 / 339200.0) * k5[i] + (22.0 / 525.0) * k6[i] - (1.0 / 40.0) * k7[i]);
        let sc = atol + rtol * y[i].abs().max(y5[i].abs());
        err_sq += (e / sc) * (e / sc);
    }
    let err = (err_sq / 2.0).sqrt();
    let fac = if err > 0.0 { (0.9 * err.powf(-0.2)).clamp(0.2, 5.0) } else { 5.0 };
    (y5, err, dt * fac)
}";
