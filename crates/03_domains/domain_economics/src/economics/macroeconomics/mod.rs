//! Macroeconomics: Blanchard-Kahn (1980) linear rational-expectations `DSGE` solver over
//! Tier 2 `engine_linalg::qz`, discrete-time Aiyagari / `HANK` stationary equilibrium solver
//! backed by `engine_opt::dp`, and state-space Kalman filtering via `engine_diffeq::kalman`.
// [cite:economics]

/// Linear rational-expectations `DSGE` solver using generalized real Schur (`QZ`) decomposition.
pub mod dsge;
/// Discrete-time Aiyagari / `HANK` heterogeneous-agent stationary equilibrium and Kalman filtering.
pub mod hank;

pub use dsge::{BlanchardKahnStatus, DsgeSolution, solve_dsge_bk};
pub use hank::{
    AiyagariConfig, DsgeKalmanModel, HankEquilibrium, filter_dsge_states,
    solve_aiyagari_equilibrium,
};
