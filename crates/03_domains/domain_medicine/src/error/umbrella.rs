// [cite:clinical_trials_statistics]
//! Crate-level umbrella error for `domain_medicine`.

use super::{ClinicalTrialError, EngineeringError, PharmacokineticsError};
use math_diagnostics::define_umbrella_error;

define_umbrella_error! {
    /// Crate-level umbrella error aggregating all `domain_medicine` module errors.
    #[derive(Debug)]
    pub enum MedicineError {
        /// Clinical trials biostatistics or win-ratio error.
        ClinicalTrial(ClinicalTrialError),
        /// Pharmacokinetics compartmental or dosing solver error.
        Pharmacokinetics(PharmacokineticsError),
        /// FreeSurfer volumetric or GLM inference error.
        Engineering(EngineeringError),
        /// Pre-allocated `#![no_std]` byte-arena workspace error.
        Arena(math_memory::ArenaError),
        /// Foundational mathematical kernel error.
        Math(math_commons::error::MathError),
        /// Foundational `#![no_std]` differential-equation solver error.
        Diffeq(engine_diffeq::DiffeqError),
        /// Foundational `#![no_std]` Kalman filter error.
        Kalman(engine_diffeq::KalmanError),
        /// Foundational `#![no_std]` curve-fitting solver error.
        Fit(engine_opt::error::FitError),
        /// Foundational `#![no_std]` optimization engine error.
        Opt(engine_opt::error::OptError),
    }
    method_attrs: [#[verified_engine::verified]],
}
