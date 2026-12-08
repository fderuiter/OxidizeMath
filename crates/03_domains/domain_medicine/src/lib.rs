#![doc = include_str!("../README.md")]
// [cite:clinical_trials_statistics]

/// Typed domain errors and umbrella diagnostics for `domain_medicine`.
pub mod error;
/// Clinical trials, pharmacokinetics, win ratio, and neuroimaging modules.
pub mod medicine;

/// Convenience re-exports of core `domain_medicine` modules and error types.
pub mod prelude {
    pub use crate::error::*;
    pub use crate::medicine::*;
}

/// Hidden facade re-exporting workspace modules under `oxidizemath` / `math_explorer` for doctests.
#[doc(hidden)]
pub mod __doctest_facade {
    /// Doctest error re-exports.
    pub mod error {
        pub use crate::error::{
            ClinicalTrialError, EngineeringError, MedicineError, PharmacokineticsError,
        };
        pub use ::pure_math::__doctest_facade::error::*;
    }
    /// Doctest prelude re-exports.
    pub mod prelude {
        pub use crate::error::{
            ClinicalTrialError, EngineeringError, MedicineError, PharmacokineticsError,
        };
        pub use ::pure_math::__doctest_facade::prelude::*;
    }
    /// Historical `applied` shim for doctests.
    pub mod applied {
        pub use crate::medicine::{clinical_trials, freesurfer, pharmacokinetics, win_ratio};
    }
    pub use crate::medicine;
    pub use ::pure_math::__doctest_facade::{
        ast, bootstrap, constants, diagnostics, math_kernel, math_memory, math_scalars, math_types,
        mesh, monte_carlo, nalgebra, num_complex, petgraph, poi, primitives, pure_math, qmc, rand,
        registry, rng, series, wigner,
    };
}

#[cfg(test)]
pub(crate) static VERIFIED_ENGINE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) static VERIFIED_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
