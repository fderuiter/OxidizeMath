#![doc = include_str!("../README.md")]

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

/// Unified facade error types (`MathError`, `MathResult`, `LinalgError`, `OptError`, `DiffeqError`, `PdeError`).
///
/// # Example
///
/// ```rust
/// use oxidizemath::error::MathError;
/// use oxidizemath::prelude::PositiveFloat;
///
/// let err: MathError = PositiveFloat::new(-1.0).unwrap_err();
/// assert!(!err.to_string().is_empty());
/// ```
pub mod error;
/// Ergonomic prelude re-exporting bounded numeric primitives, diagnostics, and maturity metadata.
///
/// # Example
///
/// ```rust
/// use oxidizemath::prelude::{PositiveFloat, UnitInterval};
///
/// let dt = PositiveFloat::new(0.01).expect("positive step");
/// let prob = UnitInterval::new(0.5).expect("unit interval");
/// assert!(PositiveFloat::new(-1.0).is_err());
/// assert_eq!(dt, PositiveFloat::new(0.01).unwrap());
/// assert_eq!(prob, UnitInterval::new(0.5).unwrap());
/// ```
pub mod prelude;
/// Fallible slice-based boundary helpers wrapping `engine_linalg`, `engine_opt`, `engine_diffeq`, and `engine_pde`.
pub mod solvers;

pub use diagnostics;
pub use engine_diffeq;
pub use engine_linalg;
pub use engine_opt;
pub use engine_opt::fit;
pub use engine_pde;
pub use engine_prob;
pub use engine_spectral;
pub use engine_symbolic;
pub use math_commons::{
    ast, constants, geometry, math_kernel, poi, primitives, registry, series, stochastic, wigner,
};
pub use math_memory;
pub use math_rng;
pub use math_scalars;
pub use scientific_metadata;
pub use verified_engine;

#[cfg(feature = "actuarial")]
pub use domain_actuarial::actuarial;

#[cfg(feature = "ai")]
pub use domain_ai::ai;

#[cfg(feature = "analytics")]
pub use domain_analytics::analytics;

#[cfg(feature = "applied")]
pub mod applied {
    //! Applied mathematics, scientific computing, control plants, and compatibility re-exports.
    //!
    //! # Example
    //!
    //! ```rust
    //! # #[cfg(feature = "cs")]
    //! # {
    //! use oxidizemath::applied::algorithms::sorting::radix_sort;
    //!
    //! let result = radix_sort(&[42_u64, 7, 19, 3]);
    //! assert_eq!(result.sorted_data, vec![3, 7, 19, 42]);
    //! # }
    //! ```
    #[cfg(feature = "ai")]
    pub use ::domain_ai::ai::{grpo, lorahub};
    #[cfg(feature = "analytics")]
    pub use ::domain_analytics::analytics::favoritism;
    #[cfg(feature = "biology")]
    pub use ::domain_biology::biology::cannibalism;
    #[cfg(feature = "cs")]
    pub use ::domain_cs::cs::geometry::isosurface;
    #[cfg(feature = "economics")]
    pub use ::domain_economics::economics::game_theory;
    #[cfg(feature = "engineering")]
    pub use ::domain_engineering::engineering::battery_degradation;
    #[cfg(feature = "finance")]
    pub use ::domain_finance::finance::portfolio;
    #[cfg(feature = "medicine")]
    pub use ::domain_medicine::medicine::{
        clinical_trials, freesurfer, pharmacokinetics, win_ratio,
    };

    /// Compatibility re-exports for relocated `algorithms` (`sorting` and `kalman`).
    pub mod algorithms {
        #[cfg(feature = "cs")]
        pub use ::domain_cs::cs::algorithms::sorting;

        /// Compatibility re-exports for `engine_diffeq` Kalman filters and domain observer models.
        pub mod kalman {
            /// Re-exports of zero-allocation stack EKF (`FastEkf`) and RK4 tangent integrator.
            pub mod ekf {
                pub use ::engine_diffeq::ekf::{
                    FastEkf, MIN_COV_DIAG, MIN_MEASUREMENT_VARIANCE, rk4_step_with_jacobian,
                };
            }
            #[cfg(feature = "epidemiology")]
            pub use ::domain_epidemiology::epidemiology::compartmental::kalman::{
                SeirKalmanModel, seir_rhs_and_jac,
            };
            #[cfg(feature = "medicine")]
            pub use ::domain_medicine::medicine::pharmacokinetics::kalman::{
                PkKalmanModel, pk_rhs_and_jac,
            };
            #[cfg(feature = "physics")]
            pub use ::domain_physics::physics::chaos::kalman::{
                LorenzKalmanModel, lorenz_rhs_and_jac,
            };
            pub use ::engine_diffeq::ekf::{
                FastEkf, MIN_MEASUREMENT_VARIANCE, rk4_step_with_jacobian,
            };
            pub use ::engine_diffeq::kalman::{
                KalmanFilter, KalmanFilterBuilder, KalmanModel, KalmanSystem,
            };
            pub use ::engine_diffeq::{FastCvKalman, KalmanError, fast_cv};
        }
    }

    /// Compatibility re-exports for `AppliedError`, `GameTheoryError`, and `KalmanError`.
    pub mod error {
        pub use crate::error::{AppliedError, GameTheoryError, KalmanError};
    }

    /// Closed-loop control plants and (with `engineering`) manufacturing and embedded calculators.
    pub mod engineering {
        #[cfg(feature = "engineering")]
        pub use ::domain_engineering::engineering::cnc::*;
        #[cfg(feature = "engineering")]
        pub use ::domain_engineering::engineering::uart::*;
        #[cfg(feature = "engineering")]
        pub use ::domain_engineering::engineering::{cnc, uart};
        #[cfg(feature = "physics")]
        pub use ::domain_physics::physics::chaos::upo_control;
        #[cfg(feature = "physics")]
        pub use ::domain_physics::physics::chaos::upo_control::*;
    }
}

#[cfg(feature = "biology")]
pub use domain_biology::biology;

#[cfg(feature = "climate")]
pub use domain_climate::climate;

#[cfg(feature = "cs")]
pub use domain_cs::cs;

#[cfg(feature = "economics")]
pub use domain_economics::economics;

#[cfg(feature = "engineering")]
pub use domain_engineering::engineering;

#[cfg(feature = "epidemiology")]
pub use domain_epidemiology::epidemiology;

#[cfg(feature = "finance")]
pub use domain_finance::finance;

#[cfg(feature = "medicine")]
pub use domain_medicine::medicine;

#[cfg(feature = "or")]
pub use domain_or::or;

#[cfg(feature = "physics")]
pub mod physics {
    //! Classical, quantum, relativistic, statistical, and medical physics.
    pub use ::domain_physics::physics::{
        astrophysics, chaos, error, fluid_dynamics, high_energy, mri, nuclear, optics, quantum,
        solid_state, standard_model, stat_mech,
    };
    /// Medical physics, dosimetry, optical motion, and clinical respiratory gating.
    pub mod medical {
        pub use ::domain_physics::physics::medical::{
            GatingError, accelerator, calibration, dose, evaluation, imaging, imrt_plan,
            optical_motion, optimization, signal, thermodynamics,
        };
        /// Clinical respiratory beam gating and (with `engineering`) RF/mmWave radar solvers.
        pub mod radar_gating {
            #[cfg(feature = "engineering")]
            pub use ::domain_engineering::engineering::radar::*;
            pub use ::domain_physics::physics::medical::radar_gating::*;
        }
    }
}

#[cfg(feature = "pure_math")]
pub mod boundary_shims;
#[cfg(feature = "pure_math")]
pub use ::pure_math::math_types;
#[cfg(feature = "pure_math")]
pub use ::pure_math::pure_math::statistics::{bootstrap, monte_carlo, qmc};
#[cfg(feature = "pure_math")]
#[path = "pure_math_facade.rs"]
pub mod pure_math;
pub use ::math_scalars::{
    DenseMatrix, DenseVector, Mat2, Mat3, Mat4, Point2, Point3, Quat, Vec2, Vec3, Vec4,
};
#[cfg(feature = "nalgebra")]
pub use nalgebra;
#[cfg(feature = "pure_math")]
pub use num_complex;
pub use oxidize_core::export;
#[cfg(feature = "pure_math")]
pub use oxidize_core::{boundary, mesh, rng};
#[cfg(feature = "pure_math")]
pub use petgraph;
#[cfg(feature = "pure_math")]
pub use rand;
