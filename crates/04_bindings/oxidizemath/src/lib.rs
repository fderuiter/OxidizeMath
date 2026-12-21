#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(test, feature = "std"))]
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

#[cfg(feature = "std")]
pub use diagnostics;
pub use engine_diffeq;
pub use engine_graph;
pub use engine_linalg;
pub use engine_opt;
pub use engine_opt::fit;
pub use engine_pde;
pub use engine_prob;
pub use engine_spectral;
pub use engine_symbolic;
pub use math_commons;
#[cfg(feature = "alloc")]
pub use math_commons::ast;
pub use math_commons::{
    constants, geometry, math_kernel, poi, primitives, registry, series, stochastic, wigner,
};
pub use math_diagnostics;
pub use math_memory;
pub use math_rng;
pub use math_rng as rng;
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
                pub use ::engine_diffeq::ekf::*;
            }
            #[cfg(feature = "epidemiology")]
            pub use ::domain_epidemiology::epidemiology::compartmental::kalman::*;
            #[cfg(feature = "medicine")]
            pub use ::domain_medicine::medicine::pharmacokinetics::kalman::*;
            #[cfg(feature = "physics")]
            pub use ::domain_physics::physics::chaos::kalman::*;
            pub use ::engine_diffeq::ekf::*;
            pub use ::engine_diffeq::kalman::*;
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

#[cfg(any(feature = "physics", feature = "quantum", feature = "medical_physics"))]
pub mod physics {
    //! Classical, quantum, relativistic, statistical, and medical physics.
    #[cfg(feature = "medical_physics")]
    pub use ::domain_medical_physics::medical_physics::*;
    #[cfg(feature = "physics")]
    pub use ::domain_physics::physics::*;
    #[cfg(feature = "quantum")]
    pub use ::domain_quantum::quantum::*;

    /// Physics domain error types aggregated from `domain_physics`, `domain_quantum`, and `domain_medical_physics`.
    pub mod error {
        #[cfg(feature = "medical_physics")]
        pub use ::domain_medical_physics::error::*;
        #[cfg(feature = "physics")]
        pub use ::domain_physics::error::*;
        #[cfg(feature = "quantum")]
        pub use ::domain_quantum::error::*;
    }

    /// Astrophysical scaling, rotation curves, lensing, and Paczyński-Wiita relativistic orbits.
    #[cfg(feature = "physics")]
    pub mod astrophysics {
        pub use ::domain_physics::physics::astrophysics::*;

        /// Relativistic Doppler beaming weight using a `SchwarzschildBlackHole`.
        #[cfg(feature = "quantum")]
        #[::verified_engine::verified]
        pub fn compute_splat_beaming_weight(
            bh: &::domain_quantum::quantum::high_energy::general_relativity::SchwarzschildBlackHole,
            world_pos: [f64; 3],
            cam_forward: [f64; 3],
            peak_orbital_beta: f64,
            magnetic_u_b: f64,
        ) -> f64 {
            let _ = bh;
            ::domain_physics::physics::astrophysics::compute_splat_beaming_weight_rs(
                world_pos,
                cam_forward,
                peak_orbital_beta,
                magnetic_u_b,
            )
        }

        /// Weak-field Schwarzschild deflection angle $\hat{\alpha} = 2 R_s / b$ using a `SchwarzschildBlackHole`.
        #[cfg(feature = "quantum")]
        #[::verified_engine::verified]
        pub fn schwarzschild_deflection_angle(
            bh: &::domain_quantum::quantum::high_energy::general_relativity::SchwarzschildBlackHole,
            impact_parameter_m: f64,
        ) -> Result<f64, ::domain_quantum::error::HighEnergyError> {
            ::domain_physics::physics::astrophysics::schwarzschild_deflection_angle_rs(
                bh.schwarzschild_radius()?,
                impact_parameter_m,
            )
            .map_err(::domain_quantum::error::HighEnergyError::Math)
        }

        /// Dual-image Schwarzschild thin-lens solution using a `SchwarzschildBlackHole`.
        #[cfg(feature = "quantum")]
        #[::verified_engine::verified]
        pub fn schwarzschild_thin_lens_images(
            bh: &::domain_quantum::quantum::high_energy::general_relativity::SchwarzschildBlackHole,
            source_beta: ::engine_linalg::Vec2<f64>,
            theta_e: f64,
            r_s_visual: f64,
        ) -> Result<
            ::domain_physics::physics::astrophysics::SchwarzschildDualImages,
            ::domain_quantum::error::HighEnergyError,
        > {
            let _ = bh;
            Ok(
                ::domain_physics::physics::astrophysics::schwarzschild_thin_lens_images_rs(
                    source_beta,
                    theta_e,
                    r_s_visual,
                ),
            )
        }

        /// Cross-checks exact radial Christoffel connection against Paczyński-Wiita using a `SchwarzschildBlackHole`.
        #[cfg(feature = "quantum")]
        #[::verified_engine::verified]
        pub fn validate_christoffel_radial_connection(
            bh: &::domain_quantum::quantum::high_energy::general_relativity::SchwarzschildBlackHole,
            r_over_rs: f64,
        ) -> Result<(f64, f64), ::domain_quantum::error::HighEnergyError> {
            ::domain_physics::physics::astrophysics::validate_christoffel_radial_connection_rs(
                bh.schwarzschild_radius()?,
                r_over_rs,
            )
            .map_err(::domain_quantum::error::HighEnergyError::Math)
        }

        /// Evaluates relativistic Doppler beaming and synchrotron power using a `SchwarzschildBlackHole`.
        #[cfg(feature = "quantum")]
        #[::verified_engine::verified]
        pub fn evaluate_relativistic_beaming(
            bh: &::domain_quantum::quantum::high_energy::general_relativity::SchwarzschildBlackHole,
            r_over_rs: f64,
            speed_m_s: f64,
            cos_theta: f64,
            mag_u_b: f64,
        ) -> Result<
            ::domain_physics::physics::astrophysics::RelativisticBeamingSample,
            ::domain_quantum::error::HighEnergyError,
        > {
            let _ = bh;
            Ok(
                ::domain_physics::physics::astrophysics::evaluate_relativistic_beaming_rs(
                    r_over_rs, speed_m_s, cos_theta, mag_u_b,
                ),
            )
        }
    }

    /// Medical physics, dosimetry, optical motion, and clinical respiratory gating.
    #[cfg(feature = "medical_physics")]
    pub mod medical {
        pub use ::domain_medical_physics::medical_physics::medical::*;
        /// Clinical respiratory beam gating and (with `engineering`) RF/mmWave radar solvers.
        pub mod radar_gating {
            #[cfg(feature = "engineering")]
            pub use ::domain_engineering::engineering::radar::*;
            pub use ::domain_medical_physics::medical_physics::medical::radar_gating::*;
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
#[cfg(feature = "alloc")]
pub use ::math_scalars::{DenseMatrix, DenseVector};
pub use ::math_scalars::{Mat2, Mat3, Mat4, Point2, Point3, Quat, Vec2, Vec3, Vec4};
#[cfg(feature = "nalgebra")]
pub use nalgebra;
#[cfg(feature = "pure_math")]
pub use num_complex;
#[cfg(feature = "std")]
pub use oxidize_core::{audio, boundary, export, mesh, webgpu};
#[cfg(feature = "pure_math")]
pub use rand;
