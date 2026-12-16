//! Unified facade module preserving all `oxidizemath::pure_math` and `math_explorer::pure_math`
//! paths while composing Tier 2 engine solvers (`engine_linalg`, `engine_pde`) at Tier 4.

pub use ::pure_math::pure_math::*;

/// Abstract algebra structures paired with `nalgebra`-backed numerical linear algebra solvers.
pub mod algebra {
    pub use ::pure_math::pure_math::algebra::*;

    /// Symbolic canonical forms, eigensolvers, and numerical linear algebra decompositions/solvers.
    pub mod linear_algebra {
        pub use ::engine_linalg::dense_ops::*;
        #[cfg(feature = "nalgebra")]
        pub use ::engine_linalg::nalgebra_ops::*;
        pub use ::pure_math::pure_math::algebra::linear_algebra::*;
    }
}

/// Real/complex analysis, integration, root-finding, ODEs, PDEs, and Kalman/evolutionary systems.
pub mod analysis {
    pub use ::pure_math::pure_math::analysis::*;
    #[cfg(feature = "nalgebra")]
    pub use engine_diffeq::kalman::{self, *};
    pub use engine_diffeq::{
        Dopri5Stepper, EulerStepper, GaussLegendre4Stepper, HeunStepper, ImplicitMidpointStepper,
        KalmanError, OdeJacobian, OdeSystem as EngineOdeSystem, Rk4Stepper, Sdirk2Stepper,
        StepOutcome, fd_jacobian_scratch_len, try_finite_difference_jacobian,
        try_hermite_interpolate,
    };

    /// Integral and discrete spectral transforms.
    pub mod transforms {
        pub use ::pure_math::pure_math::analysis::transforms::*;
        /// Continuous and discrete Fourier transform traits and solvers.
        pub mod fourier {
            /// Discrete Fast Fourier Transform solver promoted to [`engine_spectral`].
            pub mod discrete {
                pub use ::engine_spectral::FastFourierTransform;
            }
            pub use ::engine_spectral::FastFourierTransform;
            pub use ::pure_math::pure_math::analysis::transforms::fourier::*;
        }
    }

    /// Partial differential equation classification, analytical/grid solvers, and stencil engines.
    pub mod pde {
        pub use crate::boundary_shims::*;
        pub use ::pure_math::pure_math::analysis::pde::*;
        pub use engine_pde::{
            AdiParabolicStepper, CrankNicolsonStepper, PoissonMethod, PoissonReport, PoissonSolver,
            VerletWave2DStepper, advection_2d,
        };

        /// 2D acoustic wave equation solver, Chladni plate simulation, and spectral mode analyzer.
        pub mod wave_2d {
            /// 2D spectral analyzer promoted to [`engine_spectral`].
            pub mod spectral {
                pub use ::engine_spectral::{SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
            }
            pub use ::engine_spectral::{SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
            pub use ::pure_math::pure_math::analysis::pde::wave_2d::*;
        }

        /// Re-export of `#![no_std]` stencil operators and fused grid steppers from `engine_pde`.
        pub mod fused_stepper {
            pub use engine_pde::*;
        }
    }
}

/// Statistical modeling, competitive ranking, decision theory, and Almgren-Chriss market execution.
pub mod statistics {
    #[cfg(feature = "analytics")]
    pub use ::domain_analytics::analytics::{elo, glicko2, match_models};
    #[cfg(feature = "finance")]
    pub use ::domain_finance::finance::{black_scholes, copula, kelly};
    pub use ::pure_math::pure_math::statistics::*;

    /// Zero-allocation bookmaker overround removal, `+EV` valuation, Dutching, hedging, and Almgren-Chriss execution.
    pub mod market_pricing {
        #[cfg(feature = "analytics")]
        pub use ::domain_analytics::analytics::market_pricing::*;
        pub use engine_opt::almgren_chriss::*;

        /// Spread/total middles, live/futures hedging, and multi-period Almgren-Chriss optimal execution.
        pub mod execution {
            #[cfg(feature = "analytics")]
            pub use ::domain_analytics::analytics::market_pricing::execution::*;
            pub use engine_opt::almgren_chriss::*;
        }
    }
}
