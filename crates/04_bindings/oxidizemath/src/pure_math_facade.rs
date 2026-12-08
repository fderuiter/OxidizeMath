//! Unified facade module preserving all `oxidizemath::pure_math` and `math_explorer::pure_math`
//! paths while composing Tier 2 engine solvers (`engine_linalg`, `engine_pde`) at Tier 4.

/// Abstract algebra structures paired with `nalgebra`-backed numerical linear algebra solvers.
pub mod algebra {
    pub use ::pure_math::pure_math::algebra::{
        AbelianGroup, BraidError, BraidWord, CyclicElement, EuclideanDomain, Field, Fp, Group,
        LaurentError, LaurentPolynomial, LinearAlgebraError, MAX_BRAID_STRANDS, MAX_BRAID_WORD_LEN,
        MAX_LAURENT_SPAN, Monoid, Permutation, Polynomial, RefOps, Ring, Scalar, Semigroup, Zn,
        fields, generate_left_coset, generate_right_coset, group, is_normal_subgroup, is_subgroup,
        polynomial, traits,
    };

    /// Symbolic canonical forms, eigensolvers, and numerical linear algebra decompositions/solvers.
    pub mod linear_algebra {
        pub use ::engine_linalg::dense_ops::{
            cholesky_factor_dense, cholesky_solve_dense, least_squares_dense, lu_determinant_dense,
            lu_inverse_dense, pseudoinverse_dense, real_eigenvalues_dense,
            solve_linear_system_dense, svd_dense, symmetric_eigen_dense, tikhonov_solve_dense,
        };
        #[cfg(feature = "nalgebra")]
        pub use ::engine_linalg::nalgebra_ops::eigen;
        pub use ::pure_math::pure_math::algebra::linear_algebra::{LinearAlgebraError, canonical};
        #[cfg(feature = "nalgebra")]
        pub use engine_linalg::nalgebra_ops::{
            decomposition, effective_rank, effective_rank_with_workspace,
            linalg_solve_workspace_bytes, low_rank_approximation, moore_penrose_pseudoinverse,
            numerical, solve_cholesky_system, solve_cholesky_system_with_workspace,
            solve_conjugate_gradient, solve_conjugate_gradient_with_workspace,
            solve_gmres_restarted, solve_gmres_restarted_with_workspace, solve_linear_system,
            solve_linear_system_with_workspace, solve_normal_equation,
            solve_normal_equation_with_workspace, solve_tikhonov_system,
            solve_tikhonov_system_with_workspace, svd_decomposition_workspace_bytes,
            try_low_rank_approximation, try_low_rank_approximation_with_workspace,
            try_moore_penrose_pseudoinverse, try_moore_penrose_pseudoinverse_with_workspace,
        };
    }
}

/// Real/complex analysis, integration, root-finding, ODEs, PDEs, and Kalman/evolutionary systems.
pub mod analysis {
    /// Integral and discrete spectral transforms.
    pub mod transforms {
        pub use ::pure_math::pure_math::analysis::transforms::{TransformError, laplace};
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
    pub use ::pure_math::pure_math::analysis::{
        AnalysisError, EvolutionError, FitnessStrategy, GameTheoryError, MatrixPayoff,
        OptimizationError, ReplicatorDynamics, StochasticError, TransformError, complex, evolution,
        evolutionary, integration, momentum_dynamics, ode, optimization, roots, stochastic,
    };
    pub use engine_diffeq::{
        Dopri5Stepper, EulerStepper, GaussLegendre4Stepper, HeunStepper, ImplicitMidpointStepper,
        KalmanError, OdeJacobian, OdeSystem as EngineOdeSystem, Rk4Stepper, Sdirk2Stepper,
        StepOutcome, fd_jacobian_scratch_len, try_finite_difference_jacobian,
        try_hermite_interpolate,
    };
    #[cfg(feature = "nalgebra")]
    pub use engine_diffeq::{
        kalman,
        kalman::{KalmanFilter, KalmanFilterBuilder, KalmanModel, KalmanSystem},
    };

    /// Partial differential equation classification, analytical/grid solvers, and stencil engines.
    pub mod pde {
        /// 2D acoustic wave equation solver, Chladni plate simulation, and spectral mode analyzer.
        pub mod wave_2d {
            /// 2D spectral analyzer promoted to [`engine_spectral`].
            pub mod spectral {
                pub use ::engine_spectral::{SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
            }
            pub use ::engine_spectral::{SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
            pub use ::pure_math::pure_math::analysis::pde::wave_2d::*;
        }
        pub use crate::boundary_shims::{
            core_neumann_to_engine_pde, pure_dirichlet_to_engine_pde, pure_neumann_to_engine_pde,
            wave_boundary_to_engine_pde,
        };
        pub use ::pure_math::pure_math::analysis::pde::{
            BoundaryCondition, DirichletBoundary, NeumannBoundary, PdeClassification,
            SecondOrderLinearPde2D, greens, heat, laplace, tridiagonal, wave, wave_fdtd,
        };
        pub use engine_pde::{
            AdiParabolicStepper, CrankNicolsonStepper, PoissonMethod, PoissonReport, PoissonSolver,
            VerletWave2DStepper, advection_2d,
        };

        /// Re-export of `#![no_std]` stencil operators and fused grid steppers from `engine_pde`.
        pub mod fused_stepper {
            pub use engine_pde::*;
        }
    }
}

pub use ::pure_math::pure_math::{
    algorithmic_information, differential_geometry, elliptic_curves, error, game_theory,
    graph_theory, hyperbolic, knot_theory, logic, number_theory, special_functions, tensor,
    vector_calculus,
};

/// Statistical modeling, competitive ranking, decision theory, and Almgren-Chriss market execution.
pub mod statistics {
    #[cfg(feature = "analytics")]
    pub use ::domain_analytics::analytics::{elo, glicko2, match_models};
    #[cfg(feature = "finance")]
    pub use ::domain_finance::finance::{black_scholes, copula, kelly};
    pub use ::pure_math::pure_math::statistics::{
        bootstrap, calibration, markov, monte_carlo, ou_process, poisson, qmc, queueing,
        regression, risk, ruin, tda, validation, wager_types, zip_regression,
    };

    /// Zero-allocation bookmaker overround removal, `+EV` valuation, Dutching, hedging, and Almgren-Chriss execution.
    pub mod market_pricing {
        #[cfg(feature = "analytics")]
        pub use ::domain_analytics::analytics::market_pricing::{
            AllMethodsEvReport, ArbitrageReport, DevigMetadata, DevigMethod, DutchingMode,
            DutchingReport, EvEvaluation, HedgeMode, HedgeReport, MAX_MARKET_OUTCOMES,
            MarketOverround, MarketPricingError, MiddleReport, SimplexViolationDiagnostic, booksum,
            compare_outcome_ev_all_methods, devig, devig_additive_detailed_into,
            devig_additive_into, devig_into, devig_multiplicative_into, devig_power_into,
            devig_shin_into, dutch_outcomes_into, dutch_subset_into, dutching, ev,
            evaluate_arbitrage_into, evaluate_ev_from_probability, evaluate_hedge, evaluate_middle,
            evaluate_middle_custom_stakes, evaluate_outcome_ev, evaluate_two_way_arbitrage,
            fair_decimal_odds_into, fair_odds_from_probabilities_into, implied_probabilities_into,
            is_arbitrage, market_overround, overround, turnover_margin,
        };
        pub use engine_opt::almgren_chriss::{
            AlmgrenChrissConfig, almgren_chriss_analytical_trajectory_into,
            almgren_chriss_workspace_len, solve_almgren_chriss_mpc_into,
        };

        /// Spread/total middles, live/futures hedging, and multi-period Almgren-Chriss optimal execution.
        pub mod execution {
            #[cfg(feature = "analytics")]
            pub use ::domain_analytics::analytics::market_pricing::execution::*;
            pub use engine_opt::almgren_chriss::{
                AlmgrenChrissConfig, almgren_chriss_analytical_trajectory_into,
                almgren_chriss_workspace_len, solve_almgren_chriss_mpc_into,
            };
        }
    }
}
