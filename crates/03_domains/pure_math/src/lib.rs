#![doc = include_str!("../README.md")]
/// Submodule providing `error` types, traits, and algorithms.
pub mod error;
/// Submodule providing `math_types` types, traits, and algorithms.
pub mod math_types;
pub mod pure_math;
/// Submodule providing `theory_macro` types, traits, and algorithms.
pub mod theory_macro;

#[doc(hidden)]
pub mod __macro_deps {
    pub use oxidize_core;
    pub use verified_engine;
}

#[cfg(not(test))]
#[doc(hidden)]
pub extern crate math_diagnostics as diagnostics;

#[doc(hidden)]
pub mod __doctest_facade {
    pub mod error {
        pub use crate::error::{
            AmbsError, AnalysisError, BraidError, CodingError, CombinatoricsError, CopulaError,
            EllipticCurveError, EloError, EvolutionError, FractranError, GameTheoryError,
            Glicko2Error, GraphTheoryError, HyperbolicError, KellyError, KnotError, LaurentError,
            LinalgError, LinearAlgebraError, LogicOrderError, MarketPricingError, MarkovError,
            MatchModelError, MonteCarloError, NumberTheoryError, OptimizationError,
            OptionPricingError, OuError, PoissonError, PureMathError, PureMathError as Error,
            QueueingError, RiskError, ScalarError, StochasticError, Su11HyperbolicError, TdaError,
            TensorError, TransformError, WardropError, ZipError,
        };
        pub use math_commons::error::{
            ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, MathResult,
            ParseError, ShaderEmitError,
        };
        pub use math_rng::{QmcError, RngError};
        pub type Result<T, E = Error> = std::result::Result<T, E>;
    }
    pub mod prelude {
        pub use super::error::*;
        pub use crate::math_types::{Float, Integer, Rational};
        pub use diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
        pub use math_commons::primitives::{NonNegativeFloat, PositiveFloat, UnitInterval};
        pub use math_commons::series::{PointSeries, Sample2D};
        pub use nalgebra::{self, DMatrix, DVector};
        pub use oxidize_core::mesh::{Mesh, Point3D};
        pub use oxidize_core::rng::OxidizeRng;
        pub use scientific_metadata::theory::{
            MaturityTier, ParameterConstraint, TheoryDescribable,
        };
    }
    pub use crate::pure_math::statistics::{bootstrap, monte_carlo, qmc};
    pub use crate::{math_types, pure_math};
    pub use diagnostics;
    pub use math_commons::{
        ast, constants, math_kernel, poi, primitives, registry, series, stochastic, wigner,
    };
    pub use math_memory;
    pub use math_scalars;
    pub use nalgebra;
    pub use num_complex;
    pub use oxidize_core::{mesh, rng};
    pub use petgraph;
    pub use pure_coding;
    pub use pure_combinatorics;
    pub use pure_logic_order;
    pub use rand;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
mod discrete_reexport_tests {
    use crate::pure_math::{coding, combinatorics, logic_order};

    #[test]
    #[verified_engine::verified]
    fn reexports_tier1_discrete_crates() {
        let rs = coding::Rs1511Gf16::new();
        let msg = [coding::Gf16::new(1); 11];
        let mut cw = rs.encode(&msg).unwrap();
        cw[0] = cw[0] + coding::Gf16::new(3);
        let (decoded, errs) = rs.decode(&cw).unwrap();
        assert_eq!((decoded, errs), (msg, 1));
        assert_eq!(combinatorics::catalan(5).unwrap(), 42);
        let lat = logic_order::PowersetLattice::new(3).unwrap();
        assert_eq!(
            logic_order::solve_tarski_lfp(&lat, |&s| s | 1, 8).unwrap(),
            1
        );
    }
}
