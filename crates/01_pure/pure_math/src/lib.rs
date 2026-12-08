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

#[doc(hidden)]
pub mod __doctest_facade {
    pub mod error {
        pub use crate::error::{
            AmbsError, AnalysisError, BraidError, CopulaError, EllipticCurveError, EloError,
            EvolutionError, FractranError, GameTheoryError, Glicko2Error, GraphTheoryError,
            HyperbolicError, KellyError, KnotError, LaurentError, LinalgError, LinearAlgebraError,
            MarketPricingError, MarkovError, MatchModelError, MonteCarloError, NumberTheoryError,
            OptimizationError, OptionPricingError, OuError, PoissonError, PureMathError,
            PureMathError as Error, QueueingError, RiskError, ScalarError, StochasticError,
            Su11HyperbolicError, TdaError, TensorError, TransformError, WardropError, ZipError,
        };
        pub use diagnostics::DiagnosticError;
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
        pub use crate::pure_math::differential_geometry::CotangentLaplacian;
        pub use diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
        pub use math_commons::primitives::{
            Interval, NonNegativeFloat, NonNegativeInterval, PositiveFloat, PositiveInterval,
            UnitInterval, UnitIntervalEnclosure,
        };
        pub use math_commons::series::{PointSeries, Sample2D};
        pub use math_memory::{
            ArenaCheckpoint, BitSlice, ByteArena, FlagSlice, OwnedByteArena, SolverWorkspace,
        };
        pub use math_scalars::{ComplexField, Dual, Field, RealField, RefOps, Ring, Scalar};
        pub use nalgebra::{self, DMatrix, DVector};
        pub use oxidize_core::mesh::{
            ColoredMesh, Mesh, Point3D, VertexColor, cortical_thickness_batch,
        };
        pub use oxidize_core::rng::{
            BASE_SEED, HaltonView, NiederreiterView, OxidizeRng, RngScalar, SobolView,
        };
        pub use scientific_metadata::theory::{
            MaturityTier, ParameterConstraint, TheoryDescribable,
        };
    }
    pub use crate::pure_math::statistics::{bootstrap, monte_carlo, qmc};
    pub use crate::{math_types, pure_math};
    pub use diagnostics;
    pub use math_commons;
    pub use math_commons::{
        ast, constants, math_kernel, poi, primitives, registry, series, stochastic, wigner,
    };
    pub use math_memory;
    pub use math_rng;
    pub use math_scalars;
    pub use nalgebra;
    pub use num_complex;
    pub use oxidize_core::{mesh, rng};
    pub use petgraph;
    pub use rand;
    pub use scientific_metadata;
    pub use verified_engine;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
