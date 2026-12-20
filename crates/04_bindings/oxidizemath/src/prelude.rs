//! Ergonomic prelude of shared mathematical primitives, core containers, and active domain errors.

pub use crate::error::*;
pub use engine_opt::fit::FitModel;
pub use math_commons::primitives::{
    Interval, NonNegativeFloat, NonNegativeInterval, PositiveFloat, PositiveInterval, UnitInterval,
    UnitIntervalEnclosure,
};
pub use math_commons::series::{PointSeries, Sample2D};
pub use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
#[cfg(feature = "alloc")]
pub use math_memory::OwnedByteArena;
pub use math_memory::{ArenaCheckpoint, BitSlice, ByteArena, FlagSlice, SolverWorkspace};
pub use math_rng::{BASE_SEED, HaltonView, NiederreiterView, OxidizeRng, RngScalar, SobolView};
pub use math_scalars::{
    ComplexField, Dual, Field, Mat2, Mat3, Mat4, Point2, Point3, Quat, RealField, RefOps, Ring,
    Scalar, Vec2, Vec3, Vec4,
};
#[cfg(feature = "alloc")]
pub use math_scalars::{DenseMatrix, DenseVector};
#[cfg(feature = "std")]
pub use scientific_metadata::theory::TheoryDescribable;
pub use scientific_metadata::theory::{MaturityTier, ParameterConstraint};

#[cfg(feature = "nalgebra")]
pub use nalgebra::{self, DMatrix, DVector};
#[cfg(feature = "std")]
pub use oxidize_core::mesh::{ColoredMesh, Mesh, Point3D, VertexColor, cortical_thickness_batch};
#[cfg(feature = "pure_math")]
pub use pure_math::math_types::{Float, Integer, Rational};
#[cfg(feature = "pure_math")]
pub use pure_math::pure_math::differential_geometry::CotangentLaplacian;

#[cfg(feature = "biology")]
pub use domain_biology::biology::diffusion::CotangentMeshDiffusion;
#[cfg(feature = "biology")]
pub use domain_biology::biology::neuroscience::CorticalSheetRunner;
