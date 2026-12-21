//! Feature-gated error type re-exports aggregated under `oxidizemath::error`.

#[cfg(feature = "std")]
pub use diagnostics::DiagnosticError;
pub use engine_diffeq::{DiffeqError, KalmanError};
pub use engine_graph::GraphError;
pub use engine_linalg::LinalgError;
pub use engine_opt::error::{FitError, OptError};
pub use engine_pde::PdeError;
pub use engine_prob::ProbError;
pub use engine_spectral::SpectralError;
pub use engine_symbolic::SymbolicError;
#[cfg(feature = "alloc")]
pub use math_commons::error::{EvalError, GlslError, LexError, ParseError, ShaderEmitError};
pub use math_commons::error::{IntBareissError, MathCommonsError, MathError, MathResult};
pub use math_memory::ArenaError;
pub use math_rng::{QmcError, RngError};
pub use math_scalars::{CsrError, ScalarError};

#[cfg(feature = "actuarial")]
pub use domain_actuarial::error::ActuarialError;

#[cfg(feature = "ai")]
pub use domain_ai::error::{AIError, LoraError};

#[cfg(feature = "analytics")]
pub use domain_analytics::error::{
    AnalyticsError, DemographyError, EloError, Glicko2Error, MarketPricingError, MatchModelError,
    MusicTheoryError, PsychometricsError, RankingError, StylometryError,
};

#[cfg(feature = "applied")]
pub use super::applied_compat::AppliedError;

#[cfg(feature = "biology")]
pub use domain_biology::error::{
    BiologyError, BotanicalError, HodgkinHuxleyError, KineticsError, ReactionDiffusionError,
};

#[cfg(feature = "climate")]
pub use domain_climate::error::ClimateError;
#[cfg(feature = "cs")]
pub use domain_cs::error::{
    CodingError, CryptoError, CsDomainError, DspError, FormalVerificationError, IsosurfaceError,
    StreamingError, SystemsError, VisionError, VoxelGridError,
};
#[cfg(feature = "economics")]
pub use domain_economics::error::{
    EconometricsError, EconomicsError, MacroeconomicsError, MatchLogIoError, SocialChoiceError,
    TimeSeriesError,
};
#[cfg(feature = "engineering")]
pub use domain_engineering::error::{
    BatteryError, EngineeringDomainError, HardwareError, RadarError,
};

#[cfg(feature = "epidemiology")]
pub use domain_epidemiology::error::{
    EpidemiologyDomainError, EpidemiologyError, NetworkModelError,
};

#[cfg(feature = "finance")]
pub use domain_finance::error::{
    CopulaError, FinanceError, ImpliedVolError, MicrostructureError, OptionPricingError,
    PortfolioError, PortfolioIoError, RoughVolError, VolSurfaceError, YieldCurveError,
};

#[cfg(feature = "medicine")]
pub use domain_medicine::error::{
    ClinicalTrialError, EngineeringError, MedicineError, PharmacokineticsError,
};

#[cfg(feature = "medical_physics")]
pub use domain_medical_physics::error::{
    DoseFluenceError, GatingError, MedicalPhysicsError, MriError,
};

#[cfg(feature = "or")]
pub use domain_or::error::{
    InventoryError, NetworkFlowError, OrDomainError, RoutingError, SchedulingError,
};

#[cfg(feature = "physics")]
pub use domain_physics::error::{
    ChaosError, FluidError, PhysicsError, SandpileError, StatMechError, VolumetricMeshError,
    VolumetricWgslError,
};

#[cfg(feature = "quantum")]
pub use domain_quantum::error::{
    HighEnergyError, NuclearError, QuantumDomainError, QuantumError, SolidStateError,
    StandardModelError,
};

#[cfg(feature = "pure_math")]
pub use pure_math::error::{
    AmbsError, AnalysisError, BraidError, EllipticCurveError, EvolutionError, FractranError,
    GameTheoryError, GraphTheoryError, HyperbolicError, KellyError, KnotError, LaurentError,
    LinearAlgebraError, MarkovError, MarkovIoError, MeshExportError, MonteCarloError,
    NumberTheoryError, OptimizationError, OuError, PointCloudIoError, PoissonError, PureMathError,
    QueueingError, RiskError, StochasticError, Su11HyperbolicError, TdaError, TensorError,
    TransformError, WardropError, ZipError,
};
