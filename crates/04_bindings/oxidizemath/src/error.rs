//! Unified feature-gated error re-exports and facade umbrella error across all OxidizeMath domains.

pub use diagnostics::DiagnosticError;
pub use engine_diffeq::{DiffeqError, KalmanError};
pub use engine_linalg::LinalgError;
pub use engine_opt::error::{FitError, OptError};
pub use engine_pde::PdeError;
pub use engine_spectral::SpectralError;
pub use engine_symbolic::SymbolicError;
pub use math_commons::error::{
    EvalError, GlslError, LexError, MathCommonsError, MathError, MathResult, ParseError,
    ShaderEmitError,
};
pub use math_memory::ArenaError;
pub use math_rng::{QmcError, RngError};
pub use math_scalars::ScalarError;

#[cfg(feature = "ai")]
pub use domain_ai::error::AIError;

#[cfg(feature = "applied")]
pub use domain_applied::error::{
    AppliedError, ClinicalTrialError, EngineeringError, IsosurfaceError, LoraError,
    PharmacokineticsError, PortfolioError, VoxelGridError,
};

#[cfg(feature = "biology")]
pub use domain_biology::error::{
    BiologyError, BotanicalError, HodgkinHuxleyError, KineticsError, ReactionDiffusionError,
};

#[cfg(feature = "climate")]
pub use domain_climate::error::ClimateError;
#[cfg(feature = "engineering")]
pub use domain_engineering::error::{
    BatteryError, EngineeringDomainError, HardwareError, RadarError,
};

#[cfg(feature = "epidemiology")]
pub use domain_epidemiology::error::{
    EpidemiologyDomainError, EpidemiologyError, NetworkModelError,
};

#[cfg(feature = "or")]
pub use domain_or::error::{
    InventoryError, NetworkFlowError, OrDomainError, RoutingError, SchedulingError,
};

#[cfg(feature = "physics")]
pub use domain_physics::error::{
    ChaosError, DoseFluenceError, FluidError, GatingError, HighEnergyError, NuclearError,
    PhysicsError, QuantumError, SandpileError, SolidStateError, StandardModelError, StatMechError,
};

#[cfg(feature = "pure_math")]
pub use pure_math::error::{
    AmbsError, AnalysisError, BraidError, CopulaError, EllipticCurveError, EloError,
    EvolutionError, FractranError, GameTheoryError, Glicko2Error, GraphTheoryError,
    HyperbolicError, KellyError, KnotError, LaurentError, LinearAlgebraError, MarketPricingError,
    MarkovError, MatchModelError, MonteCarloError, NumberTheoryError, OptimizationError,
    OptionPricingError, OuError, PoissonError, PureMathError, QueueingError, RiskError,
    StochasticError, Su11HyperbolicError, TdaError, TensorError, TransformError, WardropError,
    ZipError,
};

/// Unified result alias defaulting to [`Error`] across active `math_explorer` features.
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[macro_use]
mod impls;
mod conversions;

define_facade_error! {
    io: {
        /// Standard I/O error (e.g., mesh export or file serialization).
        Io(std::io::Error),
    },
    variants: {
        /// Foundational `#![no_std]` byte-arena error.
        Arena(ArenaError),
        /// Diagnostic bus emission error.
        Diagnostic(DiagnosticError),
        /// Differential-equation and stochastic integrator engine error.
        Diffeq(DiffeqError),
        /// Kalman filter tracking error.
        Kalman(KalmanError),
        /// Partial differential equation and SPDE engine error.
        Pde(PdeError),
        /// Foundational `#![no_std]` spectral and wavelet transform engine error.
        Spectral(SpectralError),
        /// AST evaluation error.
        Eval(EvalError),
        /// Zero-allocation curve-fitting solver error.
        Fit(FitError),
        /// Zero-allocation optimal-control, DP, MFG, and Nash solver error.
        Opt(OptError),
        /// AST-to-GLSL transpilation error.
        Glsl(GlslError),
        /// AST lexer error.
        Lex(LexError),
        /// Foundational `#![no_std]` linear algebra engine error.
        Linalg(LinalgError),
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Foundational `math_scalars` error.
        Scalar(ScalarError),
        /// AST parser error.
        Parse(ParseError),
        /// Quasi-Monte Carlo sequence configuration or slice length error.
        Qmc(QmcError),
        /// Bounded or scalar PRNG sampling error.
        Rng(RngError),
        /// AST-to-WGSL/GLSL shader emission error.
        ShaderEmit(ShaderEmitError),
        /// Foundational `#![no_std]` symbolic DAG, polynomial, and reverse-AD engine error.
        Symbolic(SymbolicError),

        /// Artificial intelligence and machine learning error.
        #[cfg(feature = "ai")]
        AI(AIError),

        /// Applied mathematics crate umbrella error.
        #[cfg(feature = "applied")]
        Applied(AppliedError),
        /// Engineering domain crate umbrella error.
        #[cfg(feature = "engineering")]
        EngineeringDomain(EngineeringDomainError),
        /// Battery degradation error.
        #[cfg(feature = "engineering")]
        Battery(BatteryError),
        /// CNC manufacturing and UART serial calculator error.
        #[cfg(feature = "engineering")]
        Hardware(HardwareError),
        /// Clinical trial design or analysis error.
        #[cfg(feature = "applied")]
        ClinicalTrial(ClinicalTrialError),
        /// Engineering calculation error.
        #[cfg(feature = "applied")]
        Engineering(EngineeringError),
        /// Isosurface extraction error.
        #[cfg(feature = "applied")]
        Isosurface(IsosurfaceError),
        /// LoRA module ensemble error.
        #[cfg(feature = "applied")]
        Lora(LoraError),
        /// Pharmacokinetics modeling error.
        #[cfg(feature = "applied")]
        Pharmacokinetics(PharmacokineticsError),
        /// Markowitz portfolio optimization error.
        #[cfg(feature = "applied")]
        Portfolio(PortfolioError),
        /// Volumetric voxel grid construction error.
        #[cfg(feature = "applied")]
        VoxelGrid(VoxelGridError),

        /// Computational biology crate umbrella error.
        #[cfg(feature = "biology")]
        Biology(BiologyError),
        /// Botanical morphogenesis (L-system or phyllotaxis) error.
        #[cfg(feature = "biology")]
        Botanical(BotanicalError),
        /// Hodgkin-Huxley cellular neuroscience error.
        #[cfg(feature = "biology")]
        HodgkinHuxley(HodgkinHuxleyError),
        /// Enzyme kinetics error.
        #[cfg(feature = "biology")]
        Kinetics(KineticsError),
        /// Generic reaction-diffusion system error.
        #[cfg(feature = "biology")]
        ReactionDiffusion(ReactionDiffusionError),

        /// Climate modeling and representation alignment error.
        #[cfg(feature = "climate")]
        Climate(ClimateError),

        /// Epidemiology crate umbrella error.
        #[cfg(feature = "epidemiology")]
        EpidemiologyDomain(EpidemiologyDomainError),
        /// Deterministic compartmental epidemiology error.
        #[cfg(feature = "epidemiology")]
        Epidemiology(EpidemiologyError),
        /// Network epidemic model error.
        #[cfg(feature = "epidemiology")]
        NetworkModel(NetworkModelError),

        /// Operations Research crate umbrella error.
        #[cfg(feature = "or")]
        OrDomain(OrDomainError),
        /// Vehicle routing (TSP, CVRP, VRPTW) solver error.
        #[cfg(feature = "or")]
        Routing(RoutingError),
        /// Network flow, assignment, knapsack, or facility location error.
        #[cfg(feature = "or")]
        NetworkFlow(NetworkFlowError),
        /// Deterministic shop and project scheduling error.
        #[cfg(feature = "or")]
        Scheduling(SchedulingError),
        /// Inventory control, dynamic lot-sizing, or newsvendor error.
        #[cfg(feature = "or")]
        Inventory(InventoryError),

        /// Physics crate umbrella error.
        #[cfg(feature = "physics")]
        Physics(PhysicsError),
        /// Chaos and nonlinear dynamics error.
        #[cfg(feature = "physics")]
        Chaos(ChaosError),
        /// Radiation dose-fluence modeling error.
        #[cfg(feature = "physics")]
        DoseFluence(DoseFluenceError),
        /// Fluid dynamics modeling error.
        #[cfg(feature = "physics")]
        Fluid(FluidError),
        /// Respiratory beam gating error.
        #[cfg(feature = "physics")]
        Gating(GatingError),
        /// High-energy astrophysics error.
        #[cfg(feature = "physics")]
        HighEnergy(HighEnergyError),
        /// Nuclear physics error.
        #[cfg(feature = "physics")]
        Nuclear(NuclearError),
        /// Quantum mechanics and hydrogenic orbital error.
        #[cfg(feature = "physics")]
        Quantum(QuantumError),
        /// Radar array estimation error.
        #[cfg(feature = "engineering")]
        Radar(RadarError),
        /// Abelian sandpile lattice and group error.
        #[cfg(feature = "physics")]
        Sandpile(SandpileError),
        /// Solid-state physics solver error.
        #[cfg(feature = "physics")]
        SolidState(SolidStateError),
        /// Particle physics Standard Model error.
        #[cfg(feature = "physics")]
        StandardModel(StandardModelError),
        /// Statistical mechanics error.
        #[cfg(feature = "physics")]
        StatMech(StatMechError),

        /// Pure mathematics crate umbrella error.
        #[cfg(feature = "pure_math")]
        PureMath(PureMathError),
        /// Amicable/sociable number theory error.
        #[cfg(feature = "pure_math")]
        Ambs(AmbsError),
        /// Numerical root-finding and analysis error.
        #[cfg(feature = "pure_math")]
        Analysis(AnalysisError),
        /// Artin braid group error.
        #[cfg(feature = "pure_math")]
        Braid(BraidError),
        /// Copula modeling error.
        #[cfg(feature = "pure_math")]
        Copula(CopulaError),
        /// Elliptic curve error.
        #[cfg(feature = "pure_math")]
        EllipticCurve(EllipticCurveError),
        /// Sports Elo rating error.
        #[cfg(feature = "pure_math")]
        Elo(EloError),
        /// Knot theory and skein invariant error.
        #[cfg(feature = "pure_math")]
        Knot(KnotError),
        /// Laurent polynomial exponent, span, or integer coefficient error.
        #[cfg(feature = "pure_math")]
        Laurent(LaurentError),
        /// Unified numerical evolution engine error.
        #[cfg(feature = "pure_math")]
        Evolution(EvolutionError),
        /// Prime-exponent FRACTRAN register machine error.
        #[cfg(feature = "pure_math")]
        Fractran(FractranError),
        /// Game theory modeling error.
        #[cfg(feature = "pure_math")]
        GameTheory(GameTheoryError),
        /// Glicko-2 rating error.
        #[cfg(feature = "pure_math")]
        Glicko2(Glicko2Error),
        /// Graph theory solver or interchange error.
        #[cfg(feature = "pure_math")]
        GraphTheory(GraphTheoryError),
        /// Wardrop congestion routing equilibrium error.
        #[cfg(feature = "pure_math")]
        Wardrop(WardropError),
        /// Hyperbolic geometry and geodesic billiard error.
        #[cfg(feature = "pure_math")]
        Hyperbolic(HyperbolicError),
        /// Intrinsic `SU(1,1)` hyperbolic geometry error.
        #[cfg(feature = "pure_math")]
        Su11Hyperbolic(Su11HyperbolicError),
        /// Kelly criterion error.
        #[cfg(feature = "pure_math")]
        Kelly(KellyError),
        /// Numerical linear algebra error.
        #[cfg(feature = "pure_math")]
        LinearAlgebra(LinearAlgebraError),
        /// Market pricing, devigging, and cross-book execution error.
        #[cfg(feature = "pure_math")]
        MarketPricing(MarketPricingError),
        /// Markov process error.
        #[cfg(feature = "pure_math")]
        Markov(MarkovError),
        /// Calibrated 2D score-grid match model error.
        #[cfg(feature = "pure_math")]
        MatchModel(MatchModelError),
        /// Monte Carlo, quasi-Monte Carlo, and bootstrap estimation error.
        #[cfg(feature = "pure_math")]
        MonteCarlo(MonteCarloError),
        /// Number theory error.
        #[cfg(feature = "pure_math")]
        NumberTheory(NumberTheoryError),
        /// Mathematical optimization error.
        #[cfg(feature = "pure_math")]
        Optimization(OptimizationError),
        /// Black-Scholes-Merton option pricing error.
        #[cfg(feature = "pure_math")]
        OptionPricing(OptionPricingError),
        /// Ornstein-Uhlenbeck process error.
        #[cfg(feature = "pure_math")]
        Ou(OuError),
        /// Homogeneous or inhomogeneous Poisson process error.
        #[cfg(feature = "pure_math")]
        Poisson(PoissonError),
        /// Birth-death queueing model error.
        #[cfg(feature = "pure_math")]
        Queueing(QueueingError),
        /// Statistical tail-risk, drawdown, and return-ratio error.
        #[cfg(feature = "pure_math")]
        Risk(RiskError),
        /// Stochastic simulation error.
        #[cfg(feature = "pure_math")]
        Stochastic(StochasticError),
        /// Topological data analysis error.
        #[cfg(feature = "pure_math")]
        Tda(TdaError),
        /// Tensor calculus error.
        #[cfg(feature = "pure_math")]
        Tensor(TensorError),
        /// Spectral transform error.
        #[cfg(feature = "pure_math")]
        Transform(TransformError),
        /// Zero-inflated Poisson regression error.
        #[cfg(feature = "pure_math")]
        Zip(ZipError),
    }
}
