//! Unified feature-gated error re-exports and facade umbrella error across all OxidizeMath domains.

pub use diagnostics::DiagnosticError;
pub use engine_diffeq::{DiffeqError, KalmanError};
pub use engine_linalg::LinalgError;
pub use engine_opt::error::{FitError, OptError};
pub use engine_pde::PdeError;
pub use engine_spectral::SpectralError;
pub use engine_symbolic::SymbolicError;
pub use math_commons::error::{
    EvalError, GlslError, IntBareissError, LexError, MathCommonsError, MathError, MathResult,
    ParseError, ShaderEmitError,
};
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
pub use domain_applied::error::AppliedError;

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
    EconometricsError, EconomicsError, MacroeconomicsError, SocialChoiceError, TimeSeriesError,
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
    PortfolioError, RoughVolError, VolSurfaceError, YieldCurveError,
};

#[cfg(feature = "medicine")]
pub use domain_medicine::error::{
    ClinicalTrialError, EngineeringError, MedicineError, PharmacokineticsError,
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
    AmbsError, AnalysisError, BraidError, EllipticCurveError, EvolutionError, FractranError,
    GameTheoryError, GraphTheoryError, HyperbolicError, KellyError, KnotError, LaurentError,
    LinearAlgebraError, MarkovError, MonteCarloError, NumberTheoryError, OptimizationError,
    OuError, PoissonError, PureMathError, QueueingError, RiskError, StochasticError,
    Su11HyperbolicError, TdaError, TensorError, TransformError, WardropError, ZipError,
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
        /// Exact integer Bareiss determinant error.
        IntBareiss(IntBareissError),
        /// AST lexer error.
        Lex(LexError),
        /// Foundational `#![no_std]` linear algebra engine error.
        Linalg(LinalgError),
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Foundational `math_scalars` CSR validation error.
        Csr(CsrError),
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

        /// Actuarial science, reserving, ruin theory, and EVT error.
        #[cfg(feature = "actuarial")]
        Actuarial(ActuarialError),

        /// Artificial intelligence and machine learning error.
        #[cfg(feature = "ai")]
        AI(AIError),
        /// LoRA module ensemble error.
        #[cfg(feature = "ai")]
        Lora(LoraError),

        /// Scientific analytics crate umbrella error.
        #[cfg(feature = "analytics")]
        Analytics(AnalyticsError),
        /// Demography (Leslie/Lefkovitch, Euler-Lotka, Lee-Carter) error.
        #[cfg(feature = "analytics")]
        Demography(DemographyError),
        /// Sports Elo rating error.
        #[cfg(feature = "analytics")]
        Elo(EloError),
        /// Glicko-2 rating error.
        #[cfg(feature = "analytics")]
        Glicko2(Glicko2Error),
        /// Market pricing, devigging, and cross-book execution error.
        #[cfg(feature = "analytics")]
        MarketPricing(MarketPricingError),
        /// Calibrated 2D score-grid match model error.
        #[cfg(feature = "analytics")]
        MatchModel(MatchModelError),
        /// Mathematical music theory error.
        #[cfg(feature = "analytics")]
        MusicTheory(MusicTheoryError),
        /// Psychometrics (IRT, GRM, CAT, reliability) error.
        #[cfg(feature = "analytics")]
        Psychometrics(PsychometricsError),
        /// Multi-competitor ranking (Plackett-Luce, Bradley-Terry) error.
        #[cfg(feature = "analytics")]
        Ranking(RankingError),
        /// Quantitative stylometry error.
        #[cfg(feature = "analytics")]
        Stylometry(StylometryError),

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

        /// Computer Science domain crate umbrella error.
        #[cfg(feature = "cs")]
        CsDomain(CsDomainError),
        /// Post-quantum cryptography, signature, or bilinear pairing error.
        #[cfg(feature = "cs")]
        Crypto(CryptoError),
        /// Channel error-correction or entropy coding error.
        #[cfg(feature = "cs")]
        Coding(CodingError),
        /// Digital signal processing error.
        #[cfg(feature = "cs")]
        Dsp(DspError),
        /// SAT, SMT, automata, or temporal model-checking error.
        #[cfg(feature = "cs")]
        FormalVerification(FormalVerificationError),
        /// Isosurface extraction error.
        #[cfg(feature = "cs")]
        Isosurface(IsosurfaceError),
        /// Sublinear streaming sketch or filter error.
        #[cfg(feature = "cs")]
        Streaming(StreamingError),
        /// Distributed systems or queueing network error.
        #[cfg(feature = "cs")]
        Systems(SystemsError),
        /// Computer vision registration or epipolar geometry error.
        #[cfg(feature = "cs")]
        Vision(VisionError),
        /// Volumetric voxel grid construction error.
        #[cfg(feature = "cs")]
        VoxelGrid(VoxelGridError),

        /// Quantitative finance crate umbrella error.
        #[cfg(feature = "finance")]
        Finance(FinanceError),
        /// Copula modeling error.
        #[cfg(feature = "finance")]
        Copula(CopulaError),
        /// Black-Scholes-Merton option pricing error.
        #[cfg(feature = "finance")]
        OptionPricing(OptionPricingError),
        /// Implied volatility inversion error.
        #[cfg(feature = "finance")]
        ImpliedVol(ImpliedVolError),
        /// Rough volatility Volterra kernel error.
        #[cfg(feature = "finance")]
        RoughVol(RoughVolError),
        /// Fourier or SABR volatility surface error.
        #[cfg(feature = "finance")]
        VolSurface(VolSurfaceError),
        /// Affine yield curve or short-rate model error.
        #[cfg(feature = "finance")]
        YieldCurve(YieldCurveError),
        /// Limit order book or market microstructure error.
        #[cfg(feature = "finance")]
        Microstructure(MicrostructureError),
        /// Markowitz portfolio optimization error.
        #[cfg(feature = "finance")]
        Portfolio(PortfolioError),

        /// Clinical biostatistics and medicine crate umbrella error.
        #[cfg(feature = "medicine")]
        Medicine(MedicineError),
        /// Clinical trial design or analysis error.
        #[cfg(feature = "medicine")]
        ClinicalTrial(ClinicalTrialError),
        /// Engineering calculation error.
        #[cfg(feature = "medicine")]
        Engineering(EngineeringError),
        /// Pharmacokinetics modeling error.
        #[cfg(feature = "medicine")]
        Pharmacokinetics(PharmacokineticsError),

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

        /// Computational economics crate umbrella error.
        #[cfg(feature = "economics")]
        Economics(EconomicsError),
        /// Econometrics (`OLS`, `2SLS`, `GMM`, `DiD`, `ZIP`) error.
        #[cfg(feature = "economics")]
        Econometrics(EconometricsError),
        /// Time series (`VAR`, `SVAR`, `FEVD`, `ARCH`, `GARCH`) error.
        #[cfg(feature = "economics")]
        TimeSeries(TimeSeriesError),
        /// Macroeconomics (`DSGE`, `HANK`, `Aiyagari`) error.
        #[cfg(feature = "economics")]
        Macroeconomics(MacroeconomicsError),
        /// Social choice (voting, matching, Shapley) error.
        #[cfg(feature = "economics")]
        SocialChoice(SocialChoiceError),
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
        /// Elliptic curve error.
        #[cfg(feature = "pure_math")]
        EllipticCurve(EllipticCurveError),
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
        /// Markov process error.
        #[cfg(feature = "pure_math")]
        Markov(MarkovError),
        /// Monte Carlo, quasi-Monte Carlo, and bootstrap estimation error.
        #[cfg(feature = "pure_math")]
        MonteCarlo(MonteCarloError),
        /// Number theory error.
        #[cfg(feature = "pure_math")]
        NumberTheory(NumberTheoryError),
        /// Mathematical optimization error.
        #[cfg(feature = "pure_math")]
        Optimization(OptimizationError),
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
