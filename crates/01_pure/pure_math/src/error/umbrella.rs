use super::{
    AmbsError, AnalysisError, BraidError, EllipticCurveError, EvolutionError, FractranError,
    GameTheoryError, GraphTheoryError, HyperbolicError, KellyError, KnotError, LaurentError,
    LinearAlgebraError, MarkovError, MonteCarloError, NumberTheoryError, OptimizationError,
    OuError, PoissonError, QueueingError, RiskError, StochasticError, Su11HyperbolicError,
    TdaError, TensorError, TransformError, WardropError, ZipError,
};
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::define_umbrella_error;
use math_scalars::{LinalgError, ScalarError};

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `pure_math` algorithms and foundational math errors.
    #[derive(Debug)]
    pub enum PureMathError {
        /// Evolutionary and game-theoretic solver error.
        GameTheory(GameTheoryError),
        /// Kelly criterion error.
        Kelly(KellyError),
        /// Markov process error.
        Markov(MarkovError),
        /// Monte Carlo, quasi-Monte Carlo, and bootstrap estimation error.
        MonteCarlo(MonteCarloError),
        /// Number theory error.
        NumberTheory(NumberTheoryError),
        /// Ornstein-Uhlenbeck process error.
        Ou(OuError),
        /// Homogeneous or inhomogeneous Poisson process error.
        Poisson(PoissonError),
        /// Birth-death queueing model error.
        Queueing(QueueingError),
        /// Statistical tail-risk, drawdown, and return-ratio error.
        Risk(RiskError),
        /// Topological data analysis error.
        Tda(TdaError),
        /// Zero-inflated Poisson regression error.
        Zip(ZipError),
        /// Amicable/sociable number theory error.
        Ambs(AmbsError),
        /// Numerical root-finding and analysis error.
        Analysis(AnalysisError),
        /// Artin braid group error.
        Braid(BraidError),
        /// Elliptic curve error.
        EllipticCurve(EllipticCurveError),
        /// Knot theory and skein invariant error.
        Knot(KnotError),
        /// Laurent polynomial exponent, span, or integer coefficient error.
        Laurent(LaurentError),
        /// Unified numerical evolution engine error.
        Evolution(EvolutionError),
        /// Prime-exponent FRACTRAN register machine error.
        Fractran(FractranError),
        /// Graph theory solver or interchange error.
        GraphTheory(GraphTheoryError),
        /// Wardrop congestion routing equilibrium error.
        Wardrop(WardropError),
        /// Hyperbolic geometry and geodesic billiard error.
        Hyperbolic(HyperbolicError),
        /// Intrinsic `SU(1,1)` hyperbolic geometry error.
        Su11Hyperbolic(Su11HyperbolicError),
        /// Numerical linear algebra error.
        LinearAlgebra(LinearAlgebraError),
        /// Mathematical optimization error.
        Optimization(OptimizationError),
        /// Stochastic simulation error.
        Stochastic(StochasticError),
        /// Tensor calculus error.
        Tensor(TensorError),
        /// Spectral transform error.
        Transform(TransformError),
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Foundational `math_scalars` error.
        Scalar(ScalarError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        EvalError => MathCommons(MathCommonsError),
        GlslError => MathCommons(MathCommonsError),
        LexError => MathCommons(MathCommonsError),
        ParseError => MathCommons(MathCommonsError),
        ArenaError => MathCommons(MathCommonsError),
        LinalgError => LinearAlgebra(LinearAlgebraError),
        ShaderEmitError => MathCommons(MathCommonsError),
        &'static str => Math(MathError),
    }
}
