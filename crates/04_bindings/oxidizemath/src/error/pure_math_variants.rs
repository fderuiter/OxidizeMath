//! Pure mathematics feature-gated variants for [`crate::error::Error`].

macro_rules! facade_error_shard_pure_math {
    (
        @chain [ $($rest:ident),* ]
        io: { $($io:tt)* },
        acc: { $($acc:tt)* }
    ) => {
        define_sharded_facade_error! {
            @chain [ $($rest),* ]
            io: { $($io)* },
            acc: {
                $($acc)*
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
    };
}
