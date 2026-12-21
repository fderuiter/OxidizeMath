macro_rules! with_domain_error_variants {
    (
        io: { $($io:tt)* },
        variants: { $($prev:tt)* }
    ) => {
        define_facade_error! {
            io: { $($io)* },
            variants: {
                $($prev)*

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

                /// Medical physics crate umbrella error.
                #[cfg(feature = "medical_physics")]
                MedicalPhysics(MedicalPhysicsError),
                /// Radiation dose-fluence modeling error.
                #[cfg(feature = "medical_physics")]
                DoseFluence(DoseFluenceError),
                /// Respiratory beam gating error.
                #[cfg(feature = "medical_physics")]
                Gating(GatingError),
                /// Magnetic resonance imaging (MRI) spin dynamics and polarization error.
                #[cfg(feature = "medical_physics")]
                Mri(MriError),

                /// Physics crate umbrella error.
                #[cfg(feature = "physics")]
                Physics(PhysicsError),
                /// Chaos and nonlinear dynamics error.
                #[cfg(feature = "physics")]
                Chaos(ChaosError),
                /// Fluid dynamics modeling error.
                #[cfg(feature = "physics")]
                Fluid(FluidError),
                /// Radar array estimation error.
                #[cfg(feature = "engineering")]
                Radar(RadarError),
                /// Abelian sandpile lattice and group error.
                #[cfg(feature = "physics")]
                Sandpile(SandpileError),
                /// Statistical mechanics error.
                #[cfg(feature = "physics")]
                StatMech(StatMechError),
                /// Volumetric solid mesh post-processing error.
                #[cfg(feature = "physics")]
                VolumetricMesh(VolumetricMeshError),
                /// Volumetric WGSL compute/fragment shader emission error.
                #[cfg(feature = "physics")]
                VolumetricWgsl(VolumetricWgslError),

                /// Quantum physics crate umbrella error.
                #[cfg(feature = "quantum")]
                QuantumDomain(QuantumDomainError),
                /// High-energy astrophysics error.
                #[cfg(feature = "quantum")]
                HighEnergy(HighEnergyError),
                /// Nuclear physics error.
                #[cfg(feature = "quantum")]
                Nuclear(NuclearError),
                /// Quantum mechanics and hydrogenic orbital error.
                #[cfg(feature = "quantum")]
                Quantum(QuantumError),
                /// Solid-state physics solver error.
                #[cfg(feature = "quantum")]
                SolidState(SolidStateError),
                /// Particle physics Standard Model error.
                #[cfg(feature = "quantum")]
                StandardModel(StandardModelError),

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
                /// Markov CSV/JSON interchange import error.
                #[cfg(feature = "pure_math")]
                MarkovIo(MarkovIoError),
                /// Watertight parametric surface manifold mesh export error.
                #[cfg(feature = "pure_math")]
                MeshExport(MeshExportError),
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
                /// Point-cloud CSV/TSV/JSON import or persistence export error.
                #[cfg(feature = "pure_math")]
                PointCloudIo(PointCloudIoError),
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
