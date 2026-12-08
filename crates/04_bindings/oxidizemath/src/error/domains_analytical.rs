//! Analytical, AI, CS, economics, and operations research variants for [`crate::error::Error`].

macro_rules! facade_error_shard_domains_analytical {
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
            }
        }
    };
}
