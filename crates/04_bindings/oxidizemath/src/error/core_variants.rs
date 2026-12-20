macro_rules! with_core_error_variants {
    (io: { $($io:tt)* }) => {
        with_domain_error_variants! {
            io: { $($io)* },
            variants: {
                /// Foundational `#![no_std]` byte-arena error.
                Arena(ArenaError),
                /// Diagnostic bus emission error.
                #[cfg(feature = "std")]
                Diagnostic(DiagnosticError),
                /// Differential-equation and stochastic integrator engine error.
                Diffeq(DiffeqError),
                /// Kalman filter tracking error.
                Kalman(KalmanError),
                /// Partial differential equation and SPDE engine error.
                Pde(PdeError),
                /// Foundational `#![no_std]` probability, Bayesian inference, MCMC, and optimal transport engine error.
                Prob(ProbError),
                /// Foundational `#![no_std]` spectral and wavelet transform engine error.
                Spectral(SpectralError),
                /// AST evaluation error.
                #[cfg(feature = "alloc")]
                Eval(EvalError),
                /// Zero-allocation curve-fitting solver error.
                Fit(FitError),
                /// Zero-allocation optimal-control, DP, MFG, and Nash solver error.
                Opt(OptError),
                /// Foundational `#![no_std]` graph algorithms engine error.
                Graph(GraphError),
                /// AST-to-GLSL transpilation error.
                #[cfg(feature = "alloc")]
                Glsl(GlslError),
                /// Exact integer Bareiss determinant error.
                IntBareiss(IntBareissError),
                /// AST lexer error.
                #[cfg(feature = "alloc")]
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
                #[cfg(feature = "alloc")]
                Parse(ParseError),
                /// Quasi-Monte Carlo sequence configuration or slice length error.
                Qmc(QmcError),
                /// Bounded or scalar PRNG sampling error.
                Rng(RngError),
                /// AST-to-WGSL/GLSL shader emission error.
                #[cfg(feature = "alloc")]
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
            }
        }
    };
}
