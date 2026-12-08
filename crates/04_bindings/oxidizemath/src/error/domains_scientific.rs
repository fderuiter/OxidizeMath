//! Engineering, finance, medicine, biology, climate, epidemiology, and physics variants for [`crate::error::Error`].

macro_rules! facade_error_shard_domains_scientific {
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
                /// Engineering domain crate umbrella error.
                #[cfg(feature = "engineering")]
                EngineeringDomain(EngineeringDomainError),
                /// Battery degradation error.
                #[cfg(feature = "engineering")]
                Battery(BatteryError),
                /// CNC manufacturing and UART serial calculator error.
                #[cfg(feature = "engineering")]
                Hardware(HardwareError),
                /// Radar array estimation error.
                #[cfg(feature = "engineering")]
                Radar(RadarError),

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

                /// Epidemiology crate umbrella error.
                #[cfg(feature = "epidemiology")]
                EpidemiologyDomain(EpidemiologyDomainError),
                /// Deterministic compartmental epidemiology error.
                #[cfg(feature = "epidemiology")]
                Epidemiology(EpidemiologyError),
                /// Network epidemic model error.
                #[cfg(feature = "epidemiology")]
                NetworkModel(NetworkModelError),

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
            }
        }
    };
}
