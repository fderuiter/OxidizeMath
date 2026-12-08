use super::{
    ChaosError, DoseFluenceError, FluidError, GatingError, HighEnergyError, NuclearError,
    QuantumError, SandpileError, SolidStateError, StandardModelError, StatMechError,
};
use engine_diffeq::KalmanError;
use engine_linalg::LinalgError;
use engine_opt::error::{FitError, OptError};
use engine_spectral::SpectralError;
use math_commons::error::{
    ArenaError, EvalError, GlslError, LexError, MathCommonsError, MathError, ParseError,
    ShaderEmitError,
};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity, define_umbrella_error};
use pure_math::error::{
    AnalysisError, EvolutionError, GameTheoryError, LinearAlgebraError, MonteCarloError,
    OptimizationError, PureMathError, TensorError, TransformError,
};

impl Diagnostic for NuclearError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "NuclearError");
        visitor.record_display("description", self);
    }
}

define_umbrella_error! {
    /// Extensible crate-level umbrella error for `domain_physics` models and upstream math errors.
    #[derive(Debug)]
    pub enum PhysicsError {
        /// Nonlinear dynamics and chaos simulation error.
        Chaos(ChaosError),
        /// Radiation dose-fluence modeling error.
        DoseFluence(DoseFluenceError),
        /// Fluid dynamics modeling error.
        Fluid(FluidError),
        /// Respiratory beam gating state-machine error.
        Gating(GatingError),
        /// High-energy astrophysics and relativistic error.
        HighEnergy(HighEnergyError),
        /// Nuclear structure and reaction error.
        Nuclear(NuclearError),
        /// Hydrogenic orbital and quantum mechanics error.
        Quantum(QuantumError),
        /// Abelian sandpile lattice and Kirchhoff Bareiss error.
        Sandpile(SandpileError),
        /// Solid-state physics solver error.
        SolidState(SolidStateError),
        /// Particle physics Standard Model error.
        StandardModel(StandardModelError),
        /// Statistical mechanics error.
        StatMech(StatMechError),
        /// Foundational mathematical kernel error.
        Math(MathError),
        /// Foundational `math_commons` umbrella error.
        MathCommons(MathCommonsError),
        /// Foundational `#![no_std]` curve-fitting solver error.
        Fit(FitError),
        /// Foundational `#![no_std]` optimization, control, DP, MFG, and Nash engine error.
        Opt(OptError),
        /// Foundational `#![no_std]` linear algebra engine error.
        Linalg(LinalgError),
        /// Foundational `#![no_std]` differential-equation solver error.
        Diffeq(engine_diffeq::DiffeqError),
        /// Foundational `#![no_std]` Kalman filter tracking error.
        Kalman(KalmanError),
        /// Foundational `#![no_std]` partial-differential-equation solver error.
        Pde(engine_pde::PdeError),
        /// Foundational `#![no_std]` spectral FFT, CZT, STFT, and wavelet engine error.
        Spectral(SpectralError),
        /// Foundational `#![no_std]` symbolic DAG, polynomial, and reverse-AD tape error.
        Symbolic(engine_symbolic::SymbolicError),
        /// Upstream `pure_math` umbrella error.
        PureMath(PureMathError),
    }
    method_attrs: [#[verified_engine::verified]],
    transitive: {
        GameTheoryError => PureMath(PureMathError),
        EvolutionError => PureMath(PureMathError),
        AnalysisError => PureMath(PureMathError),
        LinearAlgebraError => PureMath(PureMathError),
        TransformError => PureMath(PureMathError),
        TensorError => PureMath(PureMathError),
        MonteCarloError => PureMath(PureMathError),
        OptimizationError => PureMath(PureMathError),
        ArenaError => MathCommons(MathCommonsError),
        ShaderEmitError => MathCommons(MathCommonsError),
        EvalError => MathCommons(MathCommonsError),
        GlslError => MathCommons(MathCommonsError),
        LexError => MathCommons(MathCommonsError),
        ParseError => MathCommons(MathCommonsError),
        &'static str => Math(MathError),
    }
}
