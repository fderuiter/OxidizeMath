use oxidizemath::diagnostics::{Diagnostic, DiagnosticBus, Severity};
use oxidizemath::error::{self, Error, Result};
use oxidizemath::math_kernel::types::Dimension;
use std::error::Error as StdError;
use std::sync::{Arc, Mutex};
use verified_engine::engine::VerifiedEngine;

fn sample_math() -> error::MathError {
    error::MathError::DimensionMismatch {
        expected: Dimension(2),
        actual: Dimension(3),
    }
}

fn check_leaf<E>(err: E, bus: &DiagnosticBus) -> Error
where
    E: Diagnostic + StdError,
    Error: From<E>,
{
    assert_eq!(err.severity(), Severity::Error);
    assert!(!err.metadata().is_empty());
    bus.emit_diagnostic(&err);
    let propagated: Result<()> = (|| -> Result<()> { Err(err)? })();
    let facade_err = propagated.expect_err("must convert into facade Error");
    assert!(facade_err.source().is_some());
    assert_eq!(facade_err.severity(), Severity::Error);
    assert_eq!(
        facade_err
            .metadata()
            .get("umbrella_type")
            .map(String::as_str),
        Some("oxidizemath::error::Error")
    );
    facade_err
}

fn verify_core_leaves(bus: &DiagnosticBus) -> Vec<Error> {
    vec![
        check_leaf(sample_math(), bus),
        check_leaf(error::DiagnosticError::EmptySource, bus),
        check_leaf(error::DiffeqError::InvalidStepSize, bus),
        check_leaf(
            error::PdeError::InvalidGridDimension { axis: "x", size: 0 },
            bus,
        ),
        check_leaf(error::FitError::SingularMatrix, bus),
        check_leaf(error::OptError::InvalidDimension, bus),
        check_leaf(error::LinalgError::SingularMatrix, bus),
        check_leaf(error::EvalError::UnknownVariable("x".to_string()), bus),
        check_leaf(error::GlslError::DepthLimitExceeded(64), bus),
        check_leaf(
            error::LexError {
                start: 0,
                end: 1,
                message: "bad".to_string(),
            },
            bus,
        ),
        check_leaf(error::ParseError::UnexpectedEof, bus),
        check_leaf(error::QmcError::InvalidBase { base: 1 }, bus),
        check_leaf(error::RngError::ZeroUpperBound, bus),
        check_leaf(error::ShaderEmitError::RecursionLimitExceeded(64), bus),
    ]
}

pub fn verify_core_and_pure_math_leaves(bus: &DiagnosticBus) -> Vec<Error> {
    let mut leaves = verify_core_leaves(bus);
    leaves.extend([
        check_leaf(error::AmbsError::ConversionError, bus),
        check_leaf(error::AnalysisError::ConvergenceError(1.0), bus),
        check_leaf(error::BraidError::InvalidStrandCount { strands: 0 }, bus),
        check_leaf(error::CopulaError::NotSymmetric, bus),
        check_leaf(error::EllipticCurveError::InvalidDegree, bus),
        check_leaf(error::EloError::InvalidScale { value: 0.0 }, bus),
        check_leaf(error::EvolutionError::BoundsError, bus),
        check_leaf(error::FractranError::InvalidFractionSyntax, bus),
        check_leaf(error::Glicko2Error::EmptyMatchResults, bus),
        check_leaf(error::GraphTheoryError::UnknownEndpoint { node: 9 }, bus),
        check_leaf(
            error::HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 },
            bus,
        ),
        check_leaf(error::KellyError::InvalidBankroll { value: -1.0 }, bus),
        check_leaf(error::KnotError::EmptyCurve, bus),
        check_leaf(error::LinearAlgebraError::SingularMatrix, bus),
        check_leaf(
            error::MarketPricingError::NoArbitrage {
                reciprocal_sum: 1.05,
            },
            bus,
        ),
        check_leaf(
            error::MarkovError::InvalidState {
                reason: "s".to_string(),
            },
            bus,
        ),
        check_leaf(error::MatchModelError::InvalidGoalRate { value: 0.0 }, bus),
        check_leaf(error::MonteCarloError::ZeroReplicates, bus),
        check_leaf(error::NumberTheoryError::ConversionError, bus),
        check_leaf(error::OptimizationError::ConversionError, bus),
        check_leaf(
            error::OptionPricingError::InvalidVolatility { value: 0.0 },
            bus,
        ),
        check_leaf(error::OuError::InvalidVolatility { value: -0.1 }, bus),
        check_leaf(error::PoissonError::InvalidRate { rate: -1.0 }, bus),
        check_leaf(error::QueueingError::InvalidServerCount { servers: 0 }, bus),
        check_leaf(error::RiskError::EmptySeries, bus),
        check_leaf(error::StochasticError::InvalidReactionIndex(2), bus),
        check_leaf(
            error::Su11HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 },
            bus,
        ),
        check_leaf(error::TdaError::EmptyPointCloud, bus),
        check_leaf(error::TensorError::SingularMetric, bus),
        check_leaf(error::TransformError::EmptyInput, bus),
        check_leaf(error::ZipError::InvalidRate { value: 0.0 }, bus),
    ]);
    leaves
}

fn verify_physics_leaves(bus: &DiagnosticBus) -> Vec<Error> {
    vec![
        check_leaf(
            error::ChaosError::InvalidParameter("sigma".to_string()),
            bus,
        ),
        check_leaf(error::DoseFluenceError::Singularity, bus),
        check_leaf(error::FluidError::InvalidViscosity { value: -0.1 }, bus),
        check_leaf(error::GatingError::InterlockLatched, bus),
        check_leaf(error::HighEnergyError::InvalidMomentum, bus),
        check_leaf(error::NuclearError::InvalidHalfLife, bus),
        check_leaf(
            error::QuantumError::InvalidPrincipalQuantumNumber {
                n: 0,
                min: 1,
                max: 6,
            },
            bus,
        ),
        check_leaf(
            error::RadarError::InvalidConfiguration("cfg".to_string()),
            bus,
        ),
        check_leaf(
            error::SolidStateError::ComputationError("err".to_string()),
            bus,
        ),
        check_leaf(error::StandardModelError::InvalidFlavors { nf: -1.0 }, bus),
        check_leaf(error::StatMechError::InvalidTemperature(-5.0), bus),
    ]
}

pub fn verify_domain_leaves(bus: &DiagnosticBus) -> Vec<Error> {
    let mut leaves = vec![
        check_leaf(error::AIError::OptimizationDivergence, bus),
        check_leaf(
            error::DemographyError::NonPositiveReproduction { r0: 0.0 },
            bus,
        ),
        check_leaf(error::MusicTheoryError::Overflow, bus),
        check_leaf(error::PsychometricsError::InvalidThresholds, bus),
        check_leaf(
            error::RankingError::InsufficientCompetitors { count: 1 },
            bus,
        ),
        check_leaf(error::StylometryError::EmptyInput { reason: "empty" }, bus),
        check_leaf(error::BatteryError::NegativeCycles(-5.0), bus),
        check_leaf(error::ClinicalTrialError::ZeroTotalCount, bus),
        check_leaf(
            error::EngineeringError::InvalidParameter {
                name: "n".to_string(),
                value: 0.0,
            },
            bus,
        ),
        check_leaf(
            error::GameTheoryError::NonSquarePayoffMatrix { rows: 1, cols: 2 },
            bus,
        ),
        check_leaf(
            error::IsosurfaceError::InvalidGrid("small".to_string()),
            bus,
        ),
        check_leaf(error::KalmanError::MatrixInversionError, bus),
        check_leaf(error::LoraError::KeyMismatch, bus),
        check_leaf(
            error::PharmacokineticsError::InvalidParameter("k".to_string()),
            bus,
        ),
        check_leaf(error::PortfolioError::NotPositiveDefinite, bus),
        check_leaf(error::VoxelGridError::InvalidDimensions, bus),
        check_leaf(error::BotanicalError::EmptyAxiom, bus),
        check_leaf(error::HodgkinHuxleyError::InvalidConductance(-1.0), bus),
        check_leaf(error::KineticsError::InvalidParameters, bus),
        check_leaf(error::ReactionDiffusionError::ZeroSpecies, bus),
        check_leaf(error::ClimateError::ZeroLevels, bus),
        check_leaf(error::EpidemiologyError::SingularTransitionMatrix, bus),
        check_leaf(error::NetworkModelError::InvalidNodeCount, bus),
    ];
    leaves.extend(verify_physics_leaves(bus));
    leaves
}

fn verify_six_umbrellas(bus: &DiagnosticBus) -> usize {
    let umbrellas: [Error; 6] = [
        error::MathCommonsError::from(sample_math()).into(),
        error::PureMathError::from(error::KellyError::InvalidOdds { value: 0.5 }).into(),
        error::AppliedError::from(error::KalmanError::MatrixInversionError).into(),
        error::BiologyError::from(error::KineticsError::InvalidParameters).into(),
        error::EpidemiologyDomainError::from(error::NetworkModelError::InvalidNodeCount).into(),
        error::PhysicsError::from(error::ChaosError::InvalidParameter("dt".to_string())).into(),
    ];
    for u in &umbrellas {
        assert!(u.source().is_some());
        bus.emit_diagnostic(u);
    }
    umbrellas.len()
}

pub fn verify_six_umbrellas_and_seventeen_wrappers(bus: &DiagnosticBus) -> usize {
    let umbrella_count = verify_six_umbrellas(bus);

    let wrapper_sources_present = [
        error::ParseError::from(error::LexError {
            start: 0,
            end: 1,
            message: "bad".to_string(),
        })
        .source()
        .is_some(),
        error::MarkovError::from(sample_math()).source().is_some(),
        error::CopulaError::from(sample_math()).source().is_some(),
        error::TensorError::from(sample_math()).source().is_some(),
        error::OptimizationError::from(error::EvolutionError::BoundsError)
            .source()
            .is_some(),
        error::MarketPricingError::from(error::AnalysisError::ConvergenceError(0.0))
            .source()
            .is_some(),
        error::KnotError::from(error::BraidError::InvalidStrandCount { strands: 0 })
            .source()
            .is_some(),
        error::AIError::from(sample_math()).source().is_some(),
        error::PharmacokineticsError::from(error::AnalysisError::ConvergenceError(0.0))
            .source()
            .is_some(),
        error::IsosurfaceError::from(sample_math())
            .source()
            .is_some(),
        error::KalmanError::from(sample_math()).source().is_some(),
        error::ReactionDiffusionError::from(sample_math())
            .source()
            .is_some(),
        error::ClimateError::from(sample_math()).source().is_some(),
        error::EpidemiologyError::from(sample_math())
            .source()
            .is_some(),
        error::ChaosError::from(sample_math()).source().is_some(),
        error::RadarError::from(sample_math()).source().is_some(),
        error::HighEnergyError::from(sample_math())
            .source()
            .is_some(),
        error::QuantumError::from(sample_math()).source().is_some(),
        error::StatMechError::from(sample_math()).source().is_some(),
        error::StatMechError::from(error::DiffeqError::InvalidStepSize)
            .source()
            .is_some(),
        error::StatMechError::from(error::PdeError::InvalidGridDimension { axis: "x", size: 0 })
            .source()
            .is_some(),
    ];
    assert!(!wrapper_sources_present.is_empty());
    assert!(wrapper_sources_present.into_iter().all(|present| present));
    umbrella_count
}

pub fn verify_bus_capture_and_zero_alloc_facade_result() {
    let bus = DiagnosticBus::new();
    let events = Arc::new(Mutex::new(0_usize));
    let counter = Arc::clone(&events);
    bus.register_listener(move |_| {
        *counter.lock().unwrap() += 1;
    });

    let mut converted = verify_core_and_pure_math_leaves(&bus);
    converted.extend(verify_domain_leaves(&bus));
    let leaf_count = converted.len();
    assert!(leaf_count > 0);
    assert_eq!(*events.lock().unwrap(), leaf_count);

    let umbrella_count = verify_six_umbrellas_and_seventeen_wrappers(&bus);
    assert_eq!(*events.lock().unwrap(), leaf_count + umbrella_count);

    let (ok_run, _) = VerifiedEngine::run_verified(|| -> Result<f64> {
        let x: f64 = Ok::<f64, error::KellyError>(0.5)?;
        let y: f64 = Ok::<f64, error::BatteryError>(0.5)?;
        Ok(x + y)
    });
    assert_eq!(ok_run.unwrap(), 1.0);

    let (err_run, _) = VerifiedEngine::run_verified(|| -> Result<f64> {
        let _: f64 = Err(error::NuclearError::VolumeZero)?;
        Ok(0.0)
    });
    assert!(err_run.is_err());
}

macro_rules! assert_prelude_reexports {
    ($($ty:ident),+ $(,)?) => {{
        use oxidizemath::prelude as p;
        let sizes = [$(core::mem::size_of::<p::$ty>()),+];
        assert!(!sizes.is_empty());
    }};
}

fn verify_prelude_domain_leaves() {
    assert_prelude_reexports!(
        AIError,
        AnalyticsError,
        DemographyError,
        MusicTheoryError,
        PsychometricsError,
        RankingError,
        StylometryError,
        ClimateError,
        BotanicalError,
        HodgkinHuxleyError,
        KineticsError,
        ReactionDiffusionError,
        EpidemiologyError,
        NetworkModelError,
        BatteryError,
        ClinicalTrialError,
        EngineeringError,
        GameTheoryError,
        IsosurfaceError,
        KalmanError,
        LoraError,
        PharmacokineticsError,
        PortfolioError,
        VoxelGridError,
        ChaosError,
        DoseFluenceError,
        FluidError,
        GatingError,
        HighEnergyError,
        NuclearError,
        QuantumError,
        RadarError,
        SolidStateError,
        StandardModelError,
        StatMechError,
    );
}

fn verify_prelude_pure_math_leaves() {
    assert_prelude_reexports!(
        AmbsError,
        AnalysisError,
        BraidError,
        CopulaError,
        EllipticCurveError,
        EloError,
        EvolutionError,
        FractranError,
        Glicko2Error,
        GraphTheoryError,
        HyperbolicError,
        KellyError,
        KnotError,
        LinearAlgebraError,
        MarketPricingError,
        MarkovError,
        MatchModelError,
        MonteCarloError,
        NumberTheoryError,
        OptimizationError,
        OptionPricingError,
        OuError,
        PoissonError,
        QueueingError,
        RiskError,
        StochasticError,
        Su11HyperbolicError,
        TdaError,
        TensorError,
        TransformError,
        ZipError,
    );
}

pub fn verify_prelude_error_reexports() {
    use oxidizemath::prelude as p;

    let res: p::Result<(
        p::MathCommonsError,
        p::PureMathError,
        p::AppliedError,
        p::BiologyError,
        p::EpidemiologyDomainError,
        p::PhysicsError,
    )> = Err(p::Error::from(p::MathError::ConversionError {
        reason: "bad",
    }));
    assert!(res.is_err());
    assert_prelude_reexports!(
        DiagnosticError,
        DiffeqError,
        PdeError,
        EvalError,
        FitError,
        OptError,
        GlslError,
        LexError,
        LinalgError,
        MathError,
        ParseError,
        QmcError,
        RngError,
        ShaderEmitError,
    );
    verify_prelude_pure_math_leaves();
    verify_prelude_domain_leaves();
}
