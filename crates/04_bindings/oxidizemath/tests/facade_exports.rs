//! Integration tests for facade exports.
#[global_allocator]
static ALLOCATOR: oxidizemath::verified_engine::allocator::VerifiedAllocator =
    oxidizemath::verified_engine::allocator::VerifiedAllocator;

#[cfg(all(
    feature = "pure_math",
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "engineering",
    feature = "epidemiology",
    feature = "finance",
    feature = "medicine",
    feature = "physics"
))]
#[path = "facade_exports/umbrella_checks.rs"]
mod umbrella_checks;

#[cfg(feature = "engineering")]
#[path = "facade_exports/engineering_checks.rs"]
mod engineering_checks;

#[cfg(feature = "finance")]
#[path = "facade_exports/kelly_checks.rs"]
mod kelly_checks;

fn assert_core_error_and_prelude_exports() {
    use oxidizemath::diagnostics::{Diagnostic, DiagnosticBus, Severity};
    use oxidizemath::error::{
        DiagnosticError, DiffeqError, Error, EvalError, FitError, GlslError, LexError,
        MathCommonsError, MathError, MathResult, ParseError, PdeError, Result,
    };
    use oxidizemath::math_kernel::types::Dimension;
    use oxidizemath::prelude as p;

    let err = MathError::DimensionMismatch {
        expected: Dimension(3),
        actual: Dimension(2),
    };
    let res: MathResult<f64> = Err(err);
    assert!(res.is_err());
    assert_eq!(Diagnostic::severity(&err), Severity::Error);
    assert_eq!(p::Diagnostic::severity(&err), p::Severity::Error);

    let bus = DiagnosticBus::new();
    let facade_res: Result<()> = Err(EvalError::UnknownVariable("x".to_string()).into());
    let lex = LexError {
        start: 0,
        end: 1,
        message: "bad".to_string(),
    };
    let prelude_res: p::Result<()> = Err(p::Error::from(lex.clone()));
    assert!(facade_res.is_err() && prelude_res.is_err());
    bus.emit_diagnostic(&p::MathCommonsError::from(p::ParseError::UnexpectedEof));
    let (_e, _g, _l): (p::EvalError, p::GlslError, p::LexError) = (
        EvalError::UnknownVariable("x".into()),
        GlslError::DepthLimitExceeded(64),
        lex,
    );
    let (_u, _m): (MathCommonsError, p::MathError) = (p::MathCommonsError::from(err), err);
    let _err_ty: Error = ParseError::UnexpectedEof.into();
    let _fit_ty: Error = FitError::SingularMatrix.into();
    let _diag_ty: Error = DiagnosticError::EmptySource.into();
    let _diffeq_ty: Error = DiffeqError::InvalidStepSize.into();
    let _pde_ty: Error = PdeError::InvalidGridDimension { axis: "x", size: 0 }.into();
}

#[test]
fn core_only_facade_exports_work_without_domain_features() {
    use oxidizemath::ast::{Complex64, parse};
    use oxidizemath::constants::C;
    use oxidizemath::prelude::{NonNegativeFloat, PositiveFloat, UnitInterval};
    use oxidizemath::primitives::PositiveFloat as DirectPositiveFloat;
    use oxidizemath::registry::TOLERANCE_STANDARD;
    use oxidizemath::wigner::ClebschGordan;

    let pos = PositiveFloat::new(1.5).expect("valid positive float");
    let direct_pos = DirectPositiveFloat::new(1.5).expect("valid direct positive float");
    assert_eq!(pos, direct_pos);
    assert_eq!(NonNegativeFloat::new(0.0).unwrap().value(), 0.0);
    assert_eq!(UnitInterval::new(0.25).unwrap().value(), 0.25);

    let expr = parse("x + 1").expect("valid AST expression");
    assert!(!format!("{expr:?}").is_empty());
    assert_eq!(Complex64::new(1.0, -1.0).re, 1.0);
    assert_eq!(C, 299_792_458.0);
    assert_eq!(TOLERANCE_STANDARD, 1e-9);
    assert_core_error_and_prelude_exports();

    let cg = ClebschGordan {
        tj1: 3,
        tm1: -1,
        tj2: 2,
        tm2: 2,
        tj12: 5,
        tm12: 1,
    };
    assert!((cg.value() - (0.3_f64).sqrt()).abs() < 1e-6);
}

#[test]
fn default_headless_curve_fitting_and_poi_solvers_work_without_gui_deps() {
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::error::FitError;
    use oxidizemath::fit::{FitModel, fit_model, fit_polynomial, levenberg_marquardt};
    use oxidizemath::poi::{
        closest_threshold_crossing, detect_local_extrema, intersect_polylines, parabolic_vertex,
    };
    use oxidizemath::prelude::{FitError as PreludeFitError, FitModel as PreludeFitModel};

    let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
    let ys = [1.0, 0.0, 1.0, 4.0, 9.0];
    let paired = (&xs[..], &ys[..]);

    let quad = fit_model(&paired, PreludeFitModel::Quadratic, false).expect("quadratic fit");
    assert_eq!(quad.fit_model, FitModel::Quadratic);
    assert!((quad.eval(1.0)).abs() < 1e-9);
    assert_eq!(
        fit_polynomial(&paired, 5),
        Err(FitError::UnsupportedDegree { degree: 5 })
    );

    let fit_err: PreludeFitError = FitError::SingularMatrix;
    assert_eq!(fit_err.severity(), Severity::Error);

    let lm = levenberg_marquardt(&paired, &[0.5, 0.5], |x, p| {
        let d = x - p[0];
        (d * d + p[1], [-2.0 * d, 1.0, 0.0, 0.0])
    })
    .expect("lm quadratic vertex");
    assert!((lm[0] - 1.0).abs() < 1e-6);

    assert_eq!(
        parabolic_vertex([0.0, 1.0], [1.0, 0.0], [2.0, 1.0]),
        [1.0, 0.0]
    );
    assert_eq!(detect_local_extrema(&paired).len(), 1);
    assert!(closest_threshold_crossing(&paired, 2.5, 2.5).is_some());
    assert_eq!(
        intersect_polylines(&paired, &[[0.0, 2.0], [4.0, 2.0]], [0.0, 4.0]).len(),
        1
    );
}

#[cfg(feature = "pure_math")]
fn assert_pure_math_twenty_one_errors() {
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::error as e;
    use oxidizemath::prelude::PureMathError as PreludePureMathError;
    use oxidizemath::pure_math::error as inner_error;

    let umbrella: PreludePureMathError = e::AmbsError::ModuloError.into();
    let _facade: e::Error = e::PureMathError::from(e::LinearAlgebraError::DimensionMismatch).into();
    let severities = [
        e::NumberTheoryError::ModuloError.severity(),
        e::KellyError::InvalidOdds { value: 0.5 }.severity(),
        e::MarkovError::InvalidProbability { value: -0.1 }.severity(),
        e::MonteCarloError::ZeroReplicates.severity(),
        e::OuError::InvalidTimeStep { value: 0.0 }.severity(),
        e::PoissonError::InvalidRate { rate: 0.0 }.severity(),
        e::QueueingError::InvalidServerCount { servers: 0 }.severity(),
        e::RiskError::EmptySeries.severity(),
        e::ZipError::InvalidCount { value: -1.0 }.severity(),
        e::TdaError::EmptyPointCloud.severity(),
        e::GraphTheoryError::UnknownEndpoint { node: 7 }.severity(),
        e::MatchModelError::InvalidGoalRate { value: 0.0 }.severity(),
        e::AnalysisError::ConvergenceError(0.0).severity(),
        e::BraidError::InvalidStrandCount { strands: 0 }.severity(),
        e::EllipticCurveError::InvalidDegree.severity(),
        e::KnotError::EmptyCurve.severity(),
        e::EvolutionError::InvalidState.severity(),
        e::FractranError::InvalidFractionSyntax.severity(),
        e::HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 }.severity(),
        e::Su11HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 }.severity(),
        e::OptimizationError::ConversionError.severity(),
        e::StochasticError::InvalidReactionIndex(1).severity(),
        e::TensorError::IndexOutOfBounds.severity(),
        e::TransformError::InvalidDimension.severity(),
        inner_error::NumberTheoryError::ModuloError.severity(),
        umbrella.severity(),
    ];
    assert!(severities.iter().all(|s| *s == Severity::Error));
}

#[cfg(feature = "pure_math")]
#[test]
fn pure_math_facade_exports_containers_third_party_types_and_all_twenty_one_errors() {
    use oxidizemath::math_types::{Float, IBig, Integer, Rational};
    use oxidizemath::mesh::{Mesh, Point3D};
    use oxidizemath::nalgebra::{DMatrix, DVector};
    use oxidizemath::num_complex::Complex;
    use oxidizemath::petgraph::Graph;
    use oxidizemath::prelude::{
        DMatrix as PreludeMatrix, Integer as PreludeInteger, Mesh as PreludeMesh, OxidizeRng,
    };
    use oxidizemath::pure_math::statistics::markov::ToPrimitive;
    use oxidizemath::rand::RngCore;

    assert_eq!(Integer::from(42), PreludeInteger::from(IBig::from(42)));
    assert_eq!(42_i64.to_usize(), Some(42));
    assert_eq!(Float::with_val(53, 2.5).round(), 3.0);
    assert_eq!(
        Rational::from((3, 4)).numer() / Rational::from((3, 4)).denom(),
        0.75
    );

    let mut mesh = Mesh::default();
    mesh.vertices.push(Point3D::new(0.0, 1.0, 2.0));
    let lap = oxidizemath::prelude::CotangentLaplacian::from_mesh(&mesh);
    assert_eq!(lap.num_vertices(), 1);
    let prelude_mesh: PreludeMesh = mesh;
    assert_eq!(prelude_mesh.vertices.len(), 1);
    let _sample = RngCore::next_u32(&mut OxidizeRng::new(7));

    let mat = DMatrix::<f64>::identity(2, 2);
    let prod: DVector<f64> = &mat * DVector::<f64>::from_element(2, 3.0);
    assert_eq!(prod[0], 3.0);
    let _pmat: PreludeMatrix<f64> = mat;
    assert_eq!(Complex::new(2.0_f64, 3.0_f64).im, 3.0);

    let mut g: Graph<&str, f64> = Graph::new();
    let (a, b) = (g.add_node("a"), g.add_node("b"));
    g.add_edge(a, b, 1.0);
    assert_eq!(g.node_count(), 2);
    let dc =
        oxidizemath::pure_math::statistics::match_models::DixonColesParams::new(1.35, 1.15, -0.13)
            .expect("valid Dixon-Coles params");
    assert!(dc.default_grid().expect("valid score grid").prob(0, 0) > 0.09);
    assert_pure_math_twenty_one_errors();

    let graph_err = oxidizemath::prelude::GraphTheoryError::UnknownEndpoint { node: 7 };
    let facade_graph_err: oxidizemath::prelude::Error = graph_err.clone().into();
    assert_eq!(facade_graph_err.to_string(), graph_err.to_string());
}

#[cfg(feature = "ai")]
#[test]
fn ai_facade_exports_adam_and_ai_error_without_internal_crate_imports() {
    use oxidizemath::ai::error::AIError as InnerAIError;
    use oxidizemath::ai::optimization::{
        Adam, GenericAdam, GenericOptimizer, ParamType, mean_squared_error,
    };
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::prelude::{AIError, DMatrix, DVector, Error, PositiveFloat};

    let lr = PositiveFloat::new(0.01).expect("valid learning rate");
    let mut opt: Adam<f64> = Adam::new(lr.value()).expect("valid Adam");
    let mut weights = DMatrix::from_element(2, 2, 1.0_f64);
    let grads = DMatrix::from_element(2, 2, 0.1_f64);
    opt.update_matrix((0, ParamType::Weight), &mut weights, &grads)
        .expect("valid Adam update");
    assert!(weights[(0, 0)] < 1.0);

    let _generic: GenericAdam<f64, usize> =
        GenericAdam::new(lr.value()).expect("valid GenericAdam");
    let y_pred = DVector::from_vec(vec![1.0_f64, 2.0]);
    let y_true = DVector::from_vec(vec![1.0_f64, 1.0]);
    let mse = mean_squared_error(&y_pred, &y_true).expect("valid MSE");
    assert!((mse - 0.5).abs() < 1e-12);

    let e1 = AIError::OptimizationDivergence;
    let e2 = InnerAIError::UninitializedState {
        name: "m".to_string(),
    };
    assert_eq!(e1.severity(), Severity::Error);
    assert_eq!(e2.severity(), Severity::Error);
    let _facade: Error = e1.into();
}

#[cfg(feature = "applied")]
#[test]
fn applied_facade_exports_errors_and_umbrella() {
    use oxidizemath::applied::error as inner_error;
    use oxidizemath::applied::game_theory::mechanism_design::{ContinuousCDF, Distribution};
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::error::{
        AppliedError, Error, GameTheoryError, IsosurfaceError, KalmanError, VoxelGridError,
    };

    let dist =
        oxidizemath::applied::game_theory::mechanism_design::distribution::Uniform::new(0.0, 1.0)
            .expect("valid uniform");
    assert!((dist.cdf(0.5) - 0.5).abs() < 1e-12);
    assert!((dist.mean().unwrap() - 0.5).abs() < 1e-12);

    let umbrella = AppliedError::from(VoxelGridError::InvalidDimensions);
    let _facade: Error = umbrella.into();
    let severities = [
        GameTheoryError::NonSquarePayoffMatrix { rows: 2, cols: 3 }.severity(),
        IsosurfaceError::InvalidGrid("too small".to_string()).severity(),
        KalmanError::MatrixInversionError.severity(),
        VoxelGridError::DataSizeMismatch.severity(),
        inner_error::VoxelGridError::InvalidDimensions.severity(),
    ];
    assert!(severities.iter().all(|s| *s == Severity::Error));
}

#[cfg(feature = "finance")]
#[test]
fn finance_facade_exports_errors_and_solvers() {
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::error::{
        CopulaError, EloError, Error, FinanceError, Glicko2Error, MarketPricingError,
        OptionPricingError, PortfolioError,
    };
    use oxidizemath::finance::portfolio::{PortfolioSpec, long_only_tangency};

    let r = oxidizemath::pure_math::statistics::elo::EloRating::default();
    assert_eq!(r.value(), 1500.0);
    let _facade: Error = FinanceError::from(PortfolioError::NotPositiveDefinite).into();
    let severities = [
        CopulaError::NotSymmetric.severity(),
        EloError::InvalidScale { value: 0.0 }.severity(),
        Glicko2Error::EmptyMatchResults.severity(),
        MarketPricingError::NoArbitrage {
            reciprocal_sum: 1.05,
        }
        .severity(),
        OptionPricingError::InvalidVolatility { value: 0.0 }.severity(),
        PortfolioError::NotPositiveDefinite.severity(),
    ];
    assert!(severities.iter().all(|s| *s == Severity::Error));
    let spec =
        PortfolioSpec::from_upper_correlations(&[0.10, 0.06], &[0.18, 0.10], &[0.2]).unwrap();
    assert!(long_only_tangency(&spec, 0.02).unwrap().sharpe_ratio > 0.0);
    kelly_checks::assert_kelly_validation_and_ruin_exports();
    kelly_checks::assert_portfolio_kelly_tail_risk_copula_and_bsm();
}

#[cfg(feature = "medicine")]
#[test]
fn medicine_facade_exports_errors_and_umbrella() {
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::error::{
        ClinicalTrialError, EngineeringError, Error, MedicineError, PharmacokineticsError,
    };

    let _facade: Error = MedicineError::from(ClinicalTrialError::ZeroTotalCount).into();
    let severities = [
        ClinicalTrialError::ZeroTotalCount.severity(),
        EngineeringError::InvalidParameter {
            name: "bits".to_string(),
            value: 0.0,
        }
        .severity(),
        PharmacokineticsError::InvalidParameter("v".to_string()).severity(),
    ];
    assert!(severities.iter().all(|s| *s == Severity::Error));
}

#[cfg(feature = "engineering")]
#[test]
fn engineering_facade_exports_radar_battery_hardware_and_umbrella() {
    engineering_checks::assert_engineering_facade_exports();
}

#[cfg(feature = "biology")]
#[test]
fn biology_facade_exports_all_four_errors_and_botanical_submodules() {
    use oxidizemath::biology::error::HodgkinHuxleyError as InnerHhError;
    use oxidizemath::biology::lsystem::BotanicalLSystemPreset;
    use oxidizemath::biology::phyllotaxis::{GOLDEN_ANGLE_RAD, VogelPhyllotaxisEngine};
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::error::{
        BiologyError, BotanicalError, Error, HodgkinHuxleyError, KineticsError,
        ReactionDiffusionError,
    };

    let e1 = HodgkinHuxleyError::InvalidGatingVariable(1.5);
    let e2 = InnerHhError::InvalidConductance(-0.2);
    let e3 = KineticsError::NegativeSubstrateConcentration;
    let e4 = ReactionDiffusionError::ZeroGridSize;
    let e5 = BotanicalError::EmptyAxiom;
    assert_eq!(e1.severity(), Severity::Error);
    assert_eq!(e2.severity(), Severity::Error);
    assert_eq!(e3.severity(), Severity::Error);
    assert_eq!(e4.severity(), Severity::Error);
    assert_eq!(e5.severity(), Severity::Error);
    let _facade: Error = BiologyError::from(e5).into();

    let vogel = VogelPhyllotaxisEngine::new(89, GOLDEN_ANGLE_RAD, 1.0).expect("valid Vogel");
    assert!(vogel.analysis().is_fibonacci_pair);
    let (_grammar, _cfg) = BotanicalLSystemPreset::HerbaceousShoot
        .build_grammar(25.0, 0.78, 0.68)
        .expect("valid L-system grammar");

    use oxidizemath::biology::morphogenesis::{
        DiffusionCoeff, FusedEulerSolver, GrayScottKinetics, ReactionKinetics, TuringSystem,
    };
    use oxidizemath::math_kernel::types::{Dimension, StepSize};
    let gs = GrayScottKinetics::coral();
    assert_eq!(gs.reaction([1.0, 0.0]), [0.0, 0.0]);
    let (subs, sub_dt) = FusedEulerSolver::cfl_substeps_2d(0.05, 1.0, 1.0, 100.0, 64);
    assert!(subs >= 25 && sub_dt <= FusedEulerSolver::cfl_dt_2d(1.0, 1.0, 100.0) + 1e-15);
    let mut turing = TuringSystem::new(
        Dimension(8),
        DiffusionCoeff(0.16),
        DiffusionCoeff(0.08),
        StepSize(1.0),
    );
    turing.u_mut().fill(1.0);
    turing.step_with_kinetics(&gs, 0.5);
    assert!((turing.u()[4] - 1.0).abs() < 1e-12);
}

#[cfg(feature = "climate")]
#[test]
fn climate_facade_exports_error_module_and_cera_types() {
    use oxidizemath::climate::cera::{Cera, CeraConfig};
    use oxidizemath::climate::error::ClimateError as InnerClimateError;
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::error::{ClimateError, Error, MathError};

    let cfg = CeraConfig {
        learning_rate: 1e-3,
        lambda_pred: 1.0,
        lambda_emd: 0.1,
        epochs: 2,
        batch_size: 4,
        in_channels: 3,
        latent_channels: 2,
        aligned_channels: 4,
        num_levels: 5,
        output_size: 2,
    };
    let Err(err) = Cera::new(cfg) else {
        panic!("expected aligned_channels > latent_channels error");
    };
    let inner: InnerClimateError = err.clone();
    assert_eq!(inner.severity(), Severity::Error);
    assert!(!err.to_string().contains('{'));
    let converted = ClimateError::from(MathError::OutOfBounds {
        value: 1.5,
        min: 0.0,
        max: 1.0,
    });
    assert_eq!(converted.severity(), Severity::Error);
    let _facade: Error = err.into();
}

#[cfg(feature = "epidemiology")]
#[test]
fn epidemiology_facade_exports_both_errors_and_umbrella() {
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::epidemiology::error::EpidemiologyError as InnerEpiError;
    use oxidizemath::error::{
        EpidemiologyDomainError, EpidemiologyError, Error, NetworkModelError,
    };

    let e1 = EpidemiologyError::SingularTransitionMatrix;
    let e2 = InnerEpiError::MissingParameter {
        name: "beta".to_string(),
    };
    let e3 = NetworkModelError::InvalidParameters;
    assert_eq!(e1.severity(), Severity::Error);
    assert_eq!(e2.severity(), Severity::Error);
    assert_eq!(e3.severity(), Severity::Error);
    let _facade: Error = EpidemiologyDomainError::from(e3).into();
}

#[cfg(feature = "physics")]
#[test]
fn physics_facade_exports_all_ten_physics_errors_and_umbrella() {
    use oxidizemath::diagnostics::{Diagnostic, Severity};
    use oxidizemath::error::{
        ChaosError, DoseFluenceError, Error, FluidError, GatingError, HighEnergyError,
        NuclearError, PhysicsError, QuantumError, SandpileError, SolidStateError,
        StandardModelError, StatMechError,
    };
    use oxidizemath::physics::error as inner_error;

    let _facade: Error = PhysicsError::from(NuclearError::VolumeZero).into();
    let severities = [
        ChaosError::InvalidParameter("dt".to_string()).severity(),
        DoseFluenceError::Singularity.severity(),
        FluidError::InvalidDensity { value: 0.0 }.severity(),
        GatingError::NotInterlocked.severity(),
        HighEnergyError::InvalidMomentum.severity(),
        NuclearError::InvalidVelocity.severity(),
        QuantumError::InvalidPrincipalQuantumNumber {
            n: 0,
            min: 1,
            max: 6,
        }
        .severity(),
        SandpileError::InvalidDimensions {
            width: 0,
            height: 8,
            max_dim: 128,
        }
        .severity(),
        SolidStateError::InvalidParameter("gap".to_string()).severity(),
        StandardModelError::LandauPole { scale: 1e12 }.severity(),
        StatMechError::InvalidTemperature(-1.0).severity(),
        inner_error::DoseFluenceError::NegativeRadius.severity(),
    ];
    assert!(severities.iter().all(|s| *s == Severity::Error));
}

#[cfg(all(
    feature = "pure_math",
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "engineering",
    feature = "epidemiology",
    feature = "finance",
    feature = "medicine",
    feature = "physics"
))]
#[test]
fn all_fifty_three_leaf_errors_and_umbrellas_convert_and_emit_diagnostics() {
    umbrella_checks::verify_prelude_error_reexports();
    umbrella_checks::verify_bus_capture_and_zero_alloc_facade_result();
}

#[cfg(feature = "finance")]
#[test]
fn pure_math_facade_exports_multi_state_and_drawdown_kelly_solvers() {
    kelly_checks::assert_multi_state_and_drawdown_kelly_solvers();
}
