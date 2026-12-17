//! Verifies that all 50 public error enums tested from `oxidizemath::error`
//! emit human-readable `Display` sentences and `Diagnostic::metadata` without `{:?}` Debug formatting.

#![cfg(all(
    feature = "pure_math",
    feature = "ai",
    feature = "analytics",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "cs",
    feature = "engineering",
    feature = "epidemiology",
    feature = "finance",
    feature = "medicine",
    feature = "medical_physics",
    feature = "physics",
    feature = "quantum"
))]

use oxidizemath::diagnostics::Diagnostic;
use oxidizemath::error::{
    AIError, BatteryError, BotanicalError, BraidError, ChaosError, ClimateError, CopulaError,
    DiagnosticError, DiffeqError, DoseFluenceError, EloError, EngineeringError, EpidemiologyError,
    FitError, FluidError, GameTheoryError, Glicko2Error, GraphTheoryError, HighEnergyError,
    HodgkinHuxleyError, HyperbolicError, IsosurfaceError, KellyError, KnotError, LoraError,
    MarketPricingError, MarkovError, MatchModelError, MathError, MonteCarloError,
    NumberTheoryError, OptionPricingError, OuError, PdeError, PharmacokineticsError, PoissonError,
    PortfolioError, QmcError, QuantumError, QueueingError, RadarError, ReactionDiffusionError,
    RiskError, RngError, SandpileError, ShaderEmitError, SolidStateError, StandardModelError,
    StatMechError, Su11HyperbolicError, TdaError, WardropError, ZipError,
};
use oxidizemath::math_kernel::types::Dimension;

fn assert_readable_diagnostic<E: Diagnostic>(name: &str, err: &E) {
    let display = err.to_string();
    assert!(
        display.contains(' '),
        "{name} Display must be a human-readable sentence, got `{display}`"
    );
    assert!(
        !display.contains('{') && !display.contains('}') && !display.contains("Dimension("),
        "{name} Display must not contain Debug struct formatting: `{display}`"
    );
    let meta = err.metadata();
    let desc = meta
        .get("description")
        .unwrap_or_else(|| panic!("{name} metadata missing description"));
    assert!(
        !desc.contains('{') && !desc.contains('}') && !desc.contains("Dimension("),
        "{name} Diagnostic description must not contain Debug struct formatting: `{desc}`"
    );
}

#[test]
fn core_and_engine_errors_emit_readable_display_and_metadata() {
    assert_readable_diagnostic(
        "MathError",
        &MathError::DimensionMismatch {
            expected: Dimension(3),
            actual: Dimension(2),
        },
    );
    assert_readable_diagnostic(
        "MathError::OutOfBounds",
        &MathError::OutOfBounds {
            value: 1.5,
            min: 0.0,
            max: 1.0,
        },
    );
    assert_readable_diagnostic(
        "MathError::WorkspaceTooSmall",
        &MathError::WorkspaceTooSmall {
            required: 16,
            available: 8,
        },
    );
    assert_readable_diagnostic("FitError", &FitError::UnsupportedDegree { degree: 5 });
    assert_readable_diagnostic("DiagnosticError", &DiagnosticError::EmptySource);
    assert_readable_diagnostic("DiffeqError", &DiffeqError::InvalidStepSize);
    assert_readable_diagnostic(
        "PdeError",
        &PdeError::InvalidGridDimension { axis: "x", size: 0 },
    );
    assert_readable_diagnostic("QmcError", &QmcError::InvalidBase { base: 1 });
    assert_readable_diagnostic("RngError", &RngError::ZeroUpperBound);
    assert_readable_diagnostic(
        "ShaderEmitError",
        &ShaderEmitError::RecursionLimitExceeded(64),
    );
}

#[test]
fn pure_math_errors_emit_readable_display_and_metadata() {
    assert_readable_diagnostic(
        "NumberTheoryError",
        &NumberTheoryError::DivisionByZeroQSeries,
    );
    assert_readable_diagnostic(
        "MarkovError",
        &MarkovError::InvalidProbability { value: 1.5 },
    );
    assert_readable_diagnostic("OuError", &OuError::InvalidVolatility { value: -0.1 });
    assert_readable_diagnostic("PoissonError", &PoissonError::InvalidRate { rate: -1.0 });
    assert_readable_diagnostic(
        "QueueingError",
        &QueueingError::InvalidServerCount { servers: 0 },
    );
    assert_readable_diagnostic("ZipError", &ZipError::InvalidRate { value: -0.5 });
}

#[test]
fn topology_graph_and_pricing_errors_emit_readable_display_and_metadata() {
    assert_readable_diagnostic("TdaError", &TdaError::EmptyPointCloud);
    assert_readable_diagnostic("CopulaError", &CopulaError::NotPositiveDefinite);
    assert_readable_diagnostic("EloError", &EloError::InvalidScale { value: 0.0 });
    assert_readable_diagnostic(
        "Glicko2Error",
        &Glicko2Error::InvalidSystemConstant { value: 0.0 },
    );
    assert_readable_diagnostic(
        "GraphTheoryError",
        &GraphTheoryError::SourceEqualsSink { node: 2 },
    );
    assert_readable_diagnostic(
        "GraphTheoryError::NegativeCycle",
        &GraphTheoryError::NegativeCycle,
    );
    assert_readable_diagnostic(
        "GraphTheoryError::InvalidLayoutBounds",
        &GraphTheoryError::InvalidLayoutBounds {
            min_x: 5.0,
            min_y: 5.0,
            max_x: 1.0,
            max_y: 1.0,
        },
    );
    assert_readable_diagnostic(
        "GraphTheoryError::InvalidWeight",
        &GraphTheoryError::InvalidWeight { value: -2.0 },
    );
    assert_readable_diagnostic("WardropError::InvalidDemand", &WardropError::InvalidDemand);
    assert_readable_diagnostic(
        "WardropError::OutputSliceTooSmall",
        &WardropError::OutputSliceTooSmall,
    );
    assert_readable_diagnostic(
        "Su11HyperbolicError",
        &Su11HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 },
    );
    assert_readable_diagnostic(
        "MatchModelError",
        &MatchModelError::InvalidGoalRate { value: 0.0 },
    );
    assert_readable_diagnostic("BraidError", &BraidError::InvalidStrandCount { strands: 0 });
    assert_readable_diagnostic(
        "HyperbolicError",
        &HyperbolicError::DegenerateIsometry { determinant: 0.0 },
    );
    assert_readable_diagnostic("KnotError", &KnotError::EmptyCurve);
    assert_readable_diagnostic(
        "MonteCarloError",
        &MonteCarloError::DegenerateWeights {
            effective_sample_size: 1.0,
        },
    );
    assert_readable_diagnostic(
        "OptionPricingError",
        &OptionPricingError::InvalidVolatility { value: 0.0 },
    );
}

#[test]
fn kelly_and_market_pricing_errors_emit_readable_display_and_metadata() {
    assert_readable_diagnostic("KellyError", &KellyError::InvalidBankroll { value: -1.0 });
    assert_readable_diagnostic(
        "KellyError::InvalidNetOdds",
        &KellyError::InvalidNetOdds { value: 0.0 },
    );
    assert_readable_diagnostic(
        "KellyError::InvalidAmericanOdds",
        &KellyError::InvalidAmericanOdds { value: 50.0 },
    );
    assert_readable_diagnostic(
        "KellyError::InvalidFractionalOdds",
        &KellyError::InvalidFractionalOdds {
            numerator: -1.0,
            denominator: 2.0,
        },
    );
    assert_readable_diagnostic(
        "KellyError::InvalidImpliedProbability",
        &KellyError::InvalidImpliedProbability { value: 1.0 },
    );
    assert_readable_diagnostic(
        "MarketPricingError",
        &MarketPricingError::NoArbitrage {
            reciprocal_sum: 1.05,
        },
    );
    assert_readable_diagnostic("RiskError", &RiskError::InvalidConfidence { value: 0.5 });
    assert_readable_diagnostic("PortfolioError", &PortfolioError::NotPositiveDefinite);
}

#[test]
fn kelly_solvency_errors_emit_readable_display_and_metadata() {
    for (label, err) in [
        (
            "KellyError::InvalidStake",
            KellyError::InvalidStake { value: -5.0 },
        ),
        (
            "KellyError::InvalidBarrier",
            KellyError::InvalidBarrier {
                floor: 120.0,
                initial_wealth: 100.0,
            },
        ),
        (
            "KellyError::InsufficientBets",
            KellyError::InsufficientBets {
                required: 2,
                actual: 1,
            },
        ),
        (
            "KellyError::DimensionMismatch",
            KellyError::DimensionMismatch {
                expected: 3,
                actual: 2,
            },
        ),
        (
            "KellyError::NotPositiveDefinite",
            KellyError::NotPositiveDefinite,
        ),
        (
            "KellyError::InsufficientData",
            KellyError::InsufficientData {
                required: 3,
                actual: 1,
            },
        ),
        (
            "KellyError::InvalidConfidenceLevel",
            KellyError::InvalidConfidenceLevel { value: 1.0 },
        ),
        (
            "KellyError::InvalidParameter",
            KellyError::InvalidParameter {
                reason: "leverage cap must be finite",
            },
        ),
        (
            "KellyError::ConvergenceFailed",
            KellyError::ConvergenceFailed {
                reason: "bracket failed",
            },
        ),
    ] {
        assert_readable_diagnostic(label, &err);
    }
}

#[test]
fn kelly_convex_solver_errors_emit_readable_display_and_metadata() {
    for (label, err) in [
        (
            "KellyError::InvalidProbabilityDistribution",
            KellyError::InvalidProbabilityDistribution { sum: 1.05 },
        ),
        (
            "KellyError::InvalidMarketProbabilitySum",
            KellyError::InvalidMarketProbabilitySum { sum: 1.1 },
        ),
        ("KellyError::EmptyPortfolio", KellyError::EmptyPortfolio),
        (
            "KellyError::PortfolioTooLarge",
            KellyError::PortfolioTooLarge { count: 40, max: 32 },
        ),
        (
            "KellyError::InvalidDrawdownBounds",
            KellyError::InvalidDrawdownBounds {
                alpha: 1.2,
                beta: 0.1,
            },
        ),
        (
            "KellyError::SolverConvergenceFailed",
            KellyError::SolverConvergenceFailed {
                iterations: 64,
                residual: 1e-4,
            },
        ),
    ] {
        assert_readable_diagnostic(label, &err);
    }
}

#[test]
fn applied_ai_bio_climate_epi_errors_emit_readable_display_and_metadata() {
    assert_readable_diagnostic(
        "AIError",
        &AIError::InvalidHeadConfiguration {
            d_model: 65,
            heads: 8,
        },
    );
    assert_readable_diagnostic("BatteryError", &BatteryError::NegativeCycles(-5.0));
    assert_readable_diagnostic(
        "ClimateError",
        &ClimateError::ShapeMismatch {
            context: "MSE",
            expected: (2, 3),
            actual: (3, 2),
        },
    );
    assert_readable_diagnostic("EngineeringError", &EngineeringError::SingularDesignMatrix);
    assert_readable_diagnostic(
        "GameTheoryError",
        &GameTheoryError::NonSquarePayoffMatrix { rows: 2, cols: 3 },
    );
    assert_readable_diagnostic(
        "IsosurfaceError",
        &IsosurfaceError::InvalidGrid("1x1x1".to_string()),
    );
    assert_readable_diagnostic("LoraError", &LoraError::KeyMismatch);
    assert_readable_diagnostic(
        "PharmacokineticsError",
        &PharmacokineticsError::InvalidParameter("volume".to_string()),
    );
    assert_readable_diagnostic(
        "BotanicalError",
        &BotanicalError::InvalidPrimordiaCount {
            count: 0,
            max: 4096,
        },
    );
    assert_readable_diagnostic(
        "HodgkinHuxleyError",
        &HodgkinHuxleyError::InvalidConductance(-1.0),
    );
    assert_readable_diagnostic(
        "EpidemiologyError",
        &EpidemiologyError::InvalidReproductionNumber { r0: 0.0 },
    );
}

#[test]
fn physics_and_wrapped_math_errors_emit_readable_display_and_metadata() {
    assert_readable_diagnostic(
        "ChaosError",
        &ChaosError::InvalidParameter("dt".to_string()),
    );
    assert_readable_diagnostic(
        "DoseFluenceError",
        &DoseFluenceError::InsufficientCalibrationPoints {
            minimum: 2,
            actual: 1,
        },
    );
    assert_readable_diagnostic(
        "FluidError",
        &FluidError::GridDimensionsOverflow {
            width: 10,
            height: 20,
        },
    );
    assert_readable_diagnostic(
        "HighEnergyError",
        &HighEnergyError::InvalidLorentzFactor { gamma: 0.5 },
    );
    assert_readable_diagnostic(
        "RadarError",
        &RadarError::AntennaWeightCountMismatch {
            expected: 4,
            actual: 2,
        },
    );
    assert_readable_diagnostic(
        "SandpileError",
        &SandpileError::InvalidDimensions {
            width: 0,
            height: 8,
            max_dim: 128,
        },
    );
    assert_readable_diagnostic(
        "SolidStateError",
        &SolidStateError::PauliExclusionViolation { requested: 2 },
    );
    assert_readable_diagnostic(
        "StandardModelError",
        &StandardModelError::UnbrokenSymmetry { mu2: 1.0 },
    );
    assert_readable_diagnostic("StatMechError", &StatMechError::InvalidTemperature(-5.0));

    let math_err = MathError::StrictlyOutOfBounds {
        value: 0.0,
        min: 0.0,
        max: f64::INFINITY,
    };
    assert_readable_diagnostic("ClimateError::Math", &ClimateError::from(math_err));
    assert_readable_diagnostic("EngineeringError::Math", &EngineeringError::from(math_err));
    assert_readable_diagnostic("DoseFluenceError::Math", &DoseFluenceError::from(math_err));
}

#[test]
fn checked_api_and_quantum_errors_emit_readable_display_and_metadata() {
    assert_readable_diagnostic(
        "AIError::CellMaskLengthMismatch",
        &AIError::CellMaskLengthMismatch {
            expected: 16,
            actual: 9,
        },
    );
    assert_readable_diagnostic(
        "AIError::InvalidCellRoleTag",
        &AIError::InvalidCellRoleTag { index: 3, code: 99 },
    );
    assert_readable_diagnostic(
        "EngineeringError::ZeroVolumeDimension",
        &EngineeringError::ZeroVolumeDimension { dims: [0, 4, 4] },
    );
    assert_readable_diagnostic(
        "EngineeringError::InvalidVoxelSize",
        &EngineeringError::InvalidVoxelSize { voxel_size: -1.0 },
    );
    assert_readable_diagnostic(
        "EngineeringError::NonFiniteOrigin",
        &EngineeringError::NonFiniteOrigin {
            origin: [0.0, f64::NAN, 1.0],
        },
    );
    assert_readable_diagnostic(
        "EngineeringError::VolumeDimensionsOverflow",
        &EngineeringError::VolumeDimensionsOverflow {
            dims: [usize::MAX, 2, 2],
        },
    );
    assert_readable_diagnostic(
        "ReactionDiffusionError::CellMaskLengthMismatch",
        &ReactionDiffusionError::CellMaskLengthMismatch {
            expected: 64,
            actual: 32,
        },
    );
    assert_readable_diagnostic(
        "QuantumError",
        &QuantumError::InvalidPrincipalQuantumNumber {
            n: 0,
            min: 1,
            max: 6,
        },
    );
}
