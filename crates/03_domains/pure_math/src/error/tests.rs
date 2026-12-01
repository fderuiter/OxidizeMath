use super::*;
use diagnostics::{Diagnostic, DiagnosticBus, Severity};
use math_commons::error::{EvalError, MathError};
use math_commons::math_kernel::types::Dimension;
use std::error::Error as StdError;
use verified_engine::engine::VerifiedEngine;

fn sample_math_err() -> MathError {
    MathError::DimensionMismatch {
        expected: Dimension(2),
        actual: Dimension(3),
    }
}

#[test]
#[verified_engine::verified]
fn test_pure_math_leaf_wrappers_preserve_source_chain() {
    let markov = MarkovError::from(sample_math_err());
    assert!(markov.source().is_some());

    let copula = CopulaError::from(sample_math_err());
    assert!(copula.source().is_some());

    let tensor = TensorError::from(sample_math_err());
    assert!(tensor.source().is_some());

    let opt = OptimizationError::from(EvolutionError::BoundsError);
    assert!(opt.source().is_some());

    let pricing = MarketPricingError::from(AnalysisError::ConvergenceError(0.25));
    assert!(pricing.source().is_some());
}

#[test]
#[verified_engine::verified]
fn test_pure_math_umbrella_variants_preserve_source_and_diagnostics() {
    let cases: Vec<PureMathError> = vec![
        CopulaError::NotSymmetric.into(),
        EloError::InvalidScale { value: 0.0 }.into(),
        Glicko2Error::EmptyMatchResults.into(),
        KellyError::InvalidOdds { value: 0.5 }.into(),
        MarketPricingError::NoArbitrage {
            reciprocal_sum: 1.05,
        }
        .into(),
        MarkovError::from(sample_math_err()).into(),
        MatchModelError::InvalidGoalRate { value: -1.0 }.into(),
        MonteCarloError::ZeroReplicates.into(),
        NumberTheoryError::ModuloError.into(),
        OptionPricingError::InvalidVolatility { value: 0.0 }.into(),
        OuError::InvalidTimeStep { value: 0.0 }.into(),
        PoissonError::InvalidRate { rate: -1.0 }.into(),
        QueueingError::InvalidServerCount { servers: 0 }.into(),
        RiskError::EmptySeries.into(),
        TdaError::EmptyPointCloud.into(),
        ZipError::InvalidRate { value: -1.0 }.into(),
        AmbsError::ConversionError.into(),
        AnalysisError::ConvergenceError(1.0).into(),
        BraidError::InvalidStrandCount { strands: 0 }.into(),
        EllipticCurveError::InvalidDegree.into(),
        KnotError::EmptyCurve.into(),
        EvolutionError::InvalidState.into(),
        FractranError::InvalidFractionSyntax.into(),
        GameTheoryError::NonSquarePayoffMatrix { rows: 2, cols: 3 }.into(),
        GraphTheoryError::UnknownEndpoint { node: 9 }.into(),
        HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 }.into(),
        Su11HyperbolicError::NonHyperbolicSchlafli { p: 4, q: 4 }.into(),
        LinearAlgebraError::SingularMatrix.into(),
        OptimizationError::from(EvolutionError::ConversionError).into(),
        StochasticError::InvalidReactionIndex(3).into(),
        TensorError::SingularMetric.into(),
        TransformError::EmptyInput.into(),
        sample_math_err().into(),
        EvalError::UnknownVariable("x".to_string()).into(),
    ];

    let bus = DiagnosticBus::new();
    for err in &cases {
        assert!(err.source().is_some());
        assert_eq!(err.severity(), Severity::Error);
        let meta = err.metadata();
        assert_eq!(
            meta.get("umbrella_type").map(String::as_str),
            Some("PureMathError")
        );
        bus.emit_diagnostic(err);
    }
}

#[verified_engine::verified]
fn propagate_pure_math_question_mark(trigger_err: bool) -> std::result::Result<f64, PureMathError> {
    if trigger_err {
        let _: f64 = Err(MathError::DimensionMismatch {
            expected: Dimension(1),
            actual: Dimension(2),
        })?;
    }
    let _: f64 = Ok::<f64, KellyError>(0.25)?;
    let _: f64 = Ok::<f64, MarketPricingError>(0.5)?;
    let _: f64 = Ok::<f64, RiskError>(0.75)?;
    Ok(1.0)
}

#[test]
#[verified_engine::verified]
fn test_pure_math_error_zero_allocation_propagation() {
    let (ok, _) = VerifiedEngine::run_verified(|| propagate_pure_math_question_mark(false));
    assert!(ok.is_ok());

    let (err, _) = VerifiedEngine::run_verified(|| propagate_pure_math_question_mark(true));
    assert!(err.is_err());
}

#[test]
#[verified_engine::verified]
fn test_glicko2_tournament_variants_umbrella_and_diagnostics() {
    let variants = [
        Glicko2Error::PlayerIndexOutOfBounds {
            index: 4,
            roster_len: 3,
        },
        Glicko2Error::SelfMatch { player_index: 1 },
        Glicko2Error::InsufficientPlayers { count: 1 },
        Glicko2Error::DimensionMismatch {
            expected: 4,
            actual: 2,
        },
    ];
    let bus = DiagnosticBus::new();
    for leaf in variants {
        let msg = leaf.to_string();
        let umbrella = PureMathError::from(leaf);
        assert!(umbrella.source().is_some());
        assert_eq!(umbrella.to_string(), msg);
        let meta = umbrella.metadata();
        assert_eq!(
            meta.get("error_type").map(String::as_str),
            Some("Glicko2Error")
        );
        assert_eq!(
            meta.get("description").map(String::as_str),
            Some(msg.as_str())
        );
        bus.emit_diagnostic(&umbrella);
    }
}

#[test]
#[verified_engine::verified]
fn test_monte_carlo_error_umbrella_and_zero_alloc() {
    let (err_res, _) =
        VerifiedEngine::run_verified(|| -> std::result::Result<f64, PureMathError> {
            let _: f64 = Err(MonteCarloError::ZeroReplicates)?;
            Ok(0.0)
        });
    let umbrella = err_res.expect_err("must convert MonteCarloError");
    assert!(umbrella.source().is_some());
    assert_eq!(umbrella.severity(), Severity::Error);
    assert_eq!(
        umbrella.metadata().get("error_type").map(String::as_str),
        Some("MonteCarloError")
    );
}

#[test]
#[verified_engine::verified]
fn test_option_pricing_error_umbrella_and_zero_alloc() {
    let (err_res, _) =
        VerifiedEngine::run_verified(|| -> std::result::Result<f64, PureMathError> {
            let _: f64 = Err(OptionPricingError::InvalidSpot { value: -1.0 })?;
            Ok(0.0)
        });
    let umbrella = err_res.expect_err("must convert OptionPricingError");
    assert!(umbrella.source().is_some());
    assert_eq!(umbrella.severity(), Severity::Error);
    assert_eq!(
        umbrella.metadata().get("error_type").map(String::as_str),
        Some("OptionPricingError")
    );
}

#[test]
#[verified_engine::verified]
fn test_risk_error_umbrella_and_zero_alloc() {
    let (err_res, _) =
        VerifiedEngine::run_verified(|| -> std::result::Result<f64, PureMathError> {
            let _: f64 = Err(RiskError::ZeroVolatility)?;
            Ok(0.0)
        });
    let umbrella = err_res.expect_err("must convert RiskError");
    assert!(umbrella.source().is_some());
    assert_eq!(umbrella.severity(), Severity::Error);
    assert_eq!(
        umbrella.metadata().get("error_type").map(String::as_str),
        Some("RiskError")
    );
}

#[test]
#[verified_engine::verified]
fn test_kelly_validation_and_solvency_variants_umbrella_and_diagnostics() {
    let variants = [
        KellyError::InvalidStake { value: -5.0 },
        KellyError::InvalidBarrier {
            floor: 120.0,
            initial_wealth: 100.0,
        },
        KellyError::InsufficientBets {
            required: 2,
            actual: 0,
        },
        KellyError::DimensionMismatch {
            expected: 4,
            actual: 3,
        },
        KellyError::NotPositiveDefinite,
        KellyError::InsufficientData {
            required: 2,
            actual: 1,
        },
        KellyError::InvalidConfidenceLevel { value: 1.0 },
        KellyError::InvalidParameter {
            reason: "horizon must be positive",
        },
        KellyError::ConvergenceFailed {
            reason: "bracket failed",
        },
        KellyError::InvalidProbabilityDistribution { sum: 0.95 },
        KellyError::InvalidMarketProbabilitySum { sum: 1.05 },
        KellyError::EmptyPortfolio,
        KellyError::PortfolioTooLarge { count: 65, max: 64 },
        KellyError::InvalidDrawdownBounds {
            alpha: 1.1,
            beta: 0.1,
        },
        KellyError::SolverConvergenceFailed {
            iterations: 512,
            residual: 1e-3,
        },
    ];
    let bus = DiagnosticBus::new();
    for leaf in variants {
        let msg = leaf.to_string();
        let umbrella = PureMathError::from(leaf);
        assert!(umbrella.source().is_some());
        assert_eq!(umbrella.to_string(), msg);
        let meta = umbrella.metadata();
        assert_eq!(
            meta.get("error_type").map(String::as_str),
            Some("KellyError")
        );
        bus.emit_diagnostic(&umbrella);
    }
}

#[test]
#[verified_engine::verified]
fn test_graph_theory_and_wardrop_hardened_variants_umbrella_and_zero_alloc() {
    let graph_variants = [
        GraphTheoryError::NegativeCycle,
        GraphTheoryError::InvalidLayoutBounds {
            min_x: 10.0,
            min_y: 10.0,
            max_x: 2.0,
            max_y: 2.0,
        },
        GraphTheoryError::InvalidWeight { value: -1.5 },
    ];
    let wardrop_variants = [
        WardropError::InvalidDemand,
        WardropError::OutputSliceTooSmall,
    ];
    let bus = DiagnosticBus::new();
    for leaf in graph_variants {
        let msg = leaf.to_string();
        let (res, _) =
            VerifiedEngine::run_verified(|| -> std::result::Result<(), PureMathError> {
                Err(leaf)?
            });
        let umbrella = res.expect_err("GraphTheoryError converts into PureMathError");
        assert!(umbrella.source().is_some());
        assert_eq!(umbrella.to_string(), msg);
        assert_eq!(
            umbrella.metadata().get("error_type").map(String::as_str),
            Some("GraphTheoryError")
        );
        bus.emit_diagnostic(&umbrella);
    }
    for leaf in wardrop_variants {
        let msg = leaf.to_string();
        let (res, _) =
            VerifiedEngine::run_verified(|| -> std::result::Result<(), PureMathError> {
                Err(leaf)?
            });
        let umbrella = res.expect_err("WardropError converts into PureMathError");
        assert!(umbrella.source().is_some());
        assert_eq!(umbrella.to_string(), msg);
        assert_eq!(
            umbrella.metadata().get("error_type").map(String::as_str),
            Some("WardropError")
        );
        bus.emit_diagnostic(&umbrella);
    }
}
