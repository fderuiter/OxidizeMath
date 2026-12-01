//! Integration tests verifying zero-allocation `DiagnosticVisitor` traversal, `From<LinalgError>`
//! and `From<ArenaError>` causal `source()` retention, multi-layer root visitor parity, and
//! inner `visit_fields` / `severity` delegation across all causal wrappers.

use core::fmt;
use std::error::Error as StdError;
use std::sync::{Arc, Mutex};

use oxidizemath::diagnostics::{
    Diagnostic, DiagnosticBus, DiagnosticVisitor, RootPreservingVisitor, Severity,
    summarize_diagnostic,
};
use oxidizemath::error::{
    ArenaError, DiffeqError, Error, FitError, LinalgError, MathCommonsError, MathError, PdeError,
    QmcError, RngError, ScalarError,
};
use oxidizemath::math_kernel::types::Dimension;
use oxidizemath::verified_engine::allocator::VerifiedAllocator;
use oxidizemath::verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

struct CountingStackVisitor {
    fields: usize,
}

impl DiagnosticVisitor for CountingStackVisitor {
    fn record_str(&mut self, _key: &str, _value: &str) {
        self.fields += 1;
    }

    fn record_display(&mut self, _key: &str, _value: &dyn fmt::Display) {
        self.fields += 1;
    }
}

fn count_visited_fields<D: Diagnostic>(err: &D) -> usize {
    let mut visitor = CountingStackVisitor { fields: 0 };
    err.visit_fields(&mut visitor);
    visitor.fields
}

#[derive(Debug)]
struct RootWarn;
impl fmt::Display for RootWarn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ill-conditioned pivot warning")
    }
}
impl StdError for RootWarn {}
impl Diagnostic for RootWarn {
    fn severity(&self) -> Severity {
        Severity::Warning
    }
    fn visit_fields(&self, v: &mut dyn DiagnosticVisitor) {
        v.record_str("code", "ROOT-WARN-001");
        v.record_str("error_type", "RootWarn");
        v.record_display("description", self);
    }
}

#[derive(Debug)]
struct MidWarn(RootWarn);
impl fmt::Display for MidWarn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "mid wrapper: {}", self.0)
    }
}
impl StdError for MidWarn {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(&self.0)
    }
}
impl Diagnostic for MidWarn {
    fn severity(&self) -> Severity {
        self.0.severity()
    }
    fn visit_fields(&self, v: &mut dyn DiagnosticVisitor) {
        self.0.visit_fields(v);
        v.record_str("code", "MID-100");
        v.record_str("error_type", "MidWarn");
        v.record_display("description", self);
    }
}

#[derive(Debug)]
struct OuterWarn(MidWarn);
impl fmt::Display for OuterWarn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "outer wrapper: {}", self.0)
    }
}
impl StdError for OuterWarn {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(&self.0)
    }
}
impl Diagnostic for OuterWarn {
    fn severity(&self) -> Severity {
        self.0.severity()
    }
    fn visit_fields(&self, v: &mut dyn DiagnosticVisitor) {
        self.0.visit_fields(v);
        v.record_str("code", "OUTER-200");
        v.record_str("error_type", "OuterWarn");
        v.record_display("description", self);
    }
}

#[test]
fn core_only_zero_alloc_diagnostics_and_linalg_error_wiring() {
    let linalg = LinalgError::WorkspaceTooSmall {
        required: 64,
        available: 16,
    };
    let math = MathError::DimensionMismatch {
        expected: Dimension(4),
        actual: Dimension(2),
    };
    let ws = MathError::WorkspaceTooSmall {
        required: 32,
        available: 8,
    };
    let arena = ArenaError::InsufficientBytes {
        required: 64,
        available: 16,
        align: 8,
    };
    let fit = FitError::from(linalg);
    let commons = MathCommonsError::from(arena);
    let commons_scalar = MathCommonsError::from(ScalarError::WorkspaceTooSmall {
        required: 16,
        available: 4,
    });
    let facade = Error::from(linalg);
    let facade_arena = Error::from(arena);
    let rng_facade = Error::from(RngError::ZeroUpperBound);
    let qmc_facade = Error::from(QmcError::InvalidDimension {
        dimension: 0,
        max_supported: 64,
    });

    assert!(commons.source().is_some());
    assert!(commons_scalar.source().is_some());
    assert!(facade.source().is_some());
    assert!(facade_arena.source().is_some());
    assert!(rng_facade.source().is_some());
    assert!(qmc_facade.source().is_some());

    let (total_fields, _metrics) = VerifiedEngine::run_verified(|| {
        assert_eq!(linalg.severity(), Severity::Error);
        assert_eq!(arena.severity(), Severity::Error);
        count_visited_fields(&linalg)
            + count_visited_fields(&arena)
            + count_visited_fields(&math)
            + count_visited_fields(&ws)
            + count_visited_fields(&fit)
            + count_visited_fields(&commons)
            + count_visited_fields(&facade)
            + count_visited_fields(&facade_arena)
            + count_visited_fields(&rng_facade)
            + count_visited_fields(&qmc_facade)
    });
    assert!(total_fields >= 32);
}

#[test]
fn root_metadata_preserved_across_two_and_three_layer_chains_and_bus() {
    let two_layer = FitError::from(LinalgError::SingularMatrix);
    let two_meta = two_layer.metadata();
    let (two_sum, _) = VerifiedEngine::run_verified(|| summarize_diagnostic(&two_layer));
    assert_eq!(two_sum.code(), Some("LINALG-004"));
    assert_eq!(two_sum.wrapper_code(), Some("MATH-FIT-006"));
    assert_eq!(two_sum.error_type(), Some("FitError"));
    assert_eq!(two_sum.root_error_type(), Some("LinalgError"));
    assert_eq!(two_meta.get("code").map(String::as_str), two_sum.code());
    assert_eq!(
        two_meta.get("wrapper_code").map(String::as_str),
        two_sum.wrapper_code()
    );

    let three_layer = OuterWarn(MidWarn(RootWarn));
    let (three_sum, _) = VerifiedEngine::run_verified(|| {
        let mut v = RootPreservingVisitor::new();
        three_layer.visit_fields(&mut v);
        assert_eq!(three_layer.severity(), Severity::Warning);
        v.into_summary()
    });
    let three_meta = three_layer.metadata();
    let bus = DiagnosticBus::new();
    let captured = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);
    bus.register_listener(move |ev| cap_clone.lock().unwrap().push(ev.clone()));
    bus.emit_diagnostic(&three_layer);
    let bus_ev = captured.lock().unwrap().pop().expect("emitted event");

    assert_eq!(bus_ev.severity, Severity::Warning);
    assert_eq!(three_sum.code(), Some("ROOT-WARN-001"));
    assert_eq!(three_sum.chain_code(0), Some("ROOT-WARN-001"));
    assert_eq!(three_sum.chain_code(1), Some("MID-100"));
    assert_eq!(three_sum.chain_code(2), Some("OUTER-200"));
    assert_eq!(three_sum.wrapper_code(), Some("OUTER-200"));
    assert_eq!(three_sum.error_type(), Some("OuterWarn"));
    assert_eq!(three_sum.root_error_type(), Some("RootWarn"));
    for key in [
        "code",
        "chain_code_0",
        "chain_code_1",
        "chain_code_2",
        "wrapper_code",
        "error_type",
        "root_error_type",
    ] {
        assert_eq!(three_meta.get(key), bus_ev.metadata.get(key));
    }
    assert_eq!(
        three_meta.get("chain_code_1").map(String::as_str),
        Some("MID-100")
    );
}

#[test]
fn arena_error_variants_preserve_source_and_mem_codes_across_engines() {
    let cases: [(ArenaError, &str); 7] = [
        (ArenaError::InvalidAlignment { align: 3 }, "MEM-001"),
        (ArenaError::ArithmeticOverflow, "MEM-002"),
        (
            ArenaError::InsufficientBytes {
                required: 800,
                available: 64,
                align: 8,
            },
            "MEM-003",
        ),
        (
            ArenaError::InvalidCheckpoint {
                checkpoint_offset: 32,
                current_offset: 8,
            },
            "MEM-004",
        ),
        (
            ArenaError::AllocationFailed {
                requested_bytes: 512,
            },
            "MEM-005",
        ),
        (ArenaError::IndexOutOfBounds { index: 9, len: 4 }, "MEM-006"),
        (
            ArenaError::RegionOutOfOrder {
                region_offset: 64,
                cursor_offset: 16,
            },
            "MEM-007",
        ),
    ];
    let sentinel = usize::MAX.to_string();
    for (arena_err, mem_code) in cases {
        let se = ScalarError::from(arena_err);
        let le = LinalgError::from(arena_err);
        let me = MathError::from(arena_err);
        let de = DiffeqError::from(arena_err);
        let pe = PdeError::from(arena_err);
        assert!(se.source().is_some() && le.source().is_some() && me.source().is_some());
        assert!(de.source().is_some() && pe.source().is_some());
        for formatted in [
            se.to_string(),
            le.to_string(),
            me.to_string(),
            de.to_string(),
            pe.to_string(),
        ] {
            assert!(!formatted.contains(&sentinel));
            assert!(!formatted.contains("800 scalars"));
        }
        let (_, _) = VerifiedEngine::run_verified(|| {
            assert_eq!(summarize_diagnostic(&se).code(), Some(mem_code));
            assert_eq!(summarize_diagnostic(&le).code(), Some(mem_code));
            assert_eq!(summarize_diagnostic(&me).code(), Some(mem_code));
            assert_eq!(summarize_diagnostic(&de).code(), Some(mem_code));
            assert_eq!(summarize_diagnostic(&pe).code(), Some(mem_code));
        });
    }
}

#[cfg(all(feature = "pure_math", feature = "applied", feature = "biology"))]
#[test]
fn domain_wrappers_delegate_inner_fields_and_severity_zero_alloc() {
    use oxidizemath::error::{
        AnalysisError, BraidError, EvolutionError, KnotError, LaurentError, MarketPricingError,
        OptimizationError, ParseError, PharmacokineticsError,
    };

    let parse_err: ParseError = oxidizemath::ast::parse("1 @ 2").unwrap_err();
    let mp_err = MarketPricingError::from(AnalysisError::ConvergenceError(0.5));
    let opt_dom_err = OptimizationError::from(EvolutionError::BoundsError);
    let knot_braid = KnotError::from(BraidError::InvalidStrandCount { strands: 0 });
    let knot_laurent = KnotError::from(LaurentError::ExponentOverflow);
    let pk_err = PharmacokineticsError::from(AnalysisError::ConvergenceError(1.0));

    let (_, _) = VerifiedEngine::run_verified(|| {
        assert_eq!(
            summarize_diagnostic(&mp_err).root_error_type(),
            Some("AnalysisError")
        );
        assert_eq!(
            summarize_diagnostic(&opt_dom_err).root_error_type(),
            Some("EvolutionError")
        );
        assert_eq!(
            summarize_diagnostic(&knot_braid).root_error_type(),
            Some("BraidError")
        );
        assert_eq!(
            summarize_diagnostic(&knot_laurent).root_error_type(),
            Some("LaurentError")
        );
        assert_eq!(
            summarize_diagnostic(&pk_err).root_error_type(),
            Some("AnalysisError")
        );
        assert_eq!(
            summarize_diagnostic(&parse_err).root_error_type(),
            Some("LexError")
        );
        assert_eq!(mp_err.severity(), Severity::Error);
        assert_eq!(opt_dom_err.severity(), Severity::Error);
        assert_eq!(knot_braid.severity(), Severity::Error);
        assert_eq!(knot_laurent.severity(), Severity::Error);
        assert_eq!(pk_err.severity(), Severity::Error);
        assert_eq!(parse_err.severity(), Severity::Error);
    });
}

#[cfg(all(feature = "pure_math", feature = "applied", feature = "biology"))]
#[test]
fn engine_and_math_wrappers_delegate_arena_root_zero_alloc() {
    use oxidizemath::error::{
        CopulaError, KalmanError, LinearAlgebraError, MarkovError, OptError,
        ReactionDiffusionError, TensorError,
    };

    let arena = ArenaError::InsufficientBytes {
        required: 128,
        available: 32,
        align: 8,
    };
    let math_arena = MathError::from(arena);
    let linalg_arena = LinalgError::from(arena);
    let diffeq_err = DiffeqError::from(math_arena);
    let kalman_err = KalmanError::from(math_arena);
    let opt_err = OptError::from(linalg_arena);
    let fit_err = FitError::from(linalg_arena);
    let pde_err = PdeError::from(math_arena);
    let rd_err = ReactionDiffusionError::from(math_arena);
    let markov_err = MarkovError::from(math_arena);
    let copula_err = CopulaError::from(math_arena);
    let tensor_err = TensorError::from(math_arena);
    let la_err = LinearAlgebraError::from(linalg_arena);

    let (_, _) = VerifiedEngine::run_verified(|| {
        for wrapped in [
            &diffeq_err as &dyn Diagnostic,
            &kalman_err,
            &opt_err,
            &fit_err,
            &pde_err,
            &rd_err,
            &markov_err,
            &copula_err,
            &tensor_err,
            &la_err,
        ] {
            let mem_wrapped = summarize_diagnostic(wrapped);
            assert_eq!(mem_wrapped.code(), Some("MEM-003"));
            assert_eq!(mem_wrapped.root_error_type(), Some("ArenaError"));
            assert_eq!(wrapped.severity(), Severity::Error);
        }
    });
}

#[cfg(all(
    feature = "pure_math",
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "engineering",
    feature = "epidemiology",
    feature = "physics"
))]
#[path = "causal_wiring_support/domains.rs"]
mod full_domain_wiring;
