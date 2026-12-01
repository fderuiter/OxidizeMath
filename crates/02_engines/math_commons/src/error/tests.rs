use super::*;

mod core_tests {
    use super::*;

    fn assert_stack_error_traits<
        E: Copy + Clone + PartialEq + Eq + core::fmt::Display + core::error::Error + Diagnostic,
    >() {
    }

    #[test]
    fn math_error_is_copy_eq_and_diagnostic_without_alloc() {
        assert_stack_error_traits::<MathError>();
        let ws = MathError::WorkspaceTooSmall {
            required: 16,
            available: 8,
        };
        let ws_copy = ws;
        assert_eq!(ws, ws_copy);
        assert_eq!(ws.code(), "MATH-005");
        assert!(core::error::Error::source(&ws).is_none());

        let arena_cause = ArenaError::InvalidAlignment { align: 3 };
        let math_arena = MathError::from(arena_cause);
        assert_eq!(math_arena, MathError::Arena(arena_cause));
        assert_eq!(math_arena.code(), "MATH-008");
        assert!(core::error::Error::source(&math_arena).is_some());
        let summary = math_diagnostics::summarize_diagnostic(&math_arena);
        assert_eq!(summary.code(), Some("MEM-001"));
        assert_eq!(summary.wrapper_code(), Some("MATH-008"));
        assert_eq!(summary.root_error_type(), Some("ArenaError"));
        assert_eq!(summary.error_type(), Some("MathError"));

        let nan_bounds = MathError::OutOfBounds {
            value: f64::NAN,
            min: -0.0,
            max: 1.0,
        };
        let pos_zero_bounds = MathError::OutOfBounds {
            value: f64::NAN,
            min: 0.0,
            max: 1.0,
        };
        assert_eq!(nan_bounds, pos_zero_bounds);
        assert_eq!(
            MathError::from("overflow"),
            MathError::ConversionError { reason: "overflow" }
        );
    }

    #[test]
    fn interval_enclosure_errors_are_copy_eq_in_bare_no_std() {
        use crate::primitives::Interval;

        assert_eq!(
            Interval::from_approx(f64::NAN),
            Err(MathError::NumericalError {
                reason: "non-finite scalar cannot form an interval enclosure",
            })
        );
        let one = Interval::point(1.0).expect("finite point interval");
        let straddles_zero = Interval::new(-1.0, 1.0).expect("valid interval");
        assert_eq!(
            one.checked_div(straddles_zero),
            Err(MathError::NumericalError {
                reason: "interval division by zero-containing enclosure",
            })
        );
    }
}

#[cfg(feature = "std")]
mod std_tests {
    use super::*;
    use std::error::Error as StdError;
    use verified_engine::engine::VerifiedEngine;

    struct NullVisitor(usize);

    impl DiagnosticVisitor for NullVisitor {
        fn record_str(&mut self, _key: &str, _value: &str) {
            self.0 += 1;
        }

        fn record_display(&mut self, _key: &str, _value: &dyn core::fmt::Display) {
            self.0 += 1;
        }
    }

    #[test]
    fn zero_allocation_diagnostic_visitation_for_arena_scalar_and_math() {
        let arena_err = ArenaError::InsufficientBytes {
            required: 32,
            available: 16,
            align: 8,
        };
        let scalar_err = ScalarError::WorkspaceTooSmall {
            required: 32,
            available: 16,
        };
        let math_err = MathError::DimensionMismatch {
            expected: Dimension(3),
            actual: Dimension(2),
        };
        let umbrella_err = MathCommonsError::from(scalar_err);
        assert!(umbrella_err.source().is_some());

        let (count, _metrics) = VerifiedEngine::run_verified(|| {
            let mut v = NullVisitor(0);
            arena_err.visit_fields(&mut v);
            scalar_err.visit_fields(&mut v);
            math_err.visit_fields(&mut v);
            umbrella_err.visit_fields(&mut v);
            v.0
        });
        assert!(count >= 16);

        assert_eq!(
            math_err.metadata().get("code").map(String::as_str),
            Some("MATH-001")
        );
        assert_eq!(
            umbrella_err.metadata().get("code").map(String::as_str),
            Some("SCALAR-002")
        );
        assert_eq!(
            MathCommonsError::from(arena_err)
                .metadata()
                .get("code")
                .map(String::as_str),
            Some("MEM-003")
        );
        let math_arena_meta = MathError::from(arena_err).metadata();
        assert_eq!(
            math_arena_meta.get("code").map(String::as_str),
            Some("MEM-003")
        );
        assert_eq!(
            math_arena_meta.get("wrapper_code").map(String::as_str),
            Some("MATH-008")
        );
    }

    #[test]
    fn math_commons_umbrella_preserves_sources_and_diagnostics() {
        let lex = LexError {
            start: 0,
            end: 1,
            message: "bad char".to_string(),
        };
        let parse = ParseError::from(lex.clone());
        assert!(parse.source().is_some());

        let unknown_fn = ParseError::UnknownFunction {
            name: "foo".to_string(),
            span: crate::ast::Span { start: 3, end: 6 },
        };
        let unknown_meta = unknown_fn.metadata();
        assert_eq!(
            unknown_meta.get("function").map(String::as_str),
            Some("foo")
        );
        assert_eq!(unknown_meta.get("start").map(String::as_str), Some("3"));

        let wrong_arity = ParseError::WrongArgumentCount {
            func: crate::ast::Func::Atan2,
            expected: 2,
            found: 1,
            span: crate::ast::Span { start: 4, end: 12 },
        };
        let arity_meta = wrong_arity.metadata();
        assert_eq!(
            arity_meta.get("function").map(String::as_str),
            Some("atan2")
        );
        assert_eq!(arity_meta.get("expected").map(String::as_str), Some("2"));
        assert_eq!(arity_meta.get("found").map(String::as_str), Some("1"));
        assert_eq!(arity_meta.get("start").map(String::as_str), Some("4"));

        let variants = [
            MathCommonsError::from(MathError::DimensionMismatch {
                expected: Dimension(2),
                actual: Dimension(3),
            }),
            MathCommonsError::from(ArenaError::ArithmeticOverflow),
            MathCommonsError::from(ScalarError::InvalidStepSize { value: -0.5 }),
            MathCommonsError::from(lex),
            MathCommonsError::from(parse),
            MathCommonsError::from(unknown_fn),
            MathCommonsError::from(wrong_arity),
            MathCommonsError::from(EvalError::UnknownVariable("x".to_string())),
            MathCommonsError::from(GlslError::DepthLimitExceeded(64)),
            MathCommonsError::from(ShaderEmitError::RecursionLimitExceeded(64)),
        ];

        for err in &variants {
            assert!(err.source().is_some());
            assert_eq!(err.severity(), Severity::Error);
            let meta = err.metadata();
            assert_eq!(
                meta.get("umbrella_type").map(String::as_str),
                Some("MathCommonsError")
            );
            assert!(meta.contains_key("error_type"));
        }
    }
}
