//! Tier 5 numerical and diagnostic boundary security suite for `math_diagnostics`.

use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity, collect_diagnostic_metadata};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[derive(Debug, Copy, Clone)]
struct BoundaryDiagnostic {
    severity: Severity,
    dim: usize,
    value: f64,
}

impl fmt::Display for BoundaryDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "boundary dim={} value={}", self.dim, self.value)
    }
}

impl core::error::Error for BoundaryDiagnostic {}

impl Diagnostic for BoundaryDiagnostic {
    fn severity(&self) -> Severity {
        self.severity
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("code", "math_diagnostics::boundary_overflow");
        visitor.record_usize("dim", self.dim);
        visitor.record_f64("value", self.value);
    }
}

#[derive(Default)]
struct StackCountingVisitor {
    fields: usize,
    last_usize: usize,
    last_f64: f64,
}

impl DiagnosticVisitor for StackCountingVisitor {
    fn record_str(&mut self, _key: &str, _value: &str) {
        self.fields += 1;
    }

    fn record_usize(&mut self, _key: &str, value: usize) {
        self.fields += 1;
        self.last_usize = value;
    }

    fn record_f64(&mut self, _key: &str, value: f64) {
        self.fields += 1;
        self.last_f64 = value;
    }

    fn record_display(&mut self, _key: &str, _value: &dyn fmt::Display) {
        self.fields += 1;
    }
}

#[test]
#[verified_engine::verified]
fn security_diagnostic_visitor_zero_alloc_and_extreme_values() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let diag = BoundaryDiagnostic {
        severity: Severity::Error,
        dim: usize::MAX,
        value: sub,
    };

    let (visitor, _) = VerifiedEngine::run_verified(|| {
        let mut v = StackCountingVisitor::default();
        diag.visit_fields(&mut v);
        v
    });

    assert_eq!(diag.severity(), Severity::Error);
    assert_eq!(visitor.fields, 3);
    assert_eq!(visitor.last_usize, usize::MAX);
    assert_eq!(visitor.last_f64, sub);

    let nan_diag = BoundaryDiagnostic {
        severity: Severity::Warning,
        dim: 0,
        value: f64::NAN,
    };
    let meta = collect_diagnostic_metadata(&nan_diag);
    assert_eq!(
        meta.get("code").map(String::as_str),
        Some("math_diagnostics::boundary_overflow")
    );
    assert_eq!(meta.get("dim").map(String::as_str), Some("0"));
    assert_eq!(meta.get("value").map(String::as_str), Some("NaN"));
}
