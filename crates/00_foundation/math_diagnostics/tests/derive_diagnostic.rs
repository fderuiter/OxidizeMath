//! Integration tests for `#[derive(Diagnostic)]` leaf and umbrella modes.
#![cfg(feature = "derive")]

use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

#[cfg(feature = "std")]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[derive(Debug, Diagnostic)]
#[diagnostic(severity = "Warning")]
enum LeafError {
    Mild,
    #[diagnostic(severity = "Fatal")]
    Critical {
        #[diagnostic(record)]
        code: u32,
    },
}

impl fmt::Display for LeafError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mild => f.write_str("mild"),
            Self::Critical { code } => write!(f, "critical:{code}"),
        }
    }
}

impl core::error::Error for LeafError {}

#[derive(Debug, Diagnostic)]
enum SubUmbrella {
    #[diagnostic(delegate)]
    Leaf(LeafError),
}

impl From<LeafError> for SubUmbrella {
    fn from(err: LeafError) -> Self {
        Self::Leaf(err)
    }
}

impl fmt::Display for SubUmbrella {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Leaf(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl core::error::Error for SubUmbrella {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Leaf(e) => Some(e),
        }
    }
}

#[non_exhaustive]
#[derive(Debug, Diagnostic)]
#[diagnostic(umbrella, forward(Sub => [LeafError]))]
enum TopUmbrella {
    Sub(SubUmbrella),
}

impl fmt::Display for TopUmbrella {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sub(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl core::error::Error for TopUmbrella {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Sub(e) => Some(e),
        }
    }
}

struct StackCounter {
    strs: usize,
    displays: usize,
    u32s: usize,
}

impl DiagnosticVisitor for StackCounter {
    fn record_str(&mut self, _key: &str, _value: &str) {
        self.strs += 1;
    }

    fn record_display(&mut self, _key: &str, _value: &dyn fmt::Display) {
        self.displays += 1;
    }

    fn record_u32(&mut self, _key: &str, _value: u32) {
        self.u32s += 1;
    }
}

#[test]
fn derived_leaf_and_umbrella_delegate_without_std() {
    let top: TopUmbrella = LeafError::Critical { code: 42 }.into();
    assert_eq!(top.severity(), Severity::Fatal);
    assert_eq!(LeafError::Mild.severity(), Severity::Warning);

    let mut counter = StackCounter {
        strs: 0,
        displays: 0,
        u32s: 0,
    };
    top.visit_fields(&mut counter);
    assert_eq!(counter.u32s, 1);
    assert!(counter.strs >= 3);
    assert!(counter.displays >= 2);
}

#[cfg(feature = "std")]
#[test]
fn derived_umbrella_records_umbrella_type_and_zero_allocs() {
    let top: TopUmbrella = LeafError::Critical { code: 7 }.into();
    let meta = top.metadata();
    assert_eq!(
        meta.get("umbrella_type").map(String::as_str),
        Some("TopUmbrella")
    );
    assert_eq!(meta.get("code").map(String::as_str), Some("7"));
    assert_eq!(
        meta.get("root_error_type").map(String::as_str),
        Some("LeafError")
    );

    let (sev, _metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        let mut counter = StackCounter {
            strs: 0,
            displays: 0,
            u32s: 0,
        };
        top.visit_fields(&mut counter);
        top.severity()
    });
    assert_eq!(sev, Severity::Fatal);
}
