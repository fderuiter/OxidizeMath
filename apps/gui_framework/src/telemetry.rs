//! Thread-tagged telemetry dispatch and test-isolated polling for `MathExplorerApp`.
//!
//! Ensures every GUI telemetry event records its originating thread identity and
//! prevents concurrent test threads' simulation divergence diagnostics from leaking
//! into unrelated `MathExplorerApp::update` accessibility announcements or panel state.

use federated_registry::{global_registry, Severity, TelemetryEvent};
use std::collections::HashMap;

#[derive(Debug)]
struct GuiTelemetryDiagnostic {
    severity: Severity,
    message: String,
    metadata: HashMap<String, String>,
}

impl std::fmt::Display for GuiTelemetryDiagnostic {
    #[oxidizemath::verified_engine::verified(alloc_ok = "GUI state and presentation plumbing")]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GuiTelemetryDiagnostic {}

impl oxidizemath::diagnostics::Diagnostic for GuiTelemetryDiagnostic {
    fn severity(&self) -> Severity {
        self.severity
    }

    fn visit_fields(&self, visitor: &mut dyn oxidizemath::diagnostics::DiagnosticVisitor) {
        for (key, value) in &self.metadata {
            visitor.record_str(key, value);
        }
    }
}

/// Returns a non-empty label identifying the calling thread by name or `ThreadId`.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn current_thread_label() -> Option<String> {
    let current = std::thread::current();
    Some(
        current
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("{:?}", current.id())),
    )
}

/// Dispatches any domain or engine [`oxidizemath::diagnostics::Diagnostic`] through
/// [`oxidizemath::diagnostics::DiagnosticBus::emit_diagnostic_with_source`], forwarding the
/// structured event to [`federated_registry::global_registry`] with thread isolation intact.
pub fn emit_diagnostic<D: oxidizemath::diagnostics::Diagnostic + ?Sized>(
    source: &str,
    diagnostic: &D,
) {
    let _ = global_registry();
    oxidizemath::diagnostics::global_bus().emit_diagnostic_with_source(source, diagnostic);
}

/// Emits a structured [`TelemetryEvent`] tagged with the calling thread's identity via [`DiagnosticBus`](oxidizemath::diagnostics::DiagnosticBus).
pub fn emit_telemetry(
    source: &str,
    severity: Severity,
    message: String,
    metadata: HashMap<String, String>,
) {
    let diag = GuiTelemetryDiagnostic {
        severity,
        message,
        metadata,
    };
    emit_diagnostic(source, &diag);
}

/// Polls pending [`TelemetryEvent`] records destined for `MathExplorerApp::update`.
#[cfg(not(any(test, feature = "test-support")))]
pub fn poll_app_telemetry() -> Vec<TelemetryEvent> {
    global_registry().try_recv_all()
}

/// Polls pending [`TelemetryEvent`] records for the active test thread, preserving
/// events emitted by unrelated parallel test threads in the shared registry queue.
#[cfg(any(test, feature = "test-support"))]
pub fn poll_app_telemetry() -> Vec<TelemetryEvent> {
    let _read_guard = crate::test_isolation::read_telemetry_registry_for_poll();
    let allow_untagged = crate::test_isolation::holds_telemetry_registry_lock();
    let current = current_thread_label();
    let mut local = Vec::new();
    for ev in global_registry().try_recv_all() {
        if (allow_untagged && ev.thread_name.is_none()) || ev.thread_name == current {
            local.push(ev);
        } else {
            global_registry().emit(ev);
        }
    }
    local
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn test_poll_app_telemetry_isolates_foreign_thread_events() {
        let _guard = crate::test_isolation::lock_telemetry_registry_test();
        let _ = global_registry().try_recv_all();

        std::thread::Builder::new()
            .name("foreign_divergence_test_thread".to_string())
            .spawn(|| {
                emit_telemetry(
                    "OdeSolverTool",
                    Severity::Error,
                    "Simulation diverged on foreign thread".to_string(),
                    HashMap::new(),
                );
            })
            .expect("spawn foreign thread")
            .join()
            .expect("join foreign thread");

        emit_telemetry(
            "LocalAppSource",
            Severity::Warning,
            "Same-thread warning".to_string(),
            HashMap::new(),
        );
        global_registry().emit(TelemetryEvent {
            source: "DirectUntaggedTest".to_string(),
            severity: Severity::Info,
            message: "Untagged direct event".to_string(),
            metadata: HashMap::new(),
            thread_name: None,
        });

        let events = poll_app_telemetry();
        assert!(
            !events.iter().any(|e| e.source == "OdeSolverTool"),
            "Foreign test thread telemetry must not leak into poll_app_telemetry"
        );
        assert!(events
            .iter()
            .any(|e| e.source == "LocalAppSource" && e.thread_name == current_thread_label()));
        assert!(events.iter().any(|e| e.source == "DirectUntaggedTest"));
        let requeued = global_registry().try_recv_all();
        assert!(requeued.iter().any(|e| e.source == "OdeSolverTool"));
    }

    #[test]
    fn test_emit_diagnostic_bridges_domain_errors_with_thread_isolation() {
        let _guard = crate::test_isolation::lock_telemetry_registry_test();
        let _ = global_registry().try_recv_all();

        std::thread::Builder::new()
            .name("foreign_domain_diag_thread".to_string())
            .spawn(|| {
                let foreign_err = oxidizemath::engine_linalg::LinalgError::WorkspaceTooSmall {
                    required: 16,
                    available: 4,
                };
                emit_diagnostic("ForeignLinalgSolver", &foreign_err);
            })
            .expect("spawn foreign diagnostic thread")
            .join()
            .expect("join foreign diagnostic thread");

        let local_err = oxidizemath::engine_opt::error::FitError::from(
            oxidizemath::engine_linalg::LinalgError::SingularMatrix,
        );
        emit_diagnostic("LocalDomainSolver", &local_err);

        let events = poll_app_telemetry();
        assert!(
            !events.iter().any(|e| e.source == "ForeignLinalgSolver"),
            "Foreign thread domain diagnostic must remain isolated from local poll_app_telemetry"
        );
        let local_ev = events
            .iter()
            .find(|e| e.source == "LocalDomainSolver")
            .expect("local domain diagnostic forwarded to federated_registry");
        assert_eq!(local_ev.severity, Severity::Error);
        assert_eq!(
            local_ev.metadata.get("code").map(String::as_str),
            Some("LINALG-004")
        );
        assert_eq!(
            local_ev.metadata.get("wrapper_code").map(String::as_str),
            Some("MATH-FIT-006")
        );
        assert_eq!(
            local_ev.metadata.get("root_error_type").map(String::as_str),
            Some("LinalgError")
        );
        assert_eq!(
            local_ev.metadata.get("error_type").map(String::as_str),
            Some("FitError")
        );
        assert!(local_ev.metadata.contains_key("root_description"));
        assert_eq!(local_ev.thread_name, current_thread_label());

        let requeued = global_registry().try_recv_all();
        let foreign_ev = requeued
            .iter()
            .find(|e| e.source == "ForeignLinalgSolver")
            .expect("foreign domain diagnostic preserved in shared registry");
        assert_eq!(
            foreign_ev.metadata.get("code").map(String::as_str),
            Some("LINALG-002")
        );
        assert_eq!(
            foreign_ev.metadata.get("required").map(String::as_str),
            Some("16")
        );
    }
}
