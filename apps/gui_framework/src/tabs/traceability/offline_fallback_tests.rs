use super::{web_snapshot, TraceabilityScanState, TraceabilityTab};

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_native_embedded_traceability_fallback_loads_metadata() {
    let (report, cert) =
        web_snapshot::embedded_traceability().expect("native fallback manifest should load");
    assert!(
        report.scanned_files > 0 || !report.crate_maturity_tiers.is_empty(),
        "embedded traceability report should contain scanned metadata"
    );

    let mut tab = TraceabilityTab::default();
    tab.apply_scan_report(report);
    tab.certificate = cert;
    tab.state = TraceabilityScanState::Ready;
    assert_eq!(tab.state, TraceabilityScanState::Ready);
}

#[test]
fn test_web_fetch_error_surfaces_explicit_failure_state() {
    let err = web_snapshot::resolve_web_fetch_result(Err(
        "Failed loading ./traceability_manifest.json: offline".to_string(),
    ))
    .expect_err("web fetch error must surface explicit error instead of falling back");
    assert!(
        err.contains("./traceability_manifest.json") && err.contains("Retry"),
        "expected actionable fetch error message, got: {err}"
    );

    let tab = TraceabilityTab {
        state: TraceabilityScanState::Failed(err.clone()),
        ..Default::default()
    };
    assert_eq!(tab.error_message(), Some(err.as_str()));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_standalone_fallback_populates_paper_coverage_for_portal_links() {
    let links = crate::framework::theory_links::resolve_portal_paper_links(
        "PhyllotaxisLSystemTool",
        "biology",
    );
    assert!(
        links
            .iter()
            .any(|link| link.paper_name == "computational_biology.tex"),
        "Standalone gui_framework fallback must resolve computational_biology.tex from traceability.toml, got {links:?}"
    );
}
