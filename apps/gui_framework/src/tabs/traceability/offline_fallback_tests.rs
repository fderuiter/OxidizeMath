use super::{web_snapshot, TraceabilityScanState, TraceabilityTab};

#[test]
fn test_web_fetch_error_falls_back_to_embedded_traceability_report() {
    let resolved = web_snapshot::resolve_web_fetch_with_embedded_fallback(Err(
        "Failed to fetch traceability_manifest.json: offline".to_string(),
    ));
    let (report, cert) = resolved.expect("offline web fetch should fall back to embedded report");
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
