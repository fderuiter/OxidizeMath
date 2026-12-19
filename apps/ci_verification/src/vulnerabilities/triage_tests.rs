use super::lockfile::{classify_active_crates_io_packages, collect_active_crates_io_packages};
use super::triage::{
    DependencyScopes, TriagePriority, build_sorted_findings, compute_triage_priority,
    parse_cisa_kev_cves, parse_first_epss_scores, parse_osv_vuln_details,
};
use std::collections::{BTreeMap, BTreeSet};

const SAMPLE_SCOPED_LOCK: &str = r#"
[[package]]
name = "rt-crate"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "build-crate"
version = "2.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "dev-crate"
version = "3.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "inactive-crate"
version = "0.1.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
"#;

#[test]
fn test_classify_active_crates_io_packages_distinguishes_runtime_build_and_dev() {
    let runtime: BTreeSet<_> = [("rt-crate".to_string(), "1.0.0".to_string())].into();
    let runtime_and_build: BTreeSet<_> = [
        ("rt-crate".to_string(), "1.0.0".to_string()),
        ("build-crate".to_string(), "2.0.0".to_string()),
    ]
    .into();
    let all: BTreeSet<_> = [
        ("rt-crate".to_string(), "1.0.0".to_string()),
        ("build-crate".to_string(), "2.0.0".to_string()),
        ("dev-crate".to_string(), "3.0.0".to_string()),
    ]
    .into();

    let classified =
        classify_active_crates_io_packages(SAMPLE_SCOPED_LOCK, &runtime, &runtime_and_build, &all)
            .unwrap();
    assert_eq!(classified.len(), 3);

    let by_name: BTreeMap<_, _> = classified.into_iter().map(|p| (p.name, p.scopes)).collect();
    assert_eq!(by_name["rt-crate"].label(), "runtime");
    assert!(by_name["rt-crate"].runtime && !by_name["rt-crate"].build && !by_name["rt-crate"].dev);
    assert_eq!(by_name["build-crate"].label(), "build");
    assert!(
        !by_name["build-crate"].runtime
            && by_name["build-crate"].build
            && !by_name["build-crate"].dev
    );
    assert_eq!(by_name["dev-crate"].label(), "dev");
    assert!(
        !by_name["dev-crate"].runtime && !by_name["dev-crate"].build && by_name["dev-crate"].dev
    );
}

#[test]
fn test_collect_active_crates_io_packages_in_workspace_separates_scopes() {
    let ws_root = crate::workspace_root_dir();
    let pkgs = collect_active_crates_io_packages(&ws_root).expect("collect active packages");
    assert!(
        pkgs.iter().any(|p| p.scopes.runtime),
        "Expected at least one runtime crates.io dependency"
    );
    assert!(
        pkgs.iter().any(|p| p.scopes.dev),
        "Expected at least one dev-only crates.io dependency"
    );
}

#[test]
fn test_osv_kev_epss_parsing_and_deterministic_priority_sorting() {
    let osv_kev = serde_json::json!({
        "id": "RUSTSEC-2026-9999",
        "aliases": ["CVE-2026-1234", "GHSA-xxxx-yyyy-zzzz"],
        "database_specific": { "severity": "HIGH" }
    });
    let details_kev = parse_osv_vuln_details("RUSTSEC-2026-9999", &osv_kev);
    assert_eq!(details_kev.severity, "HIGH");
    assert_eq!(details_kev.cve_aliases, vec!["CVE-2026-1234"]);

    let osv_info = serde_json::json!({
        "id": "RUSTSEC-2024-0436",
        "database_specific": { "informational": "unmaintained" }
    });
    let details_info = parse_osv_vuln_details("RUSTSEC-2024-0436", &osv_info);
    assert_eq!(details_info.severity, "INFORMATIONAL");
    assert_eq!(details_info.informational.as_deref(), Some("unmaintained"));

    let kev_set = parse_cisa_kev_cves(&serde_json::json!({
        "vulnerabilities": [{ "cveID": "CVE-2026-1234" }]
    }));
    let epss_map = parse_first_epss_scores(&serde_json::json!({
        "data": [{ "cve": "CVE-2026-1234", "epss": "0.8421" }]
    }));

    let mut details_by_id = BTreeMap::new();
    details_by_id.insert("RUSTSEC-2026-9999".to_string(), details_kev);
    details_by_id.insert("RUSTSEC-2024-0436".to_string(), details_info);

    let dev_scope = DependencyScopes {
        runtime: false,
        build: false,
        dev: true,
    };
    let raw = vec![
        (
            "dev-tool".to_string(),
            "0.1.0".to_string(),
            "RUSTSEC-2024-0436".to_string(),
            dev_scope,
        ),
        (
            "prod-lib".to_string(),
            "1.2.3".to_string(),
            "RUSTSEC-2026-9999".to_string(),
            DependencyScopes::runtime_only(),
        ),
    ];
    let sorted = build_sorted_findings(&raw, &details_by_id, &kev_set, &epss_map);
    assert_eq!(sorted[0].package, "prod-lib");
    assert_eq!(sorted[0].priority, TriagePriority::P0Critical);
    let line = sorted[0].format_line();
    assert!(
        line.contains("P0-CRITICAL") && line.contains("scope=runtime") && line.contains("kev=YES")
    );
    assert!(line.contains("epss=84.21%"));
    assert_eq!(sorted[1].priority, TriagePriority::P4Informational);
    assert_eq!(
        compute_triage_priority(dev_scope, "HIGH", None, false, None),
        TriagePriority::P2Medium
    );
}

#[cfg(feature = "advisories")]
fn spawn_counting_server(
    body: &'static str,
    max_requests: usize,
) -> (
    String,
    std::sync::Arc<std::sync::atomic::AtomicUsize>,
    std::thread::JoinHandle<()>,
) {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let addr = listener.local_addr().expect("local addr");
    let count = Arc::new(AtomicUsize::new(0));
    let c = count.clone();
    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            if let Ok((mut stream, _)) = listener.accept() {
                c.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        }
    });
    (format!("http://{addr}"), count, handle)
}

#[cfg(feature = "advisories")]
#[test]
fn test_enrichment_network_calls_skipped_on_clean_batch_and_run_on_hits() {
    use super::execute_osv_batches_with_endpoints;
    use super::triage::{ActiveCratesIoPackage, TriageEndpoints};
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    let pkgs = vec![ActiveCratesIoPackage {
        name: "demo".to_string(),
        version: "1.0.0".to_string(),
        scopes: DependencyScopes::runtime_only(),
    }];
    let queries = vec![serde_json::json!({
        "package": { "name": "demo", "ecosystem": "crates.io" },
        "version": "1.0.0"
    })];

    let (batch_clean_url, _, h_clean) = spawn_counting_server(r#"{"results":[{"vulns":[]}]}"#, 1);
    let unused_ep = TriageEndpoints {
        osv_vuln_base_url: "http://127.0.0.1:9/v1/vulns".to_string(),
        cisa_kev_url: "http://127.0.0.1:9/kev.json".to_string(),
        first_epss_base_url: "http://127.0.0.1:9/epss".to_string(),
    };
    assert!(execute_osv_batches_with_endpoints(
        &queries,
        &pkgs,
        &batch_clean_url,
        Duration::from_secs(2),
        &[],
        Some(&unused_ep),
    ));
    let _ = h_clean.join();

    let (batch_hit_url, _, h_batch) =
        spawn_counting_server(r#"{"results":[{"vulns":[{"id":"RUSTSEC-2026-9999"}]}]}"#, 1);
    let (osv_detail_url, detail_hits, h_detail) = spawn_counting_server(
        r#"{"id":"RUSTSEC-2026-9999","aliases":["CVE-2026-1234"],"database_specific":{"severity":"CRITICAL"}}"#,
        1,
    );
    let (kev_url, kev_hits, h_kev) =
        spawn_counting_server(r#"{"vulnerabilities":[{"cveID":"CVE-2026-1234"}]}"#, 1);
    let (epss_url, epss_hits, h_epss) =
        spawn_counting_server(r#"{"data":[{"cve":"CVE-2026-1234","epss":"0.91"}]}"#, 1);

    let ep = TriageEndpoints {
        osv_vuln_base_url: osv_detail_url,
        cisa_kev_url: kev_url,
        first_epss_base_url: epss_url,
    };
    assert!(!execute_osv_batches_with_endpoints(
        &queries,
        &pkgs,
        &batch_hit_url,
        Duration::from_secs(2),
        &[],
        Some(&ep),
    ));
    for h in [h_batch, h_detail, h_kev, h_epss] {
        let _ = h.join();
    }
    assert_eq!(detail_hits.load(Ordering::SeqCst), 1);
    assert_eq!(kev_hits.load(Ordering::SeqCst), 1);
    assert_eq!(epss_hits.load(Ordering::SeqCst), 1);
}
