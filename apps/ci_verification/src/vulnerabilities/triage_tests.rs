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
fn parse_content_length(headers: &[u8]) -> usize {
    let text = String::from_utf8_lossy(headers);
    for line in text.split("\r\n") {
        if let Some((name, value)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
            && let Ok(len) = value.trim().parse::<usize>()
        {
            return len;
        }
    }
    0
}

#[cfg(feature = "advisories")]
fn read_http_request(stream: &mut std::net::TcpStream) {
    use std::io::Read;
    const MAX_REQUEST_BYTES: usize = 64 * 1024;

    let mut req = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let mut expected_total: Option<usize> = None;

    while req.len() < MAX_REQUEST_BYTES {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                req.extend_from_slice(&chunk[..n]);
                if expected_total.is_none()
                    && let Some(pos) = req.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let body_len = parse_content_length(&req[..pos]);
                    expected_total = Some((pos + 4 + body_len).min(MAX_REQUEST_BYTES));
                }
                if let Some(total) = expected_total
                    && req.len() >= total
                {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

#[cfg(feature = "advisories")]
fn handle_mock_connection(mut stream: std::net::TcpStream, body: &'static str) {
    use std::io::{Read, Write};
    use std::net::Shutdown;
    use std::time::Duration;

    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    read_http_request(&mut stream);

    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let mut drain = [0u8; 256];
    while let Ok(n) = stream.read(&mut drain) {
        if n == 0 {
            break;
        }
    }
}

#[cfg(feature = "advisories")]
struct MockHttpServer {
    url: String,
    hits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "advisories")]
impl MockHttpServer {
    fn spawn(body: &'static str, max_requests: usize) -> Self {
        use std::io::ErrorKind;
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::thread;
        use std::time::Duration;

        const MAX_IDLE_POLLS: usize = 3_000;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener
            .set_nonblocking(true)
            .expect("set mock listener nonblocking");
        let addr = listener.local_addr().expect("local addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let hits_bg = hits.clone();
        let stop_bg = stop.clone();

        let handle = thread::spawn(move || {
            let mut served = 0;
            let mut idle_polls = 0;
            while served < max_requests
                && !stop_bg.load(Ordering::Acquire)
                && idle_polls < MAX_IDLE_POLLS
            {
                match listener.accept() {
                    Ok((stream, _)) => {
                        hits_bg.fetch_add(1, Ordering::SeqCst);
                        served += 1;
                        idle_polls = 0;
                        handle_mock_connection(stream, body);
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        idle_polls += 1;
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            url: format!("http://{addr}"),
            hits,
            stop,
            handle: Some(handle),
        }
    }

    fn url(&self) -> String {
        self.url.clone()
    }

    fn finish(mut self) -> usize {
        use std::sync::atomic::Ordering;

        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.hits.load(Ordering::SeqCst)
    }
}

#[cfg(feature = "advisories")]
impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(feature = "advisories")]
#[test]
fn test_enrichment_network_calls_skipped_on_clean_batch_and_run_on_hits() {
    use super::execute_osv_batches_with_endpoints;
    use super::triage::{ActiveCratesIoPackage, TriageEndpoints};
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

    let clean_srv = MockHttpServer::spawn(r#"{"results":[{"vulns":[]}]}"#, 1);
    let unused_ep = TriageEndpoints {
        osv_vuln_base_url: "http://127.0.0.1:9/v1/vulns".to_string(),
        cisa_kev_url: "http://127.0.0.1:9/kev.json".to_string(),
        first_epss_base_url: "http://127.0.0.1:9/epss".to_string(),
    };
    assert!(execute_osv_batches_with_endpoints(
        &queries,
        &pkgs,
        &clean_srv.url(),
        Duration::from_secs(5),
        &[],
        Some(&unused_ep),
    ));
    assert_eq!(clean_srv.finish(), 1);

    let batch_srv =
        MockHttpServer::spawn(r#"{"results":[{"vulns":[{"id":"RUSTSEC-2026-9999"}]}]}"#, 1);
    let detail_srv = MockHttpServer::spawn(
        r#"{"id":"RUSTSEC-2026-9999","aliases":["CVE-2026-1234"],"database_specific":{"severity":"CRITICAL"}}"#,
        1,
    );
    let kev_srv = MockHttpServer::spawn(r#"{"vulnerabilities":[{"cveID":"CVE-2026-1234"}]}"#, 1);
    let epss_srv = MockHttpServer::spawn(r#"{"data":[{"cve":"CVE-2026-1234","epss":"0.91"}]}"#, 1);

    let ep = TriageEndpoints {
        osv_vuln_base_url: detail_srv.url(),
        cisa_kev_url: kev_srv.url(),
        first_epss_base_url: epss_srv.url(),
    };
    assert!(!execute_osv_batches_with_endpoints(
        &queries,
        &pkgs,
        &batch_srv.url(),
        Duration::from_secs(5),
        &[],
        Some(&ep),
    ));
    assert_eq!(batch_srv.finish(), 1);
    assert_eq!(detail_srv.finish(), 1);
    assert_eq!(kev_srv.finish(), 1);
    assert_eq!(epss_srv.finish(), 1);
}

#[cfg(feature = "advisories")]
#[test]
fn test_mock_http_server_drains_fragmented_post_and_stops_promptly_when_idle() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let idle_srv = MockHttpServer::spawn(r#"{"ok":true}"#, 1);
    assert_eq!(idle_srv.finish(), 0);

    let post_srv = MockHttpServer::spawn(r#"{"ok":true}"#, 1);
    let addr = post_srv.url().trim_start_matches("http://").to_string();
    let mut stream = TcpStream::connect(&addr).expect("connect to mock server");
    let body = r#"{"queries":[{"package":{"name":"demo"}}]}"#;
    let headers = format!(
        "POST / HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(headers.as_bytes()).expect("write headers");
    stream.flush().expect("flush headers");
    std::thread::sleep(Duration::from_millis(20));
    stream.write_all(body.as_bytes()).expect("write body");
    stream.flush().expect("flush body");

    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read response");
    assert!(resp.ends_with(r#"{"ok":true}"#), "unexpected resp: {resp}");
    assert_eq!(post_srv.finish(), 1);
}
