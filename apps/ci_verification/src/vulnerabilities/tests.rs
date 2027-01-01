use super::lockfile::{
    check_lockfile_sources_and_duplicates, check_metadata_licenses_json, evaluate_spdx_expression,
    parse_cargo_tree_external_packages,
};
use super::*;
use crate::config::{IgnoredAdvisoryEntry, SecurityConfig};
use std::collections::BTreeSet;
#[cfg(feature = "advisories")]
use std::io::{Read, Write};
#[cfg(feature = "advisories")]
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "advisories")]
use std::thread;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempLockFile {
    path: std::path::PathBuf,
}

impl TempLockFile {
    fn new(content: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let filename = format!("test_cargo_{}_{}.lock", std::process::id(), id);
        let path = std::env::temp_dir().join(filename);
        fs::write(&path, content).expect("Failed to write temporary test lock file");
        Self { path }
    }
}

impl Drop for TempLockFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[cfg(feature = "advisories")]
fn spawn_mock_server_batches(
    status_line: &'static str,
    body: &'static str,
    expected_requests: usize,
) -> (String, std::sync::Arc<AtomicUsize>, thread::JoinHandle<()>) {
    let listener =
        TcpListener::bind("127.0.0.1:0").expect("Failed to bind mock server TCP listener");
    let addr = listener
        .local_addr()
        .expect("Failed to retrieve local address");
    let url = format!("http://{addr}");
    let count = std::sync::Arc::new(AtomicUsize::new(0));
    let count_clone = count.clone();

    let handle = thread::spawn(move || {
        for _ in 0..expected_requests {
            if let Ok((mut stream, _)) = listener.accept() {
                count_clone.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let response = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
                let mut drain = [0u8; 512];
                while let Ok(n) = stream.read(&mut drain) {
                    if n == 0 {
                        break;
                    }
                }
            }
        }
    });

    (url, count, handle)
}

#[cfg(feature = "advisories")]
fn spawn_mock_server(
    status_line: &'static str,
    body: &'static str,
) -> (String, thread::JoinHandle<()>) {
    let (url, _, handle) = spawn_mock_server_batches(status_line, body, 1);
    (url, handle)
}

#[cfg(feature = "advisories")]
const SAMPLE_LOCK_WITH_CRATES: &str = r#"
[[package]]
name = "vulnerable-crate"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
"#;

const VALID_SHA256: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[cfg(feature = "advisories")]
#[test]
fn test_missing_and_invalid_cargo_lock_fail() {
    let missing = std::env::temp_dir().join("nonexistent_cargo_lock_path_123456.lock");
    assert!(!check_osv_vulnerabilities_with_path_and_url(
        &missing,
        "http://127.0.0.1:9"
    ));

    let lock = TempLockFile::new("invalid toml syntax [[[[");
    assert!(!check_osv_vulnerabilities_with_path_and_url(
        &lock.path,
        "http://127.0.0.1:9"
    ));
}

#[cfg(feature = "advisories")]
#[test]
fn test_empty_crates_io_packages_passes() {
    let lock = TempLockFile::new("[[package]]\nname = \"local-only\"\nversion = \"0.1.0\"\n");
    assert!(check_osv_vulnerabilities_with_path_and_url(
        &lock.path,
        "http://127.0.0.1:9"
    ));
}

#[cfg(feature = "advisories")]
#[test]
fn test_network_and_http_failures_fail_closed() {
    let lock = TempLockFile::new(SAMPLE_LOCK_WITH_CRATES);
    let listener = TcpListener::bind("127.0.0.1:0").expect("Failed to bind unused port");
    let addr = listener.local_addr().expect("Failed to get addr");
    drop(listener);
    assert!(!check_osv_vulnerabilities_with_path_and_url(
        &lock.path,
        &format!("http://{addr}")
    ));

    let (url_500, h500) = spawn_mock_server("500 Internal Server Error", r#"{"error":"boom"}"#);
    assert!(!check_osv_vulnerabilities_with_path_and_url(
        &lock.path, &url_500
    ));
    let _ = h500.join();

    let (url_404, h404) = spawn_mock_server("404 Not Found", r#"{"error":"not found"}"#);
    assert!(!check_osv_vulnerabilities_with_path_and_url(
        &lock.path, &url_404
    ));
    let _ = h404.join();

    let (url_bad_json, hjson) = spawn_mock_server("200 OK", "not a valid json string");
    assert!(!check_osv_vulnerabilities_with_path_and_url(
        &lock.path,
        &url_bad_json
    ));
    let _ = hjson.join();
}

#[cfg(feature = "advisories")]
#[test]
fn test_empty_advisory_response_passes() {
    let lock = TempLockFile::new(SAMPLE_LOCK_WITH_CRATES);
    let (url, handle) = spawn_mock_server("200 OK", r#"{"results":[{"vulns":[]}]}"#);
    assert!(check_osv_vulnerabilities_with_path_and_url(
        &lock.path, &url
    ));
    let _ = handle.join();

    let res_json = serde_json::json!({ "results": [{ "vulns": [] }] });
    let pkg_names = vec![("vulnerable-crate".to_string(), "1.0.0".to_string())];
    assert!(parse_advisories(&res_json, &pkg_names));
}

#[cfg(feature = "advisories")]
#[test]
fn test_rustsec_and_ghsa_advisories_detected() {
    for adv_id in ["RUSTSEC-2024-0429", "GHSA-wrw7-89jp-8q8g"] {
        let lock = TempLockFile::new(SAMPLE_LOCK_WITH_CRATES);
        let body: &'static str = Box::leak(
            format!(r#"{{"results":[{{"vulns":[{{"id":"{adv_id}"}}]}}]}}"#).into_boxed_str(),
        );
        let (url, handle) = spawn_mock_server("200 OK", body);
        assert!(!check_osv_vulnerabilities_with_path_and_url(
            &lock.path, &url
        ));
        let _ = handle.join();

        let res_json = serde_json::json!({ "results": [{ "vulns": [{ "id": adv_id }] }] });
        let pkg_names = vec![("glib".to_string(), "0.18.5".to_string())];
        assert!(!parse_advisories(&res_json, &pkg_names));
    }
}

#[cfg(not(feature = "advisories"))]
#[test]
fn test_static_only_build_fails_closed_on_osv_advisory_checks() {
    let ws_root = crate::workspace_root_dir();
    assert!(!check_osv_vulnerabilities());
    assert!(!check_osv_vulnerabilities_in_workspace(
        &ws_root,
        "http://127.0.0.1:9"
    ));
    let msg = advisories_feature_required_msg("check-vulnerabilities");
    assert!(msg.contains("--features advisories"));

    let empty_json = serde_json::json!({ "results": [{ "vulns": [] }] });
    let pkg_names = vec![("vulnerable-crate".to_string(), "1.0.0".to_string())];
    assert!(parse_advisories(&empty_json, &pkg_names));

    let vuln_json =
        serde_json::json!({ "results": [{ "vulns": [{ "id": "RUSTSEC-2024-0429" }] }] });
    let glib_pkg = vec![("glib".to_string(), "0.18.5".to_string())];
    assert!(!parse_advisories(&vuln_json, &glib_pkg));
}

#[test]
fn test_whitelisted_advisories_enforce_crate_binding_and_documented_reasons() {
    let entries = load_ignored_advisories_from_whitelist(None).expect("load whitelist advisories");
    assert_eq!(entries.len(), 7);
    assert!(entries.iter().all(|e| !e.reason.trim().is_empty()));

    let res_json = serde_json::json!({
        "results": [
            { "vulns": [{ "id": "RUSTSEC-2026-0192" }] },
            { "vulns": [{ "id": "RUSTSEC-2026-0543" }] }
        ]
    });
    let matching_pkgs = vec![
        ("ttf-parser".to_string(), "0.25.1".to_string()),
        ("chrono".to_string(), "0.4.38".to_string()),
    ];
    assert!(parse_advisories_with_allowlist(
        &res_json,
        &matching_pkgs,
        &entries
    ));

    let mismatched_pkgs = vec![
        ("other-crate".to_string(), "1.0.15".to_string()),
        ("chrono".to_string(), "0.4.38".to_string()),
    ];
    assert!(
        !parse_advisories_with_allowlist(&res_json, &mismatched_pkgs, &entries),
        "Advisory allowlist entry bound to `ttf-parser` must not silence `other-crate`"
    );

    let custom_allowlist = vec![IgnoredAdvisoryEntry {
        id: "RUSTSEC-2099-0001".to_string(),
        krate: "demo-crate".to_string(),
        reason: "Audited test fixture".to_string(),
        expires_on: "2099-12-31".to_string(),
        review_by: Some("2099-06-30".to_string()),
    }];
    let custom_json =
        serde_json::json!({ "results": [{ "vulns": [{ "id": "RUSTSEC-2099-0001" }] }] });
    let demo_pkg = vec![("demo-crate".to_string(), "0.1.0".to_string())];
    assert!(parse_advisories_with_allowlist(
        &custom_json,
        &demo_pkg,
        &custom_allowlist
    ));
}

#[cfg(feature = "advisories")]
#[test]
fn test_timeout_and_batch_chunking() {
    let lock = TempLockFile::new(SAMPLE_LOCK_WITH_CRATES);
    let listener = TcpListener::bind("127.0.0.1:0").expect("Failed to bind mock server");
    let addr = listener.local_addr().expect("Failed to get local address");
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            thread::sleep(Duration::from_millis(300));
        }
    });
    assert!(!check_osv_vulnerabilities_with_path_url_and_timeout(
        &lock.path,
        &format!("http://{addr}"),
        Duration::from_millis(50),
    ));
    let _ = handle.join();

    let mut lock_content = String::new();
    for i in 0..130 {
        lock_content.push_str(&format!(
            "[[package]]\nname = \"crate-{i}\"\nversion = \"1.0.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\n\n"
        ));
    }
    let big_lock = TempLockFile::new(&lock_content);
    let (url, count, batch_handle) = spawn_mock_server_batches("200 OK", r#"{"results":[]}"#, 2);
    assert!(check_osv_vulnerabilities_with_path_and_url(
        &big_lock.path,
        &url
    ));
    let _ = batch_handle.join();
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

#[test]
fn test_lockfile_source_checksum_and_duplicate_ceilings() {
    let cfg = SecurityConfig {
        allowed_sources: vec!["registry+https://github.com/rust-lang/crates.io-index".to_string()],
        allowed_licenses: vec!["MIT".to_string()],
        max_duplicate_crate_families: Some(1),
        max_host_duplicate_crate_families: None,
        required_security_crates: vec!["pure_math".to_string()],
        ignored_advisories: Vec::new(),
        toolchain_eol: None,
    };

    let ok_lock = TempLockFile::new(&format!(
        concat!(
            "[[package]]\nname = \"local-ws\"\nversion = \"0.1.0\"\n\n",
            "[[package]]\nname = \"dup\"\nversion = \"1.0.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"{0}\"\n\n",
            "[[package]]\nname = \"dup\"\nversion = \"2.0.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"{0}\"\n"
        ),
        VALID_SHA256
    ));
    assert_eq!(
        check_lockfile_sources_and_duplicates(&ok_lock.path, &cfg),
        Ok(1)
    );

    let mut tighter = cfg.clone();
    tighter.max_duplicate_crate_families = Some(0);
    assert!(check_lockfile_sources_and_duplicates(&ok_lock.path, &tighter).is_err());

    let git_lock = TempLockFile::new(
        "[[package]]\nname = \"rogue\"\nversion = \"0.1.0\"\nsource = \"git+https://example.com/rogue.git\"\n",
    );
    assert!(check_lockfile_sources_and_duplicates(&git_lock.path, &cfg).is_err());

    let bad_cs_lock = TempLockFile::new(
        "[[package]]\nname = \"tampered\"\nversion = \"0.1.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"not-hex\"\n",
    );
    assert!(check_lockfile_sources_and_duplicates(&bad_cs_lock.path, &cfg).is_err());
}

#[test]
fn test_spdx_expression_and_metadata_license_checks() {
    let allowed: BTreeSet<&str> = [
        "MIT",
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "BSD-3-Clause",
        "OFL-1.1",
        "Ubuntu-font-1.0",
    ]
    .into_iter()
    .collect();

    assert!(evaluate_spdx_expression("MIT OR Apache-2.0", &allowed));
    assert!(evaluate_spdx_expression("Apache-2.0/MIT", &allowed));
    assert!(evaluate_spdx_expression(
        "(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0",
        &allowed
    ));
    assert!(evaluate_spdx_expression(
        "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT",
        &allowed
    ));
    assert!(evaluate_spdx_expression(
        "MIT OR Apache-2.0 OR LGPL-2.1-or-later",
        &allowed
    ));
    assert!(!evaluate_spdx_expression("GPL-3.0-only", &allowed));
    assert!(!evaluate_spdx_expression("MIT AND GPL-3.0-only", &allowed));
    assert!(!evaluate_spdx_expression("(MIT OR Apache-2.0", &allowed));
    assert!(!evaluate_spdx_expression("", &allowed));

    let ok_meta = serde_json::json!({
        "packages": [
            { "name": "internal", "version": "0.1.0", "source": null, "license": "MIT" },
            { "name": "serde", "version": "1.0.0", "source": "registry+https://github.com/rust-lang/crates.io-index", "license": "MIT OR Apache-2.0" }
        ]
    });
    let allow_vec = vec!["MIT".to_string(), "Apache-2.0".to_string()];
    assert_eq!(check_metadata_licenses_json(&ok_meta, &allow_vec), Ok(2));

    let missing_ws_license = serde_json::json!({
        "packages": [
            { "name": "internal", "version": "0.1.0", "source": null, "license": null }
        ]
    });
    assert!(check_metadata_licenses_json(&missing_ws_license, &allow_vec).is_err());

    let copyleft_meta = serde_json::json!({
        "packages": [
            { "name": "bad", "version": "1.0.0", "source": "registry+https://github.com/rust-lang/crates.io-index", "license": "AGPL-3.0-only" }
        ]
    });
    assert!(check_metadata_licenses_json(&copyleft_meta, &allow_vec).is_err());
}

#[test]
fn test_active_graph_filters_unactivated_packages_and_parses_cargo_tree() {
    let meta = serde_json::json!({
        "workspace_members": ["ws#0.1.0"],
        "resolve": {
            "nodes": [
                { "id": "ws#0.1.0", "deps": [{ "pkg": "active#1.0.0" }] },
                { "id": "active#1.0.0", "deps": [] },
                { "id": "glam#0.14.0", "deps": [] }
            ]
        },
        "packages": [
            { "id": "ws#0.1.0", "name": "ws", "version": "0.1.0", "source": null },
            { "id": "active#1.0.0", "name": "active", "version": "1.0.0", "source": "registry+https://github.com/rust-lang/crates.io-index" },
            { "id": "glam#0.14.0", "name": "glam", "version": "0.14.0", "source": "registry+https://github.com/rust-lang/crates.io-index" }
        ]
    });
    let active = extract_active_crates_io_packages_from_metadata(&meta);
    assert_eq!(active, vec![("active".to_string(), "1.0.0".to_string())]);

    let tree_stdout = "oxidizemath v0.5.0 (/app/OxidizeMath/crates/04_bindings/oxidizemath)\nserde v1.0.229\nserde v1.0.229 (*)\n";
    let parsed = parse_cargo_tree_external_packages(tree_stdout);
    assert_eq!(parsed.len(), 1);
    assert!(parsed.contains(&("serde".to_string(), "1.0.229".to_string())));
}

#[test]
fn test_metadata_license_dependency_edge_compatibility() {
    let allow_vec = vec![
        "AGPL-3.0-or-later".to_string(),
        "GPL-3.0-or-later".to_string(),
        "MIT".to_string(),
        "Apache-2.0".to_string(),
    ];

    // Permissive crate with normal dependency on AGPL crate must fail closed.
    let bad_normal = serde_json::json!({
        "packages": [
            { "id": "perm#0.1.0", "name": "perm", "version": "0.1.0", "source": null, "license": "MIT OR Apache-2.0" },
            { "id": "core#0.1.0", "name": "core", "version": "0.1.0", "source": null, "license": "AGPL-3.0-or-later" }
        ],
        "resolve": {
            "nodes": [
                { "id": "perm#0.1.0", "deps": [{ "pkg": "core#0.1.0", "dep_kinds": [{ "kind": null }] }] },
                { "id": "core#0.1.0", "deps": [] }
            ]
        }
    });
    let err = check_metadata_licenses_json(&bad_normal, &allow_vec).unwrap_err();
    assert!(
        err.iter()
            .any(|m| m.contains("Incompatible license edge") && m.contains("perm")),
        "Expected incompatible edge error, got: {err:?}"
    );

    // Permissive crate with build dependency on GPL crate must fail closed.
    let bad_build = serde_json::json!({
        "packages": [
            { "id": "perm#0.1.0", "name": "perm", "version": "0.1.0", "source": null, "license": "MIT" },
            { "id": "gen#0.1.0", "name": "gen", "version": "0.1.0", "source": null, "license": "GPL-3.0-or-later" }
        ],
        "resolve": {
            "nodes": [
                { "id": "perm#0.1.0", "deps": [{ "pkg": "gen#0.1.0", "dep_kinds": [{ "kind": "build" }] }] },
                { "id": "gen#0.1.0", "deps": [] }
            ]
        }
    });
    assert!(check_metadata_licenses_json(&bad_build, &allow_vec).is_err());

    // Dev-dependency from permissive to AGPL is exempt; AGPL depending on permissive/AGPL is allowed.
    let ok_edges = serde_json::json!({
        "packages": [
            { "id": "perm#0.1.0", "name": "perm", "version": "0.1.0", "source": null, "license": "MIT OR Apache-2.0" },
            { "id": "agpl#0.1.0", "name": "agpl", "version": "0.1.0", "source": null, "license": "AGPL-3.0-or-later" },
            { "id": "ext#1.0.0", "name": "ext", "version": "1.0.0", "source": "registry+https://github.com/rust-lang/crates.io-index", "license": "MIT" }
        ],
        "resolve": {
            "nodes": [
                { "id": "perm#0.1.0", "deps": [{ "pkg": "agpl#0.1.0", "dep_kinds": [{ "kind": "dev" }] }] },
                { "id": "agpl#0.1.0", "deps": [{ "pkg": "ext#1.0.0", "dep_kinds": [{ "kind": null }] }] },
                { "id": "ext#1.0.0", "deps": [] }
            ]
        }
    });
    assert_eq!(check_metadata_licenses_json(&ok_edges, &allow_vec), Ok(3));
}
