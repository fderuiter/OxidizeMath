pub(crate) mod lockfile;
/// OSV vulnerability detail parsing, CISA KEV, and FIRST EPSS risk triage.
pub mod triage;

#[cfg(all(not(target_arch = "wasm32"), any(feature = "advisories", test)))]
use crate::config::{
    IgnoredAdvisoryEntry, WORKSPACE_WHITELIST_CANDIDATES, load_ci_whitelist_strict,
};
#[cfg(all(test, not(target_arch = "wasm32")))]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(all(test, not(target_arch = "wasm32")))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
use std::time::Duration;
#[cfg(all(test, not(target_arch = "wasm32"), feature = "advisories"))]
use toml::Value;

/// Maximum number of package queries sent in one OSV batch request.
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub const BATCH_SIZE: usize = 128;
/// HTTP request timeout for OSV vulnerability queries.
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Formats the guidance message shown when an advisory-gated command runs without `--features advisories`.
pub fn advisories_feature_required_msg(cmd: &str) -> String {
    format!(
        "`{cmd}` requires the `advisories` Cargo feature (`ureq` is not linked in static-only builds). Re-run with:\n  cargo run -p unified_verification --features advisories --bin unified_verification_advisories -- {cmd}"
    )
}

/// Checks active workspace crates.io dependencies against the OSV vulnerability database.
#[cfg(not(target_arch = "wasm32"))]
pub fn check_osv_vulnerabilities() -> bool {
    let ws_root = crate::workspace_root_dir();
    check_osv_vulnerabilities_in_workspace(&ws_root, "https://api.osv.dev/v1/querybatch")
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "advisories"))]
pub(crate) fn check_osv_vulnerabilities_with_path_and_url(lock_path: &Path, osv_url: &str) -> bool {
    check_osv_vulnerabilities_with_path_url_and_timeout(lock_path, osv_url, REQUEST_TIMEOUT)
}

#[cfg(all(not(target_arch = "wasm32"), any(feature = "advisories", test)))]
pub(crate) fn load_ignored_advisories_from_whitelist(
    whitelist_path: Option<&Path>,
) -> Result<Vec<IgnoredAdvisoryEntry>, String> {
    let parsed = load_ci_whitelist_strict(whitelist_path, WORKSPACE_WHITELIST_CANDIDATES)?;
    Ok(parsed
        .security
        .map(|sec| sec.ignored_advisories)
        .unwrap_or_default())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
fn build_osv_queries(
    packages: &[triage::ActiveCratesIoPackage],
) -> (Vec<serde_json::Value>, Vec<triage::ActiveCratesIoPackage>) {
    let mut queries = Vec::with_capacity(packages.len());
    let mut pkg_list = Vec::with_capacity(packages.len());
    for pkg in packages {
        queries.push(serde_json::json!({
            "package": {
                "name": pkg.name,
                "ecosystem": "crates.io"
            },
            "version": pkg.version
        }));
        pkg_list.push(pkg.clone());
    }
    (queries, pkg_list)
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "advisories"))]
fn extract_crates_io_packages(
    parsed: &Value,
) -> (Vec<serde_json::Value>, Vec<triage::ActiveCratesIoPackage>) {
    let mut pkgs = Vec::new();

    if let Some(packages) = parsed.get("package").and_then(|p| p.as_array()) {
        for pkg in packages {
            if let (Some(name), Some(version)) = (
                pkg.get("name").and_then(|n| n.as_str()),
                pkg.get("version").and_then(|v| v.as_str()),
            ) {
                let source = pkg.get("source").and_then(|s| s.as_str()).unwrap_or("");
                if source.contains("crates.io") {
                    pkgs.push(triage::ActiveCratesIoPackage {
                        name: name.to_string(),
                        version: version.to_string(),
                        scopes: triage::DependencyScopes::runtime_only(),
                    });
                }
            }
        }
    }

    build_osv_queries(&pkgs)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
fn collect_active_metadata_node_ids(meta: &serde_json::Value) -> BTreeSet<String> {
    let mut active = BTreeSet::new();
    let Some(nodes) = meta
        .get("resolve")
        .and_then(|r| r.get("nodes"))
        .and_then(serde_json::Value::as_array)
    else {
        return active;
    };
    let mut by_id: BTreeMap<&str, &serde_json::Value> = BTreeMap::new();
    for node in nodes {
        if let Some(id) = node.get("id").and_then(serde_json::Value::as_str) {
            by_id.insert(id, node);
        }
    }
    let mut queue: Vec<String> = meta
        .get("workspace_members")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    while let Some(id) = queue.pop() {
        if !active.insert(id.clone()) {
            continue;
        }
        if let Some(deps) = by_id
            .get(id.as_str())
            .and_then(|n| n.get("deps"))
            .and_then(serde_json::Value::as_array)
        {
            for dep in deps {
                if let Some(pkg_id) = dep.get("pkg").and_then(serde_json::Value::as_str)
                    && !active.contains(pkg_id)
                {
                    queue.push(pkg_id.to_string());
                }
            }
        }
    }
    active
}

/// Extracts active crates.io `(name, version)` pairs from `cargo metadata --format-version 1` JSON.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn extract_active_crates_io_packages_from_metadata(
    meta: &serde_json::Value,
) -> Vec<(String, String)> {
    let active_ids = collect_active_metadata_node_ids(meta);
    let Some(packages) = meta.get("packages").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    let mut seen = BTreeSet::new();
    for pkg in packages {
        let Some(id) = pkg.get("id").and_then(serde_json::Value::as_str) else {
            continue;
        };
        if !active_ids.is_empty() && !active_ids.contains(id) {
            continue;
        }
        let source = pkg
            .get("source")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if !source.contains("crates.io") {
            continue;
        }
        if let (Some(name), Some(version)) = (
            pkg.get("name").and_then(serde_json::Value::as_str),
            pkg.get("version").and_then(serde_json::Value::as_str),
        ) {
            seen.insert((name.to_string(), version.to_string()));
        }
    }
    seen.into_iter().collect()
}

#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
fn query_osv_batch(
    agent: &ureq::Agent,
    osv_url: &str,
    queries: &[serde_json::Value],
) -> Option<serde_json::Value> {
    let req_body = serde_json::json!({ "queries": queries });
    let mut res = match agent
        .post(osv_url)
        .header("Content-Type", "application/json")
        .send_json(req_body)
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Failed to query remote vulnerability database: {}", e);
            return None;
        }
    };

    let status = res.status().as_u16();
    if !(200..300).contains(&status) {
        eprintln!(
            "Remote vulnerability database returned HTTP status {}",
            status
        );
        return None;
    }

    match res.body_mut().read_json() {
        Ok(j) => Some(j),
        Err(e) => {
            eprintln!("Failed to deserialize OSV response JSON: {}", e);
            None
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
fn collect_unignored_from_batch(
    res_json: &serde_json::Value,
    pkg_chunk: &[triage::ActiveCratesIoPackage],
    allowlist: &[IgnoredAdvisoryEntry],
    unignored: &mut Vec<(String, String, String, triage::DependencyScopes)>,
) {
    let Some(results) = res_json.get("results").and_then(|r| r.as_array()) else {
        return;
    };
    for (i, result) in results.iter().enumerate() {
        let Some(vulns) = result.get("vulns").and_then(|v| v.as_array()) else {
            continue;
        };
        let (pkg_name, pkg_version, scopes) = pkg_chunk
            .get(i)
            .map(|p| (p.name.as_str(), p.version.as_str(), p.scopes))
            .unwrap_or(("unknown", "unknown", triage::DependencyScopes::default()));
        for vuln in vulns {
            let vuln_id = vuln.get("id").and_then(|id| id.as_str()).unwrap_or("");
            if let Some(entry) = allowlist
                .iter()
                .find(|entry| entry.id == vuln_id && entry.krate == pkg_name)
            {
                println!(
                    "[-] Ignoring audited advisory for {} {} [scope={}]: {} ({}; expires {})",
                    pkg_name,
                    pkg_version,
                    scopes.label(),
                    vuln_id,
                    entry.reason,
                    entry.expires_on
                );
                continue;
            }
            unignored.push((
                pkg_name.to_string(),
                pkg_version.to_string(),
                vuln_id.to_string(),
                scopes,
            ));
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub(crate) fn execute_osv_batches_with_endpoints(
    queries: &[serde_json::Value],
    pkg_list: &[triage::ActiveCratesIoPackage],
    osv_url: &str,
    timeout: Duration,
    allowlist: &[IgnoredAdvisoryEntry],
    endpoints: Option<&triage::TriageEndpoints>,
) -> bool {
    if queries.is_empty() {
        return true;
    }
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build();
    let agent: ureq::Agent = config.into();
    let mut unignored = Vec::new();

    for (query_chunk, pkg_chunk) in queries.chunks(BATCH_SIZE).zip(pkg_list.chunks(BATCH_SIZE)) {
        let Some(res_json) = query_osv_batch(&agent, osv_url, query_chunk) else {
            return false;
        };
        collect_unignored_from_batch(&res_json, pkg_chunk, allowlist, &mut unignored);
    }

    if unignored.is_empty() {
        return true;
    }

    let findings = triage::enrich_unignored_findings(&unignored, endpoints, timeout);
    for finding in &findings {
        println!("{}", finding.format_line());
    }
    false
}

#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
fn execute_osv_batches(
    queries: &[serde_json::Value],
    pkg_list: &[triage::ActiveCratesIoPackage],
    osv_url: &str,
    timeout: Duration,
    allowlist: &[IgnoredAdvisoryEntry],
) -> bool {
    let endpoints = triage::TriageEndpoints::for_osv_batch_url(osv_url);
    execute_osv_batches_with_endpoints(
        queries,
        pkg_list,
        osv_url,
        timeout,
        allowlist,
        endpoints.as_ref(),
    )
}

/// Checks active workspace crates.io dependencies in `ws_root` against `osv_url`.
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub fn check_osv_vulnerabilities_in_workspace(ws_root: &Path, osv_url: &str) -> bool {
    let allowlist = match load_ignored_advisories_from_whitelist(None) {
        Ok(entries) => entries,
        Err(err) => {
            eprintln!("Failed to load security advisory allowlist: {err}");
            return false;
        }
    };
    let active_pkgs = match lockfile::collect_active_crates_io_packages(ws_root) {
        Ok(pkgs) => pkgs,
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };
    let (queries, pkg_names) = build_osv_queries(&active_pkgs);
    execute_osv_batches(&queries, &pkg_names, osv_url, REQUEST_TIMEOUT, &allowlist)
}

/// Fails closed when `advisories` feature is not enabled.
#[cfg(all(not(target_arch = "wasm32"), not(feature = "advisories")))]
pub fn check_osv_vulnerabilities_in_workspace(_ws_root: &Path, _osv_url: &str) -> bool {
    eprintln!(
        "[!] {}",
        advisories_feature_required_msg("check-vulnerabilities")
    );
    false
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "advisories"))]
pub(crate) fn check_osv_vulnerabilities_with_path_url_and_timeout(
    lock_path: &Path,
    osv_url: &str,
    timeout: Duration,
) -> bool {
    let allowlist = match load_ignored_advisories_from_whitelist(None) {
        Ok(entries) => entries,
        Err(err) => {
            eprintln!("Failed to load security advisory allowlist: {err}");
            return false;
        }
    };

    let content = match fs::read_to_string(lock_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Failed to read {}: {}", lock_path.display(), e);
            return false;
        }
    };

    let parsed: Value = match toml::from_str(&content) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Failed to parse Cargo.lock: {}", e);
            return false;
        }
    };

    let (queries, pkg_names) = extract_crates_io_packages(&parsed);
    execute_osv_batches(&queries, &pkg_names, osv_url, timeout, &allowlist)
}

/// Parses an OSV batch response against an explicit allowlist of audited advisories.
#[cfg(all(not(target_arch = "wasm32"), any(feature = "advisories", test)))]
pub fn parse_advisories_with_allowlist(
    res_json: &serde_json::Value,
    pkg_names: &[(String, String)],
    allowlist: &[IgnoredAdvisoryEntry],
) -> bool {
    let mut passed = true;

    if let Some(results) = res_json.get("results").and_then(|r| r.as_array()) {
        for (i, result) in results.iter().enumerate() {
            let Some(vulns) = result.get("vulns").and_then(|v| v.as_array()) else {
                continue;
            };
            let (pkg_name, pkg_version) = pkg_names
                .get(i)
                .map(|(n, v)| (n.as_str(), v.as_str()))
                .unwrap_or(("unknown", "unknown"));
            for vuln in vulns {
                let vuln_id = vuln.get("id").and_then(|id| id.as_str()).unwrap_or("");
                if let Some(entry) = allowlist
                    .iter()
                    .find(|entry| entry.id == vuln_id && entry.krate == pkg_name)
                {
                    println!(
                        "[-] Ignoring audited advisory for {} {}: {} ({})",
                        pkg_name, pkg_version, vuln_id, entry.reason
                    );
                    continue;
                }
                println!(
                    "[!] Vulnerability found in {} {}: {}",
                    pkg_name, pkg_version, vuln_id
                );
                passed = false;
            }
        }
    }
    passed
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn parse_advisories(
    res_json: &serde_json::Value,
    pkg_names: &[(String, String)],
) -> bool {
    let Ok(allowlist) = load_ignored_advisories_from_whitelist(None) else {
        return false;
    };
    parse_advisories_with_allowlist(res_json, pkg_names, &allowlist)
}

/// No-op OSV check on `wasm32` targets.
#[cfg(target_arch = "wasm32")]
pub fn check_osv_vulnerabilities() -> bool {
    true
}

/// No-op OSV workspace check on `wasm32` targets.
#[cfg(target_arch = "wasm32")]
pub fn check_osv_vulnerabilities_in_workspace(_ws_root: &std::path::Path, _osv_url: &str) -> bool {
    true
}

#[cfg(all(not(target_arch = "wasm32"), any(feature = "advisories", test)))]
pub(crate) fn classify_active_crates_io_packages(
    lock_content: &str,
    runtime_pkgs: &std::collections::BTreeSet<(String, String)>,
    runtime_and_build_pkgs: &std::collections::BTreeSet<(String, String)>,
    all_pkgs: &std::collections::BTreeSet<(String, String)>,
) -> Result<Vec<triage::ActiveCratesIoPackage>, String> {
    let parsed: toml::Value =
        toml::from_str(lock_content).map_err(|e| format!("[!] Failed to parse Cargo.lock: {e}"))?;
    let mut by_pkg: std::collections::BTreeMap<(String, String), triage::DependencyScopes> =
        std::collections::BTreeMap::new();
    for pkg in parsed
        .get("package")
        .and_then(toml::Value::as_array)
        .into_iter()
        .flatten()
    {
        let source = pkg
            .get("source")
            .and_then(toml::Value::as_str)
            .unwrap_or("");
        if !source.contains("crates.io") {
            continue;
        }
        let (Some(name), Some(ver)) = (
            pkg.get("name").and_then(toml::Value::as_str),
            pkg.get("version").and_then(toml::Value::as_str),
        ) else {
            continue;
        };
        let key = (name.to_string(), ver.to_string());
        if !all_pkgs.contains(&key) {
            continue;
        }
        let runtime = runtime_pkgs.contains(&key);
        let build = !runtime && runtime_and_build_pkgs.contains(&key);
        let dev = !runtime && !build;
        by_pkg.insert(
            key,
            triage::DependencyScopes {
                runtime,
                build,
                dev,
            },
        );
    }
    Ok(by_pkg
        .into_iter()
        .map(|((name, version), scopes)| triage::ActiveCratesIoPackage {
            name,
            version,
            scopes,
        })
        .collect())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod triage_tests;
