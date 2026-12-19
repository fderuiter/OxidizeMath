use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
use std::time::Duration;

/// Default OSV vulnerability detail base URL (`/v1/vulns/{id}`).
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub const DEFAULT_OSV_VULN_BASE_URL: &str = "https://api.osv.dev/v1/vulns";
/// Default CISA Known Exploited Vulnerabilities (KEV) JSON catalog URL.
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub const DEFAULT_CISA_KEV_URL: &str =
    "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json";
/// Default FIRST EPSS API base URL.
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub const DEFAULT_FIRST_EPSS_BASE_URL: &str = "https://api.first.org/data/v1/epss";
/// Bounded HTTP timeout for OSV detail, CISA KEV, and FIRST EPSS enrichment requests.
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub const ENRICHMENT_TIMEOUT: Duration = Duration::from_secs(10);

/// Dependency edge scopes under which an active external crate is reachable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct DependencyScopes {
    /// Reachable via normal (runtime) dependency edges.
    pub runtime: bool,
    /// Reachable via build-dependency (`build.rs` / proc-macro) edges.
    pub build: bool,
    /// Reachable via dev-dependency (test / benchmark) edges.
    pub dev: bool,
}

impl DependencyScopes {
    /// Returns a runtime-only scope marker.
    #[must_use]
    pub const fn runtime_only() -> Self {
        Self {
            runtime: true,
            build: false,
            dev: false,
        }
    }

    /// Formats the active scopes as a deterministic comma-separated label.
    #[must_use]
    pub fn label(&self) -> String {
        let mut parts = Vec::with_capacity(3);
        if self.runtime {
            parts.push("runtime");
        }
        if self.build {
            parts.push("build");
        }
        if self.dev {
            parts.push("dev");
        }
        if parts.is_empty() {
            "unknown".to_string()
        } else {
            parts.join(",")
        }
    }
}

/// Active external `crates.io` package annotated with its dependency scopes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ActiveCratesIoPackage {
    /// Crate name.
    pub name: String,
    /// Resolved crate version.
    pub version: String,
    /// Reachability scopes (`runtime`, `build`, `dev`).
    pub scopes: DependencyScopes,
}

/// Deterministic triage priority ordering for unignored advisories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TriagePriority {
    /// Reachable runtime vulnerability in CISA KEV or critical runtime exposure.
    P0Critical,
    /// Non-runtime KEV hit, high/critical runtime vulnerability, or elevated EPSS (>= 0.10).
    P1High,
    /// Medium/unknown runtime vulnerability or high/critical build/dev vulnerability.
    P2Medium,
    /// Low-severity runtime vulnerability or medium/low/unknown build/dev vulnerability.
    P3Low,
    /// Informational advisory (e.g., unmaintained notice) not in CISA KEV.
    P4Informational,
}

impl TriagePriority {
    /// Returns a compact deterministic priority label.
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::P0Critical => "P0-CRITICAL",
            Self::P1High => "P1-HIGH",
            Self::P2Medium => "P2-MEDIUM",
            Self::P3Low => "P3-LOW",
            Self::P4Informational => "P4-INFO",
        }
    }
}

impl fmt::Display for TriagePriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_label())
    }
}

/// Parsed OSV `/v1/vulns/{id}` metadata used for risk triage.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OsvVulnDetails {
    /// Advisory identifier.
    pub id: String,
    /// Normalized severity label (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `INFORMATIONAL`, `UNKNOWN`).
    pub severity: String,
    /// Informational status reported by RustSec/OSV (e.g., `unmaintained`, `notice`, `unsound`).
    pub informational: Option<String>,
    /// Sorted unique `CVE-*` aliases attached to the advisory.
    pub cve_aliases: Vec<String>,
}

/// Enriched advisory finding ready for prioritized reporting.
#[derive(Clone, Debug, PartialEq)]
pub struct AdvisoryFinding {
    /// Advisory identifier (`RUSTSEC-...` or `GHSA-...`).
    pub id: String,
    /// Affected crate name.
    pub package: String,
    /// Affected crate version.
    pub version: String,
    /// Dependency reachability scopes (`runtime`, `build`, `dev`).
    pub scopes: DependencyScopes,
    /// Normalized severity string.
    pub severity: String,
    /// Optional informational classification.
    pub informational: Option<String>,
    /// Matched `CVE-*` aliases.
    pub cve_aliases: Vec<String>,
    /// Whether any matched CVE alias appears in the CISA KEV catalog.
    pub in_cisa_kev: bool,
    /// Highest FIRST EPSS probability score across matched CVE aliases, if available.
    pub epss_score: Option<f64>,
    /// Deterministic triage priority.
    pub priority: TriagePriority,
}

impl AdvisoryFinding {
    /// Formats a single deterministic triage summary line for CI logs.
    #[must_use]
    pub fn format_line(&self) -> String {
        let kev_str = if self.in_cisa_kev { "YES" } else { "no" };
        let epss_str = self
            .epss_score
            .map_or_else(|| "n/a".to_string(), |s| format!("{:.2}%", s * 100.0));
        let mut line = format!(
            "[!] [{}] Vulnerability found in {} {}: {} | scope={} | severity={} | kev={} | epss={}",
            self.priority,
            self.package,
            self.version,
            self.id,
            self.scopes.label(),
            self.severity,
            kev_str,
            epss_str
        );
        if !self.cve_aliases.is_empty() {
            line.push_str(" | cves=");
            line.push_str(&self.cve_aliases.join(","));
        }
        if let Some(info) = &self.informational {
            line.push_str(" | info=");
            line.push_str(info);
        }
        line
    }
}

/// Configurable HTTP endpoints for vulnerability triage enrichment.
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriageEndpoints {
    /// Base URL for OSV vulnerability detail lookups (`{base}/{id}`).
    pub osv_vuln_base_url: String,
    /// URL for the CISA KEV JSON catalog.
    pub cisa_kev_url: String,
    /// Base URL for FIRST EPSS queries (`{base}?cve=...`).
    pub first_epss_base_url: String,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
impl TriageEndpoints {
    /// Returns production enrichment endpoints when `osv_batch_url` targets `api.osv.dev`.
    #[must_use]
    pub fn for_osv_batch_url(osv_batch_url: &str) -> Option<Self> {
        if osv_batch_url.starts_with("https://api.osv.dev/") {
            Some(Self {
                osv_vuln_base_url: DEFAULT_OSV_VULN_BASE_URL.to_string(),
                cisa_kev_url: DEFAULT_CISA_KEV_URL.to_string(),
                first_epss_base_url: DEFAULT_FIRST_EPSS_BASE_URL.to_string(),
            })
        } else {
            None
        }
    }
}

fn normalize_severity_label(raw: &str) -> String {
    match raw.trim().to_ascii_uppercase().as_str() {
        "CRITICAL" => "CRITICAL".to_string(),
        "HIGH" => "HIGH".to_string(),
        "MODERATE" | "MEDIUM" => "MEDIUM".to_string(),
        "LOW" => "LOW".to_string(),
        other if !other.is_empty() => other.to_string(),
        _ => "UNKNOWN".to_string(),
    }
}

fn severity_from_cvss_score(score: f64) -> &'static str {
    if score >= 9.0 {
        "CRITICAL"
    } else if score >= 7.0 {
        "HIGH"
    } else if score >= 4.0 {
        "MEDIUM"
    } else if score > 0.0 {
        "LOW"
    } else {
        "UNKNOWN"
    }
}

fn extract_severity_from_osv(json: &serde_json::Value, informational: Option<&str>) -> String {
    if let Some(sev) = json
        .get("database_specific")
        .and_then(|d| d.get("severity"))
        .and_then(serde_json::Value::as_str)
    {
        return normalize_severity_label(sev);
    }
    if let Some(entries) = json.get("severity").and_then(serde_json::Value::as_array) {
        for entry in entries {
            let Some(score_raw) = entry.get("score").and_then(serde_json::Value::as_str) else {
                continue;
            };
            if let Ok(num) = score_raw.trim().parse::<f64>() {
                return format!("{} (CVSS {:.1})", severity_from_cvss_score(num), num);
            }
            if score_raw.starts_with("CVSS:") {
                return score_raw.to_string();
            }
        }
    }
    if informational.is_some() {
        "INFORMATIONAL".to_string()
    } else {
        "UNKNOWN".to_string()
    }
}

/// Parses severity, informational status, and `CVE-*` aliases from an OSV `/v1/vulns/{id}` JSON payload.
#[must_use]
pub fn parse_osv_vuln_details(id: &str, json: &serde_json::Value) -> OsvVulnDetails {
    let informational = json
        .get("database_specific")
        .and_then(|d| d.get("informational"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let mut cves = BTreeSet::new();
    if let Some(aliases) = json.get("aliases").and_then(serde_json::Value::as_array) {
        for alias in aliases.iter().filter_map(serde_json::Value::as_str) {
            let trimmed = alias.trim();
            if trimmed.starts_with("CVE-") {
                cves.insert(trimmed.to_string());
            }
        }
    }
    if id.starts_with("CVE-") {
        cves.insert(id.to_string());
    }

    let severity = extract_severity_from_osv(json, informational.as_deref());
    OsvVulnDetails {
        id: id.to_string(),
        severity,
        informational,
        cve_aliases: cves.into_iter().collect(),
    }
}

/// Extracts all `cveID` entries from a CISA KEV JSON catalog payload.
#[must_use]
pub fn parse_cisa_kev_cves(json: &serde_json::Value) -> BTreeSet<String> {
    let mut cves = BTreeSet::new();
    if let Some(vulns) = json
        .get("vulnerabilities")
        .and_then(serde_json::Value::as_array)
    {
        for entry in vulns {
            if let Some(cve) = entry.get("cveID").and_then(serde_json::Value::as_str) {
                let trimmed = cve.trim();
                if !trimmed.is_empty() {
                    cves.insert(trimmed.to_string());
                }
            }
        }
    }
    cves
}

/// Extracts `CVE -> EPSS score` pairs from a FIRST EPSS API JSON response.
#[must_use]
pub fn parse_first_epss_scores(json: &serde_json::Value) -> BTreeMap<String, f64> {
    let mut scores = BTreeMap::new();
    if let Some(data) = json.get("data").and_then(serde_json::Value::as_array) {
        for entry in data {
            let Some(cve) = entry.get("cve").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let epss = entry
                .get("epss")
                .and_then(|v| {
                    v.as_f64()
                        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                })
                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));
            if let Some(score) = epss {
                scores.insert(cve.trim().to_string(), score);
            }
        }
    }
    scores
}

/// Computes a deterministic triage priority from scope, severity, KEV membership, EPSS score, and informational flag.
#[must_use]
pub fn compute_triage_priority(
    scopes: DependencyScopes,
    severity: &str,
    informational: Option<&str>,
    in_cisa_kev: bool,
    epss_score: Option<f64>,
) -> TriagePriority {
    let upper = severity.to_ascii_uppercase();
    let is_crit_or_high = upper.starts_with("CRITICAL") || upper.starts_with("HIGH");
    let high_epss = epss_score.is_some_and(|s| s >= 0.50);
    let elevated_epss = epss_score.is_some_and(|s| s >= 0.10);

    if in_cisa_kev && scopes.runtime || (scopes.runtime && is_crit_or_high && high_epss) {
        return TriagePriority::P0Critical;
    }
    if in_cisa_kev || (scopes.runtime && is_crit_or_high) || elevated_epss {
        return TriagePriority::P1High;
    }
    if informational.is_some() {
        return TriagePriority::P4Informational;
    }
    if (scopes.runtime && !upper.starts_with("LOW")) || is_crit_or_high {
        TriagePriority::P2Medium
    } else {
        TriagePriority::P3Low
    }
}

/// Builds and deterministically sorts enriched findings from raw unignored matches and enrichment maps.
#[must_use]
pub fn build_sorted_findings(
    raw_matches: &[(String, String, String, DependencyScopes)],
    details_by_id: &BTreeMap<String, OsvVulnDetails>,
    kev_cves: &BTreeSet<String>,
    epss_by_cve: &BTreeMap<String, f64>,
) -> Vec<AdvisoryFinding> {
    let mut findings: Vec<AdvisoryFinding> = raw_matches
        .iter()
        .map(|(pkg, ver, id, scopes)| {
            let details = details_by_id.get(id);
            let severity = details.map_or_else(|| "UNKNOWN".to_string(), |d| d.severity.clone());
            let informational = details.and_then(|d| d.informational.clone());
            let cve_aliases = details.map(|d| d.cve_aliases.clone()).unwrap_or_else(|| {
                if id.starts_with("CVE-") {
                    vec![id.clone()]
                } else {
                    Vec::new()
                }
            });
            let in_cisa_kev = cve_aliases.iter().any(|c| kev_cves.contains(c));
            let epss_score = cve_aliases
                .iter()
                .filter_map(|c| epss_by_cve.get(c).copied())
                .reduce(f64::max);
            let priority = compute_triage_priority(
                *scopes,
                &severity,
                informational.as_deref(),
                in_cisa_kev,
                epss_score,
            );
            AdvisoryFinding {
                id: id.clone(),
                package: pkg.clone(),
                version: ver.clone(),
                scopes: *scopes,
                severity,
                informational,
                cve_aliases,
                in_cisa_kev,
                epss_score,
                priority,
            }
        })
        .collect();
    findings.sort_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| b.in_cisa_kev.cmp(&a.in_cisa_kev))
            .then_with(|| a.package.cmp(&b.package))
            .then_with(|| a.version.cmp(&b.version))
            .then_with(|| a.id.cmp(&b.id))
    });
    findings
}

#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
fn get_json_with_agent(agent: &ureq::Agent, url: &str) -> Result<serde_json::Value, String> {
    let mut res = agent
        .get(url)
        .call()
        .map_err(|e| format!("GET {url} failed: {e}"))?;
    let status = res.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!("GET {url} returned HTTP {status}"));
    }
    res.body_mut()
        .read_json()
        .map_err(|e| format!("Failed to parse JSON from {url}: {e}"))
}

#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub(crate) fn enrich_unignored_findings(
    raw_matches: &[(String, String, String, DependencyScopes)],
    endpoints: Option<&TriageEndpoints>,
    timeout: Duration,
) -> Vec<AdvisoryFinding> {
    let mut details_by_id: BTreeMap<String, OsvVulnDetails> = BTreeMap::new();
    let mut kev_cves: BTreeSet<String> = BTreeSet::new();
    let mut epss_by_cve: BTreeMap<String, f64> = BTreeMap::new();

    if let Some(ep) = endpoints
        && !raw_matches.is_empty()
    {
        let bounded = timeout.min(ENRICHMENT_TIMEOUT);
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(bounded))
            .http_status_as_error(false)
            .build();
        let agent: ureq::Agent = config.into();

        let unique_ids: BTreeSet<&str> = raw_matches
            .iter()
            .map(|(_, _, id, _)| id.as_str())
            .collect();
        let base = ep.osv_vuln_base_url.trim_end_matches('/');
        for id in unique_ids {
            let url = format!("{base}/{id}");
            match get_json_with_agent(&agent, &url) {
                Ok(json) => {
                    details_by_id.insert(id.to_string(), parse_osv_vuln_details(id, &json));
                }
                Err(err) => eprintln!("[!] Warning: OSV detail enrichment skipped for {id}: {err}"),
            }
        }

        let unique_cves: Vec<String> = details_by_id
            .values()
            .flat_map(|d| d.cve_aliases.iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !unique_cves.is_empty() {
            match get_json_with_agent(&agent, &ep.cisa_kev_url) {
                Ok(json) => kev_cves = parse_cisa_kev_cves(&json),
                Err(err) => eprintln!("[!] Warning: CISA KEV enrichment skipped: {err}"),
            }
            for chunk in unique_cves.chunks(50) {
                let url = format!("{}?cve={}", ep.first_epss_base_url, chunk.join(","));
                match get_json_with_agent(&agent, &url) {
                    Ok(json) => epss_by_cve.extend(parse_first_epss_scores(&json)),
                    Err(err) => eprintln!("[!] Warning: FIRST EPSS enrichment skipped: {err}"),
                }
            }
        }
    }

    build_sorted_findings(raw_matches, &details_by_id, &kev_cves, &epss_by_cve)
}
