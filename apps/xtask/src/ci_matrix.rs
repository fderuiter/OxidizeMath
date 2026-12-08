//! Dynamic CI change detection, WiX pre-release metadata, and domain feature matrix emitter.

use crate::features::discover_domain_features;
use crate::gates::resolve_workspace_root;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::{Command, exit};

const NON_INSTALLER_PREFIXES: &[&str] = &[
    "crates/04_bindings/markdown_tests/",
    "apps/unified_verification/",
    "apps/xtask/",
];

const PAPERS_EXACT_PATHS: &[&str] = &[
    "traceability.toml",
    "verification_trust.json",
    "verification_whitelist.toml",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".github/workflows/ci.yml",
];

const PAPERS_PREFIXES: &[&str] = &[
    "papers/",
    "apps/xtask/",
    "proofs/",
    ".cargo/",
    ".github/actions/cargo-cache/",
];

const INSTALLER_EXACT_PATHS: &[&str] = &[
    "LICENSE",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".github/workflows/ci.yml",
];

const INSTALLER_PREFIXES: &[&str] = &[
    "crates/",
    "apps/",
    "proofs/",
    "papers/",
    ".cargo/",
    ".github/actions/cargo-cache/",
    ".github/actions/ci-tool-cache/",
    ".github/actions/verify-sha256sums/",
];

/// Computed CI outputs emitted by `xtask ci-detect-changes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CiDetectOutput {
    pub feature_matrix: Vec<String>,
    pub cache_seed_feature: String,
    pub papers_changed: bool,
    pub installer_changed: bool,
    pub is_prerelease: bool,
    pub wix_version: String,
}

impl CiDetectOutput {
    /// Serializes the feature matrix array as compact JSON.
    pub(crate) fn feature_matrix_json(&self) -> String {
        let items: Vec<String> = self
            .feature_matrix
            .iter()
            .map(|item| format!("\"{}\"", escape_json_str(item)))
            .collect();
        format!("[{}]", items.join(","))
    }

    /// Serializes the full output payload as compact JSON.
    pub(crate) fn to_json(&self) -> String {
        format!(
            "{{\"feature_matrix\":{},\"cache_seed_feature\":\"{}\",\"papers_changed\":{},\"installer_changed\":{},\"is_prerelease\":{},\"wix_version\":\"{}\"}}",
            self.feature_matrix_json(),
            escape_json_str(&self.cache_seed_feature),
            self.papers_changed,
            self.installer_changed,
            self.is_prerelease,
            escape_json_str(&self.wix_version),
        )
    }

    /// Formats `GITHUB_OUTPUT` key-value lines.
    pub(crate) fn to_github_output(&self) -> String {
        format!(
            "feature_matrix={}\ncache_seed_feature={}\npapers_changed={}\ninstaller_changed={}\nis_prerelease={}\nwix_version={}\n",
            self.feature_matrix_json(),
            self.cache_seed_feature,
            self.papers_changed,
            self.installer_changed,
            self.is_prerelease,
            self.wix_version,
        )
    }
}

fn escape_json_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Evaluates whether a changed file list triggers paper compilation or installer builds.
pub(crate) fn evaluate_changed_paths<S: AsRef<str>>(changed_files: &[S]) -> (bool, bool) {
    let mut papers_changed = false;
    let mut installer_changed = false;

    for raw in changed_files {
        let path = raw.as_ref().trim().replace('\\', "/");
        if path.is_empty() {
            continue;
        }
        if PAPERS_EXACT_PATHS.contains(&path.as_str())
            || PAPERS_PREFIXES.iter().any(|p| path.starts_with(p))
        {
            papers_changed = true;
        }
        if NON_INSTALLER_PREFIXES.iter().any(|p| path.starts_with(p)) {
            continue;
        }
        if INSTALLER_EXACT_PATHS.contains(&path.as_str())
            || INSTALLER_PREFIXES.iter().any(|p| path.starts_with(p))
        {
            installer_changed = true;
        }
    }

    (papers_changed, installer_changed)
}

/// Parses `[workspace.package].version` from root `Cargo.toml`.
pub(crate) fn parse_workspace_version(root_toml: &str) -> Option<String> {
    let mut in_ws_pkg = false;
    for raw_line in root_toml.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') {
            in_ws_pkg = line == "[workspace.package]";
            continue;
        }
        if !in_ws_pkg || !line.starts_with("version") {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        if lhs.trim() != "version" {
            continue;
        }
        let trimmed = rhs.trim();
        if let Some(rest) = trimmed.strip_prefix('"')
            && let Some(end) = rest.find('"')
        {
            return Some(rest[..end].to_string());
        }
    }
    None
}

fn parse_non_neg_int(raw: &str) -> Option<u32> {
    if raw == "0" {
        return Some(0);
    }
    if raw.is_empty() || raw.starts_with('0') || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<u32>().ok()
}

/// Maps a workspace SemVer string to `(is_prerelease, wix_version)`.
pub(crate) fn map_wix_release_metadata(ws_version: &str) -> (bool, String) {
    if ws_version.contains('+') {
        return (false, String::new());
    }
    let Some((core, pre)) = ws_version.split_once('-') else {
        return (false, ws_version.to_string());
    };
    let rev = if let Some(n) = pre.strip_prefix("alpha.").and_then(parse_non_neg_int) {
        Some(1000u32.saturating_add(n))
    } else if let Some(n) = pre.strip_prefix("beta.").and_then(parse_non_neg_int) {
        Some(10000u32.saturating_add(n))
    } else if let Some(n) = pre.strip_prefix("rc.").and_then(parse_non_neg_int) {
        Some(20000u32.saturating_add(n))
    } else {
        parse_non_neg_int(pre)
    };
    let wix = match rev {
        Some(r) if r <= 65_535 => format!("{core}-{r}"),
        _ => String::new(),
    };
    (true, wix)
}

fn is_valid_non_zero_sha(sha: &str) -> bool {
    let len = sha.len();
    (7..=64).contains(&len)
        && sha.bytes().all(|b| b.is_ascii_hexdigit())
        && sha.bytes().any(|b| b != b'0')
}

fn git_commit_exists(ws_root: &Path, sha: &str) -> bool {
    Command::new("git")
        .current_dir(ws_root)
        .args(["cat-file", "-e", &format!("{sha}^{{commit}}")])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn detect_pr_scoped_changes(
    ws_root: &Path,
    event_name: Option<&str>,
    base_sha: Option<&str>,
    head_sha: Option<&str>,
) -> (bool, bool) {
    if event_name != Some("pull_request") {
        return (true, true);
    }
    let (Some(base), Some(head)) = (base_sha, head_sha) else {
        eprintln!(
            "Warning: Unable to compute pull_request git diff (missing BASE_SHA/HEAD_SHA); forcing scoped gates to true."
        );
        return (true, true);
    };
    if !is_valid_non_zero_sha(base)
        || !is_valid_non_zero_sha(head)
        || !git_commit_exists(ws_root, base)
        || !git_commit_exists(ws_root, head)
    {
        eprintln!(
            "Warning: Unable to compute pull_request git diff for {base}...{head}; forcing scoped gates to true."
        );
        return (true, true);
    }
    let range = format!("{base}...{head}");
    let out = Command::new("git")
        .current_dir(ws_root)
        .args([
            "-c",
            "core.quotepath=false",
            "diff",
            "--no-renames",
            "--name-only",
            &range,
            "--",
        ])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let stdout = String::from_utf8_lossy(&o.stdout);
            let files: Vec<&str> = stdout.lines().collect();
            evaluate_changed_paths(&files)
        }
        _ => {
            eprintln!(
                "Warning: git diff failed for {base}...{head}; forcing scoped gates to true."
            );
            (true, true)
        }
    }
}

/// Builds the full `CiDetectOutput` from workspace manifests and environment context.
pub(crate) fn compute_ci_detect_output(
    ws_root: &Path,
    event_name: Option<&str>,
    base_sha: Option<&str>,
    head_sha: Option<&str>,
) -> Result<CiDetectOutput, String> {
    let root_toml = fs::read_to_string(ws_root.join("Cargo.toml"))
        .map_err(|e| format!("Failed to read root Cargo.toml: {e}"))?;
    let ws_version = parse_workspace_version(&root_toml)
        .ok_or_else(|| "Missing [workspace.package].version in Cargo.toml".to_string())?;
    let (is_prerelease, wix_version) = map_wix_release_metadata(&ws_version);

    let domain_features = discover_domain_features(ws_root);
    if domain_features.is_empty() {
        return Err("No domain facade features discovered from workspace metadata".to_string());
    }
    let cache_seed_feature = domain_features[0].clone();
    let mut feature_matrix = domain_features;
    feature_matrix.push(String::new());

    let (papers_changed, installer_changed) =
        detect_pr_scoped_changes(ws_root, event_name, base_sha, head_sha);

    Ok(CiDetectOutput {
        feature_matrix,
        cache_seed_feature,
        papers_changed,
        installer_changed,
        is_prerelease,
        wix_version,
    })
}

fn parse_github_output_arg(args: &[String]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--github-output" {
            return args.get(i + 1).cloned();
        }
        if let Some(val) = args[i].strip_prefix("--github-output=") {
            return Some(val.to_string());
        }
        i += 1;
    }
    None
}

/// Entrypoint for `xtask ci-detect-changes [--github-output <path>]`.
pub(crate) fn ci_detect_changes(args: &[String]) {
    let ws_root = resolve_workspace_root();
    let event_name = std::env::var("EVENT_NAME").ok();
    let base_sha = std::env::var("BASE_SHA").ok();
    let head_sha = std::env::var("HEAD_SHA").ok();

    let output = match compute_ci_detect_output(
        &ws_root,
        event_name.as_deref(),
        base_sha.as_deref(),
        head_sha.as_deref(),
    ) {
        Ok(out) => out,
        Err(err) => {
            eprintln!("Error: {err}");
            exit(1);
        }
    };

    println!("{}", output.to_json());

    if let Some(path) = parse_github_output_arg(args) {
        let mut file = match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("Error: Failed to open GITHUB_OUTPUT '{path}': {err}");
                exit(1);
            }
        };
        if let Err(err) = file.write_all(output.to_github_output().as_bytes()) {
            eprintln!("Error: Failed to write GITHUB_OUTPUT '{path}': {err}");
            exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wix_release_metadata_mapping() {
        assert_eq!(
            map_wix_release_metadata("0.2.0"),
            (false, "0.2.0".to_string())
        );
        assert_eq!(
            map_wix_release_metadata("0.2.0-alpha.3"),
            (true, "0.2.0-1003".to_string())
        );
        assert_eq!(
            map_wix_release_metadata("0.2.0-beta.5"),
            (true, "0.2.0-10005".to_string())
        );
        assert_eq!(
            map_wix_release_metadata("0.2.0-rc.1"),
            (true, "0.2.0-20001".to_string())
        );
        assert_eq!(
            map_wix_release_metadata("0.2.0-42"),
            (true, "0.2.0-42".to_string())
        );
        assert_eq!(
            map_wix_release_metadata("0.2.0+build.1"),
            (false, String::new())
        );
    }

    #[test]
    fn test_compute_ci_detect_output_discovers_domains_and_seed() {
        let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = compute_ci_detect_output(&ws_root, Some("push"), None, None)
            .expect("must compute CI detect output");
        assert!(out.papers_changed);
        assert!(out.installer_changed);
        assert!(
            out.feature_matrix.len() >= 9,
            "expected discovered domain features plus core-only empty string"
        );
        assert_eq!(out.feature_matrix.last().map(String::as_str), Some(""));
        assert_eq!(out.cache_seed_feature, out.feature_matrix[0]);
        assert!(out.to_json().contains("\"feature_matrix\":["));
    }
}
