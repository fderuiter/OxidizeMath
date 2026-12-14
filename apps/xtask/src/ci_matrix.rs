//! Dynamic CI change detection, WiX pre-release metadata, and domain feature matrix emitter.

mod filters;

use crate::features::discover_domain_features;
use crate::gates::resolve_workspace_root;
pub(crate) use filters::ScopedChangeFlags;
#[cfg(test)]
pub(crate) use filters::{evaluate_changed_paths, evaluate_changed_paths_for_workspace};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::{Command, exit};

/// Computed CI outputs emitted by `xtask ci-detect-changes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CiDetectOutput {
    pub feature_matrix: Vec<String>,
    pub docs_only: bool,
    pub rust_changed: bool,
    pub wasm_changed: bool,
    pub bindings_changed: bool,
    pub installer_changed: bool,
    pub papers_changed: bool,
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
            "{{\"feature_matrix\":{},\"docs_only\":{},\"rust_changed\":{},\"wasm_changed\":{},\"bindings_changed\":{},\"installer_changed\":{},\"papers_changed\":{},\"is_prerelease\":{},\"wix_version\":\"{}\"}}",
            self.feature_matrix_json(),
            self.docs_only,
            self.rust_changed,
            self.wasm_changed,
            self.bindings_changed,
            self.installer_changed,
            self.papers_changed,
            self.is_prerelease,
            escape_json_str(&self.wix_version),
        )
    }

    /// Formats `GITHUB_OUTPUT` key-value lines.
    pub(crate) fn to_github_output(&self) -> String {
        format!(
            "feature_matrix={}\ndocs_only={}\nrust_changed={}\nwasm_changed={}\nbindings_changed={}\ninstaller_changed={}\npapers_changed={}\nis_prerelease={}\nwix_version={}\n",
            self.feature_matrix_json(),
            self.docs_only,
            self.rust_changed,
            self.wasm_changed,
            self.bindings_changed,
            self.installer_changed,
            self.papers_changed,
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

/// Parses `[workspace.package].version` from root `Cargo.toml`.
pub(crate) fn parse_workspace_version(root_toml: &str) -> Option<String> {
    let mut in_ws_pkg = false;
    for line in root_toml.lines().map(str::trim) {
        if line.starts_with('[') {
            in_ws_pkg = line == "[workspace.package]";
            continue;
        }
        if !in_ws_pkg {
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once('=')
            && lhs.trim() == "version"
            && let Some(rest) = rhs.trim().strip_prefix('"')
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
) -> ScopedChangeFlags {
    if event_name != Some("pull_request") {
        return ScopedChangeFlags::all_enabled();
    }
    let (Some(base), Some(head)) = (base_sha, head_sha) else {
        eprintln!(
            "Warning: Unable to compute pull_request git diff (missing BASE_SHA/HEAD_SHA); forcing scoped gates to true."
        );
        return ScopedChangeFlags::all_enabled();
    };
    if !is_valid_non_zero_sha(base)
        || !is_valid_non_zero_sha(head)
        || !git_commit_exists(ws_root, base)
        || !git_commit_exists(ws_root, head)
    {
        eprintln!(
            "Warning: Unable to compute pull_request git diff for {base}...{head}; forcing scoped gates to true."
        );
        return ScopedChangeFlags::all_enabled();
    }
    let range = format!("{base}...{head}");
    let args = [
        "-c",
        "core.quotepath=false",
        "diff",
        "--no-renames",
        "--name-only",
        &range,
        "--",
    ];
    let out = Command::new("git").current_dir(ws_root).args(args).output();
    match out {
        Ok(o) if o.status.success() => {
            let stdout = String::from_utf8_lossy(&o.stdout);
            let files: Vec<&str> = stdout.lines().collect();
            let wl_forces_papers = files
                .iter()
                .any(|f| f.trim().replace('\\', "/") == filters::WHITELIST_EXACT_PATH)
                && filters::whitelist_diff_forces_papers(ws_root, base, head);
            filters::evaluate_changed_paths_with_whitelist_scope(ws_root, &files, wl_forces_papers)
        }
        _ => {
            eprintln!(
                "Warning: git diff failed for {base}...{head}; forcing scoped gates to true."
            );
            ScopedChangeFlags::all_enabled()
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
    let mut feature_matrix = domain_features;
    feature_matrix.push(String::new());

    let flags = detect_pr_scoped_changes(ws_root, event_name, base_sha, head_sha);

    Ok(CiDetectOutput {
        feature_matrix,
        docs_only: flags.docs_only,
        rust_changed: flags.rust_changed,
        wasm_changed: flags.wasm_changed,
        bindings_changed: flags.bindings_changed,
        installer_changed: flags.installer_changed,
        papers_changed: flags.papers_changed,
        is_prerelease,
        wix_version,
    })
}

fn parse_github_output_arg(args: &[String]) -> Option<String> {
    args.iter().enumerate().find_map(|(i, arg)| {
        (arg == "--github-output")
            .then(|| args.get(i + 1).cloned())
            .flatten()
            .or_else(|| arg.strip_prefix("--github-output=").map(str::to_string))
    })
}

/// Entrypoint for `xtask ci-detect-changes [--github-output <path>]`.
pub(crate) fn ci_detect_changes(args: &[String]) {
    let ws_root = resolve_workspace_root();
    let event = std::env::var("EVENT_NAME").ok();
    let base = std::env::var("BASE_SHA").ok();
    let head = std::env::var("HEAD_SHA").ok();
    let output =
        compute_ci_detect_output(&ws_root, event.as_deref(), base.as_deref(), head.as_deref())
            .unwrap_or_else(|err| {
                eprintln!("Error: {err}");
                exit(1);
            });
    println!("{}", output.to_json());
    if let Some(path) = parse_github_output_arg(args) {
        let res = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut f| f.write_all(output.to_github_output().as_bytes()));
        if let Err(err) = res {
            eprintln!("Error: Failed to write GITHUB_OUTPUT '{path}': {err}");
            exit(1);
        }
    }
}

#[cfg(test)]
#[path = "ci_matrix_tests.rs"]
mod tests;
