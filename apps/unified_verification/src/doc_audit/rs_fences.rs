//! Rust source (`.rs`) doc-comment fence scanner and `ignore`/`no_run`/`allow_fail` gate.

use super::manifest_model::WorkspaceManifestModel;
use crate::whitelist::{PathMatchOptions, expand_package_pattern_in_ws, path_matches_lossy};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const FENCE_MATCH_OPTS: PathMatchOptions = PathMatchOptions {
    trim_dot_slash: true,
    require_non_empty: true,
    match_file_name: false,
};

/// A fenced code block found inside `///` or `//!` doc comments of a `.rs` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsDocFence {
    pub start_line: usize,
    pub info_tag: String,
}

#[derive(Default)]
struct LexState {
    block_depth: usize,
    in_string: bool,
    raw_hashes: Option<usize>,
}

fn try_open_raw_string(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
    if bytes[idx] != b'r' {
        return None;
    }
    let mut j = idx + 1;
    while j < bytes.len() && bytes[j] == b'#' {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'"' {
        Some((j - idx - 1, j + 1))
    } else {
        None
    }
}

fn advance_raw_string(bytes: &[u8], i: &mut usize, hashes: usize, state: &mut LexState) {
    if bytes[*i] == b'"' {
        let end = *i + 1 + hashes;
        if end <= bytes.len() && bytes[*i + 1..end].iter().all(|&b| b == b'#') {
            state.raw_hashes = None;
            *i = end;
            return;
        }
    }
    *i += 1;
}

fn advance_normal_code(bytes: &[u8], i: &mut usize, state: &mut LexState) -> bool {
    if *i + 1 < bytes.len() && bytes[*i] == b'/' && bytes[*i + 1] == b'/' {
        return true;
    }
    if *i + 1 < bytes.len() && bytes[*i] == b'/' && bytes[*i + 1] == b'*' {
        state.block_depth += 1;
        *i += 2;
        return false;
    }
    if let Some((hashes, next_i)) = try_open_raw_string(bytes, *i) {
        state.raw_hashes = Some(hashes);
        *i = next_i;
        return false;
    }
    if bytes[*i] == b'"' {
        state.in_string = true;
    }
    *i += 1;
    false
}

fn update_lex_state(line: &str, state: &mut LexState) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(hashes) = state.raw_hashes {
            advance_raw_string(bytes, &mut i, hashes, state);
        } else if state.in_string {
            if bytes[i] == b'\\' {
                i += 2;
            } else {
                if bytes[i] == b'"' {
                    state.in_string = false;
                }
                i += 1;
            }
        } else if state.block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                state.block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                state.block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        } else if advance_normal_code(bytes, &mut i, state) {
            break;
        }
    }
}

fn extract_doc_line<'a>(line: &'a str, state: &mut LexState) -> Option<&'a str> {
    if state.block_depth == 0 && !state.in_string && state.raw_hashes.is_none() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("///")
            && !rest.starts_with('/')
        {
            return Some(rest.strip_prefix(' ').unwrap_or(rest));
        }
        if let Some(rest) = trimmed.strip_prefix("//!") {
            return Some(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }
    update_lex_state(line, state);
    None
}

/// Extracts all fenced code blocks from `///` and `//!` doc comments in a `.rs` file.
pub fn extract_rs_doc_fences(content: &str) -> Vec<RsDocFence> {
    let mut fences = Vec::new();
    let mut state = LexState::default();
    let mut in_fence = false;

    for (idx, line) in content.lines().enumerate() {
        let Some(doc_line) = extract_doc_line(line, &mut state) else {
            in_fence = false;
            continue;
        };
        let trimmed = doc_line.trim();
        if let Some(after) = trimmed.strip_prefix("```") {
            if !in_fence {
                in_fence = true;
                fences.push(RsDocFence {
                    start_line: idx + 1,
                    info_tag: after.trim().to_string(),
                });
            } else {
                in_fence = false;
            }
        }
    }
    fences
}

/// Returns `true` when a rustdoc fence info string contains `ignore`, `ignore-*`, `no_run`, or `allow_fail`.
pub fn is_skip_fence_tag(info: &str) -> bool {
    info.split(|c: char| c == ',' || c.is_whitespace())
        .map(str::trim)
        .any(|tok| {
            tok == "ignore" || tok.starts_with("ignore-") || tok == "no_run" || tok == "allow_fail"
        })
}

/// Returns `true` when a rustdoc fence info string represents an executable Rust doctest.
pub fn is_executable_rust_fence(info: &str) -> bool {
    let tokens: Vec<&str> = info
        .split(|c: char| c == ',' || c.is_whitespace())
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return true;
    }
    if tokens.iter().any(|t| is_skip_fence_tag(t)) {
        return false;
    }
    tokens.iter().all(|t| {
        matches!(
            *t,
            "rust"
                | "edition2015"
                | "edition2018"
                | "edition2021"
                | "edition2024"
                | "should_panic"
                | "compile_fail"
                | "standalone_crate"
        )
    })
}

fn rel_slash_path(path: &Path, workspace_root: &Path) -> String {
    path.strip_prefix(workspace_root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_string()
}

fn resolve_cap(rel: &str, workspace_root: &Path, approved_caps: &BTreeMap<String, usize>) -> usize {
    approved_caps
        .get(rel)
        .copied()
        .or_else(|| {
            approved_caps
                .iter()
                .find(|(k, _)| {
                    expand_package_pattern_in_ws(workspace_root, k)
                        .is_some_and(|e| e.trim_end_matches('/') == rel)
                        || path_matches_lossy(Path::new(rel), k, FENCE_MATCH_OPTS)
                })
                .map(|(_, &c)| c)
        })
        .unwrap_or(0)
}

/// Rejects unapproved `ignore`, `no_run`, or `allow_fail` rustdoc fences in a `.rs` file.
pub fn check_rs_skip_fences(
    rs_path: &Path,
    workspace_root: &Path,
    content: &str,
    approved_caps: &BTreeMap<String, usize>,
) -> Vec<String> {
    let mut violations = Vec::new();
    let rel = rel_slash_path(rs_path, workspace_root);
    let cap = resolve_cap(&rel, workspace_root, approved_caps);
    let mut skip_count = 0usize;

    for fence in extract_rs_doc_fences(content) {
        if !is_skip_fence_tag(&fence.info_tag) {
            continue;
        }
        skip_count += 1;
        if cap == 0 {
            violations.push(format!(
                "{}:{}: Unapproved `{}` rustdoc fence in `.rs` file (use an executable `rust` doctest or `text` fence)",
                rs_path.display(),
                fence.start_line,
                fence.info_tag
            ));
        } else if skip_count > cap {
            violations.push(format!(
                "{}:{}: File exceeds approved rustdoc skip-fence cap ({skip_count} > {cap}) on `{}`",
                rs_path.display(),
                fence.start_line,
                fence.info_tag
            ));
        }
    }
    violations
}

fn collect_rs_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name == "target" || name == ".git" {
            continue;
        }
        if p.is_dir() {
            collect_rs_recursive(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

/// Audits all non-vendored workspace `.rs` files for unapproved `ignore`/`no_run`/`allow_fail` fences.
pub fn audit_workspace_rs_skip_fences(
    workspace_root: &Path,
    model: &WorkspaceManifestModel,
    approved_caps: &BTreeMap<String, usize>,
) -> Vec<String> {
    let whitelist_path = workspace_root.join(crate::whitelist::WHITELIST_FILE_NAME);
    let allowlist: HashSet<String> = super::load_allowlist(&whitelist_path);
    let mut violations = Vec::new();
    let mut rs_files = Vec::new();

    for (member_dir, pkg_name) in &model.packages_by_dir {
        if allowlist.contains(pkg_name) || allowlist.contains(member_dir) {
            continue;
        }
        let crate_dir = workspace_root.join(member_dir);
        collect_rs_recursive(&crate_dir.join("src"), &mut rs_files);
    }

    for rs_path in rs_files {
        if let Ok(src) = fs::read_to_string(&rs_path) {
            violations.extend(check_rs_skip_fences(
                &rs_path,
                workspace_root,
                &src,
                approved_caps,
            ));
        }
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unapproved_ignore_no_run_and_allow_fail_in_rs_files() {
        let src = "\
/// ```rust,ignore
/// let a = 1;
/// ```
/// ```rust,no_run
/// let b = 2;
/// ```
/// ```rust,allow_fail
/// let c = 3;
/// ```
pub fn demo() {}
";
        let caps = BTreeMap::new();
        let violations = check_rs_skip_fences(
            Path::new("crates/foo/src/lib.rs"),
            Path::new("."),
            src,
            &caps,
        );
        assert_eq!(violations.len(), 3, "Violations: {violations:?}");
        assert!(violations[0].contains("rust,ignore"));
        assert!(violations[1].contains("rust,no_run"));
        assert!(violations[2].contains("rust,allow_fail"));
    }

    #[test]
    fn ignores_doc_fence_text_inside_string_literals_and_enforces_caps() {
        let src = r#"
pub fn fixture() -> &'static str {
    "\
//! ```rust,no_run
//! let x = 1;
//! ```
"
}
/// ```rust,ignore
/// let gui_only = 1;
/// ```
pub fn real_doc() {}
"#;
        let mut caps = BTreeMap::new();
        caps.insert("apps/gui/src/lib.rs".to_string(), 1);
        let ok = check_rs_skip_fences(Path::new("apps/gui/src/lib.rs"), Path::new("."), src, &caps);
        assert!(ok.is_empty(), "Unexpected violations: {ok:?}");

        let empty_caps = BTreeMap::new();
        let fail = check_rs_skip_fences(
            Path::new("apps/gui/src/lib.rs"),
            Path::new("."),
            src,
            &empty_caps,
        );
        assert_eq!(fail.len(), 1, "Expected 1 real fence violation: {fail:?}");
    }
}
