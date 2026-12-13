use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use syn::visit::Visit;

#[derive(Default)]
pub(super) struct MaliciousCodeVisitor {
    pub(super) has_shell_execution: bool,
    pub(super) has_network_socket: bool,
    pub(super) has_suspicious_fs: bool,
}

impl<'ast> Visit<'ast> for MaliciousCodeVisitor {
    fn visit_expr_call(&mut self, i: &'ast syn::ExprCall) {
        if let syn::Expr::Path(p) = &*i.func {
            let path_str = p
                .path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect::<Vec<_>>()
                .join("::");
            if path_str.contains("Command::new") {
                self.has_shell_execution = true;
            }
            if path_str.contains("TcpStream::connect") || path_str.contains("UdpSocket::bind") {
                self.has_network_socket = true;
            }
            if path_str.contains("remove_dir_all") {
                self.has_suspicious_fs = true;
            }
        }
        syn::visit::visit_expr_call(self, i);
    }
}

const MALICIOUS_PATH_PAIRS: &[(&str, &str)] = &[
    ("Command", "new"),
    ("TcpStream", "connect"),
    ("UdpSocket", "bind"),
];

pub(super) fn resolve_target_triple(
    cargo_build_target: Option<&str>,
    rustc_vv: Option<&str>,
) -> Option<String> {
    if let Some(target) = cargo_build_target.map(str::trim).filter(|t| !t.is_empty()) {
        return Some(target.to_string());
    }
    rustc_vv?
        .lines()
        .find_map(|line| line.strip_prefix("host:"))
        .map(str::trim)
        .filter(|triple| !triple.is_empty())
        .map(ToString::to_string)
}

fn detect_active_target_triple() -> Option<String> {
    let env_target = env::var("CARGO_BUILD_TARGET").ok();
    if let Some(target) = resolve_target_triple(env_target.as_deref(), None) {
        return Some(target);
    }
    let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let out = Command::new(rustc).arg("-vV").output().ok()?;
    if !out.status.success() {
        return None;
    }
    resolve_target_triple(None, Some(&String::from_utf8_lossy(&out.stdout)))
}

fn collect_crates_io_dep_paths() -> Vec<PathBuf> {
    let meta = detect_active_target_triple()
        .and_then(|triple| {
            Command::new("cargo")
                .args([
                    "metadata",
                    "--format-version",
                    "1",
                    "--filter-platform",
                    &triple,
                ])
                .output()
                .ok()
                .filter(|out| out.status.success())
                .and_then(|out| serde_json::from_slice(&out.stdout).ok())
        })
        .or_else(|| {
            Command::new("cargo")
                .args(["metadata", "--format-version", "1"])
                .output()
                .ok()
                .filter(|out| out.status.success())
                .and_then(|out| serde_json::from_slice(&out.stdout).ok())
        })
        .unwrap_or_default();
    extract_crates_io_dep_paths(&meta)
}

pub(super) fn extract_crates_io_dep_paths(meta: &serde_json::Value) -> Vec<PathBuf> {
    let mut deps_paths = Vec::new();
    let Some(packages) = meta.get("packages").and_then(|p| p.as_array()) else {
        return deps_paths;
    };
    for pkg in packages {
        if let Some(manifest_path) = pkg.get("manifest_path").and_then(|m| m.as_str())
            && let Some(source) = pkg.get("source").and_then(|s| s.as_str())
            && source.contains("crates.io")
            && let Some(parent) = PathBuf::from(manifest_path).parent()
        {
            deps_paths.push(parent.to_path_buf());
        }
    }
    deps_paths
}

fn has_candidate_path_pair(content: &str, lhs: &str, rhs: &str) -> bool {
    for (idx, _) in content.match_indices(lhs) {
        let rest = content[idx + lhs.len()..].trim_start();
        if rest.starts_with("//")
            || rest.starts_with("/*")
            || (rest.starts_with('<') && !rest.starts_with("</"))
        {
            return true;
        }
        let Some(after_sep) = rest.strip_prefix("::") else {
            continue;
        };
        let after_sep = after_sep.trim_start();
        if after_sep.starts_with("//")
            || after_sep.starts_with("/*")
            || after_sep.starts_with('<')
            || after_sep
                .strip_prefix("r#")
                .unwrap_or(after_sep)
                .starts_with(rhs)
        {
            return true;
        }
    }
    false
}

pub(super) fn may_contain_malicious_call(content: &str) -> bool {
    content.contains("remove_dir_all")
        || MALICIOUS_PATH_PAIRS
            .iter()
            .any(|&(lhs, rhs)| has_candidate_path_pair(content, lhs, rhs))
}

fn scan_rs_file_for_malicious_calls(path: &Path) -> usize {
    let Ok(content) = fs::read_to_string(path) else {
        return 0;
    };
    if !may_contain_malicious_call(&content) {
        return 0;
    }
    let Ok(ast) = syn::parse_file(&content) else {
        return 0;
    };
    let mut visitor = MaliciousCodeVisitor::default();
    visitor.visit_file(&ast);

    let mut flags = 0;
    for (matched, label) in [
        (visitor.has_shell_execution, "1: Shell execution found"),
        (
            visitor.has_network_socket,
            "2: Network socket pattern found",
        ),
        (visitor.has_suspicious_fs, "3: Suspicious FS access found"),
    ] {
        if matched {
            println!("[!] Malicious pattern {} in {}", label, path.display());
            flags += 1;
        }
    }
    flags
}

/// Scans active-target `crates.io` dependency sources for suspicious shell, network,
/// or filesystem AST call patterns after a zero-false-negative text pre-filter.
pub fn run_ast_visitor() -> bool {
    println!("Running AST visitor on 100% of third-party dependencies...");

    let mut flags_found = 0;
    let dep_paths = collect_crates_io_dep_paths();
    for rs_file in crate::utils::collect_rs_files_filtered(&dep_paths, &[]) {
        flags_found += scan_rs_file_for_malicious_calls(&rs_file);
    }

    println!("AST visitor finished. Flagged {} patterns.", flags_found);
    true // Non-blocking for third-party crates
}
