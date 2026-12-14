use crate::manifest_cache::ManifestCache;
use crate::policy_audit::lint_policy::is_vendored_egui_plot;
use ci_verification::release_tag::parse_release_version;
use oxidize_traceability::workspace::ReleaseRole;
use regex::Regex;
use std::fs;
use std::path::Path;
use toml::Value;

pub(super) struct WorkspaceVersionContext {
    pub(super) workspace_version: Option<String>,
    pub(super) has_egui_plot_patch: bool,
}

pub(super) fn normalize_member_rel(member: &str) -> String {
    member
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string()
}

fn parse_member_release_role(member: &str, parsed: &Value) -> Option<ReleaseRole> {
    if let Some(role_str) = parsed
        .get("package")
        .and_then(|p| p.get("metadata"))
        .and_then(|m| m.get("oxidize"))
        .and_then(|o| o.get("release_role"))
        .and_then(Value::as_str)
        && let Some(role) = ReleaseRole::parse_str(role_str)
    {
        return Some(role);
    }
    is_vendored_egui_plot(member).then_some(ReleaseRole::Vendored)
}

fn any_member_is_release(workspace_members: &[&str], manifest_cache: &mut ManifestCache) -> bool {
    workspace_members.iter().any(|member| {
        let path = crate::policy_audit::lint_policy::resolve_member_dir(member).join("Cargo.toml");
        manifest_cache
            .get_or_load(&path)
            .ok()
            .and_then(|c| parse_member_release_role(member, &c.parsed))
            == Some(ReleaseRole::Release)
    })
}

fn has_workspace_version_inheritance(parsed: &Value) -> bool {
    parsed
        .get("package")
        .and_then(|p| p.get("version"))
        .and_then(Value::as_table)
        .is_some_and(|t| t.len() == 1 && t.get("workspace").and_then(Value::as_bool) == Some(true))
}

pub(super) fn resolve_workspace_version_context(
    root_path: &Path,
    parsed: &Value,
    workspace_members: &[&str],
    manifest_cache: &mut ManifestCache,
) -> (bool, WorkspaceVersionContext) {
    let mut passed = true;
    let has_egui_plot_patch = parsed
        .get("patch")
        .and_then(|p| p.get("crates-io"))
        .and_then(|c| c.get("egui_plot"))
        .is_some();

    let ws_pkg = parsed.get("workspace").and_then(|w| w.get("package"));
    let requires_ws_ver =
        ws_pkg.is_some() || any_member_is_release(workspace_members, manifest_cache);
    let workspace_version = match ws_pkg
        .and_then(|p| p.get("version"))
        .and_then(Value::as_str)
    {
        Some(ver) => match parse_release_version(ver) {
            Ok(_) => Some(ver.to_string()),
            Err(err) => {
                eprintln!(
                    "[!] Invalid [workspace.package].version in {}: {err}",
                    root_path.display()
                );
                passed = false;
                None
            }
        },
        None if requires_ws_ver => {
            eprintln!(
                "[!] Profile mismatch: {} must define a valid [workspace.package].version string",
                root_path.display()
            );
            passed = false;
            None
        }
        None => None,
    };

    (
        passed,
        WorkspaceVersionContext {
            workspace_version,
            has_egui_plot_patch,
        },
    )
}

pub(super) fn check_readme_version_sync(
    root_manifest: &Path,
    workspace_members: &[&str],
    ws_version: &str,
) -> bool {
    let readme_path = root_manifest
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("README.md");
    let require_readme = readme_path.exists()
        || workspace_members.iter().any(|m| {
            let norm = normalize_member_rel(m);
            norm == "math_explorer"
                || norm.ends_with("/math_explorer")
                || norm.ends_with("/oxidizemath")
        });
    if !require_readme {
        return true;
    }
    let Ok(content) = fs::read_to_string(&readme_path) else {
        eprintln!(
            "[!] Version sync failed: missing {} required for workspace version {}",
            readme_path.display(),
            ws_version
        );
        return false;
    };

    let badge_re =
        Regex::new(r"https://img\.shields\.io/badge/version-([0-9A-Za-z.\-]+)-blue\.svg").unwrap();
    let git_tag_re = Regex::new(
        r#"(?:oxidizemath|math_explorer)\s*=\s*\{[^}]*\bgit\s*=\s*"[^"]+"[^}]*\btag\s*=\s*"v([^"]+)""#,
    )
    .unwrap();
    let crates_io_dep_re =
        Regex::new(r#"(?:oxidizemath|math_explorer)\s*=\s*\{\s*version\s*=\s*"([^"]+)""#).unwrap();
    let escaped_ws = ws_version.replace('-', "--");

    let badges: Vec<&str> = badge_re
        .captures_iter(&content)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    let tags: Vec<&str> = git_tag_re
        .captures_iter(&content)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    let has_crates_io_dep = crates_io_dep_re.is_match(&content);

    let badges_ok =
        !badges.is_empty() && badges.iter().all(|b| *b == ws_version || *b == escaped_ws);
    let tags_ok = !tags.is_empty() && tags.iter().all(|t| *t == ws_version) && !has_crates_io_dep;
    if !badges_ok || !tags_ok {
        eprintln!(
            "[!] Version sync mismatch in {}: expected version badge and tagged Git dependency snippet (tag = \"v{}\") to match [workspace.package].version = \"{}\"",
            readme_path.display(),
            ws_version,
            ws_version
        );
        return false;
    }
    true
}

fn check_json_manifest_version(path: &Path, ws_version: &str) -> bool {
    if !path.is_file() {
        return true;
    }
    let Ok(raw) = fs::read_to_string(path) else {
        eprintln!("[!] Failed to read polyglot manifest {}", path.display());
        return false;
    };
    let parsed: Result<serde_json::Value, _> = serde_json::from_str(&raw);
    let found = parsed.ok().and_then(|v| {
        v.get("version")
            .and_then(serde_json::Value::as_str)
            .map(String::from)
    });
    if found.as_deref() != Some(ws_version) {
        eprintln!(
            "[!] Polyglot version mismatch in {}: expected \"{}\", found {:?}",
            path.display(),
            ws_version,
            found
        );
        return false;
    }
    true
}

fn check_toml_manifest_version(path: &Path, table_key: Option<&str>, ws_version: &str) -> bool {
    if !path.is_file() {
        return true;
    }
    let Ok(raw) = fs::read_to_string(path) else {
        eprintln!("[!] Failed to read polyglot manifest {}", path.display());
        return false;
    };
    let parsed: Result<Value, _> = toml::from_str(&raw);
    let found = parsed.ok().and_then(|v| {
        let node = match table_key {
            Some(k) => v.get(k)?,
            None => &v,
        };
        node.get("version")
            .and_then(Value::as_str)
            .map(String::from)
    });
    if found.as_deref() != Some(ws_version) {
        eprintln!(
            "[!] Polyglot version mismatch in {}: expected \"{}\", found {:?}",
            path.display(),
            ws_version,
            found
        );
        return false;
    }
    true
}

fn check_r_description_version(path: &Path, ws_version: &str) -> bool {
    if !path.is_file() {
        return true;
    }
    let Ok(raw) = fs::read_to_string(path) else {
        eprintln!("[!] Failed to read polyglot manifest {}", path.display());
        return false;
    };
    let found = raw
        .lines()
        .find_map(|line| line.strip_prefix("Version:").map(|v| v.trim().to_string()));
    if found.as_deref() != Some(ws_version) {
        eprintln!(
            "[!] Polyglot version mismatch in {}: expected \"{}\", found {:?}",
            path.display(),
            ws_version,
            found
        );
        return false;
    }
    true
}

pub(super) fn check_polyglot_version_sync(ws_root: &Path, ws_version: &str) -> bool {
    let mut passed = true;
    if !check_json_manifest_version(
        &ws_root.join("crates/04_bindings/oxidize_wasm/package.json"),
        ws_version,
    ) {
        passed = false;
    }
    if !check_toml_manifest_version(
        &ws_root.join("crates/04_bindings/oxidize_py/pyproject.toml"),
        Some("project"),
        ws_version,
    ) {
        passed = false;
    }
    if !check_toml_manifest_version(
        &ws_root.join("bindings/julia/OxidizeMath.jl/Project.toml"),
        None,
        ws_version,
    ) {
        passed = false;
    }
    if !check_r_description_version(
        &ws_root.join("bindings/r/oxidizemath/DESCRIPTION"),
        ws_version,
    ) {
        passed = false;
    }
    passed
}

fn has_no_packager_version_override(path: &Path, parsed: &Value) -> bool {
    if parsed
        .get("package")
        .and_then(|p| p.get("metadata"))
        .and_then(|m| m.get("packager"))
        .and_then(|pk| pk.get("version"))
        .is_some()
    {
        eprintln!(
            "[!] Version mismatch in {}: [package.metadata.packager].version must be omitted so cargo-packager inherits [package].version",
            path.display()
        );
        return false;
    }
    true
}

fn check_fallback_explicit_version(
    path: &Path,
    explicit_ver: Option<&str>,
    ctx: &WorkspaceVersionContext,
    packager_ok: bool,
) -> bool {
    match explicit_ver {
        Some(_) if ctx.workspace_version.is_none() => packager_ok,
        Some(other) => {
            eprintln!(
                "[!] Version mismatch in {}: hardcoded version = \"{other}\" is disallowed; use `version.workspace = true`",
                path.display()
            );
            false
        }
        None => {
            eprintln!(
                "[!] Version mismatch in {}: missing valid [package].version",
                path.display()
            );
            false
        }
    }
}

pub(super) fn check_member_version_and_packager(
    member: &str,
    path: &Path,
    parsed: &Value,
    ctx: &WorkspaceVersionContext,
) -> bool {
    let packager_ok = has_no_packager_version_override(path, parsed);
    let inherits_ws = has_workspace_version_inheritance(parsed);
    let explicit_ver = parsed
        .get("package")
        .and_then(|p| p.get("version"))
        .and_then(Value::as_str);

    if inherits_ws && ctx.workspace_version.is_none() {
        eprintln!(
            "[!] Version mismatch in {}: version.workspace = true requires [workspace.package].version in root Cargo.toml",
            path.display()
        );
        return false;
    }
    match parse_member_release_role(member, parsed) {
        Some(ReleaseRole::Release) => {
            if !inherits_ws {
                eprintln!(
                    "[!] Version mismatch in {}: release crate must set `version.workspace = true`",
                    path.display()
                );
                return false;
            }
            return packager_ok;
        }
        Some(ReleaseRole::Vendored) => {
            if explicit_ver.is_none() || (ctx.has_egui_plot_patch && explicit_ver != Some("0.34.1"))
            {
                eprintln!(
                    "[!] Version mismatch in {}: vendored egui_plot must preserve explicit version = \"0.34.1\"",
                    path.display()
                );
                return false;
            }
            return packager_ok;
        }
        Some(ReleaseRole::Internal) => {
            if explicit_ver != Some("0.1.0") {
                eprintln!(
                    "[!] Version mismatch in {}: internal foundation/tooling crate must retain version = \"0.1.0\"",
                    path.display()
                );
                return false;
            }
            return packager_ok;
        }
        None => {}
    }
    if inherits_ws || explicit_ver == Some("0.1.0") {
        return packager_ok;
    }
    check_fallback_explicit_version(path, explicit_ver, ctx, packager_ok)
}
