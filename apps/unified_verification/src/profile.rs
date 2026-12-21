mod license_files;
mod manifest_policy;
mod npm_package;
mod trunk_policy;
mod version_sync;

use crate::doc_audit::manifest_model::WorkspaceManifestModel;
use crate::manifest_cache::ManifestCache;
use manifest_policy::{
    WorkspaceManifestPolicyContext, build_manifest_policy_context, check_member_discovery_metadata,
    check_member_external_deps_and_features, check_member_license,
};
use std::fs;
use std::path::Path;
use toml::Value;
use version_sync::{
    WorkspaceVersionContext, check_member_version_and_packager, check_polyglot_version_sync,
    check_readme_version_sync, normalize_member_rel, resolve_workspace_version_context,
};

const FORBIDDEN_MEMBER_PROFILES: &[&str] = &["release", "wasm-release", "dev", "test"];

fn check_root_profile_and_version(
    root_path: &Path,
    workspace_members: &[&str],
    auto_fix: bool,
    manifest_cache: &mut ManifestCache,
) -> (
    bool,
    WorkspaceVersionContext,
    WorkspaceManifestPolicyContext,
) {
    let empty_ctx = WorkspaceVersionContext {
        workspace_version: None,
        has_egui_plot_patch: false,
    };
    let (mut root_content, mut parsed) = match manifest_cache.get_or_load(root_path) {
        Ok(cached) => (cached.content.clone(), cached.parsed.clone()),
        Err(err) => {
            eprintln!("{err}");
            return (false, empty_ctx, WorkspaceManifestPolicyContext::default());
        }
    };

    let mut passed = ensure_root_overflow_checks(
        root_path,
        &mut root_content,
        &mut parsed,
        auto_fix,
        manifest_cache,
    );
    if !ensure_root_wasm_release_profile(
        root_path,
        workspace_members,
        &mut root_content,
        &parsed,
        auto_fix,
        manifest_cache,
    ) {
        passed = false;
    }

    let (ver_ok, ctx) =
        resolve_workspace_version_context(root_path, &parsed, workspace_members, manifest_cache);
    if !ver_ok {
        passed = false;
    }
    let ws_root = root_path.parent().unwrap_or_else(|| Path::new("."));
    let policy = build_manifest_policy_context(ws_root, &parsed, workspace_members, manifest_cache);
    (passed, ctx, policy)
}

fn ensure_root_overflow_checks(
    root_path: &Path,
    root_content: &mut String,
    parsed: &mut Value,
    auto_fix: bool,
    manifest_cache: &mut ManifestCache,
) -> bool {
    let release = parsed.get("profile").and_then(|p| p.get("release"));
    let has_checks = release
        .and_then(|r| r.get("overflow-checks"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let valid_opt = release
        .and_then(|r| r.get("opt-level"))
        .is_none_or(|opt| opt.as_integer() == Some(3));

    if has_checks && valid_opt {
        println!(
            "[+] Verified workspace root profile: [profile.release] overflow-checks = true is strictly enforced."
        );
        return true;
    }
    if !valid_opt {
        eprintln!(
            "[!] Profile mismatch: [profile.release] in {} must set opt-level = 3 (use [profile.wasm-release] for opt-level = \"z\")",
            root_path.display()
        );
        return false;
    }
    if auto_fix {
        println!(
            "[+] Auto-fixing: Adding [profile.release] overflow-checks = true to workspace root Cargo.toml"
        );
        if !root_content.ends_with('\n') {
            root_content.push('\n');
        }
        root_content.push_str("\n[profile.release]\noverflow-checks = true\n");
        fs::write(root_path, &*root_content).unwrap();
        manifest_cache.invalidate(root_path);
        if let Ok(reloaded) = toml::from_str::<Value>(root_content) {
            *parsed = reloaded;
        }
        true
    } else {
        eprintln!(
            "[!] Profile mismatch: workspace root Cargo.toml is missing [profile.release] overflow-checks = true"
        );
        false
    }
}

fn workspace_requires_wasm_release(root_path: &Path, workspace_members: &[&str]) -> bool {
    let root_dir = root_path.parent().unwrap_or_else(|| Path::new("."));
    workspace_members.iter().any(|m| {
        let norm = normalize_member_rel(m);
        norm == "oxidize_wasm"
            || norm.ends_with("/oxidize_wasm")
            || root_dir.join(&norm).join("Trunk.toml").is_file()
    })
}

fn validate_wasm_release_section(root_path: &Path, wasm_release: &Value) -> bool {
    let inherits_ok = wasm_release.get("inherits").and_then(Value::as_str) == Some("release");
    let opt_ok = wasm_release.get("opt-level").and_then(Value::as_str) == Some("z");
    let overflow_ok = wasm_release
        .get("overflow-checks")
        .is_none_or(|v| v.as_bool() == Some(true));

    if !inherits_ok {
        eprintln!(
            "[!] Profile mismatch: [profile.wasm-release] in {} must set inherits = \"release\"",
            root_path.display()
        );
    }
    if !opt_ok {
        eprintln!(
            "[!] Profile mismatch: [profile.wasm-release] in {} must set opt-level = \"z\"",
            root_path.display()
        );
    }
    if !overflow_ok {
        eprintln!(
            "[!] Profile mismatch: [profile.wasm-release] in {} must not disable overflow-checks",
            root_path.display()
        );
    }
    if inherits_ok && opt_ok && overflow_ok {
        println!(
            "[+] Verified workspace root profile: [profile.wasm-release] inherits = \"release\" with opt-level = \"z\"."
        );
        return true;
    }
    false
}

fn ensure_root_wasm_release_profile(
    root_path: &Path,
    workspace_members: &[&str],
    root_content: &mut String,
    parsed: &Value,
    auto_fix: bool,
    manifest_cache: &mut ManifestCache,
) -> bool {
    if let Some(wasm_release) = parsed.get("profile").and_then(|p| p.get("wasm-release")) {
        return validate_wasm_release_section(root_path, wasm_release);
    }
    if !workspace_requires_wasm_release(root_path, workspace_members) {
        return true;
    }
    if auto_fix {
        println!(
            "[+] Auto-fixing: Adding [profile.wasm-release] to workspace root {}",
            root_path.display()
        );
        if !root_content.ends_with('\n') {
            root_content.push('\n');
        }
        root_content
            .push_str("\n[profile.wasm-release]\ninherits = \"release\"\nopt-level = \"z\"\n");
        fs::write(root_path, &*root_content).unwrap();
        manifest_cache.invalidate(root_path);
        true
    } else {
        eprintln!(
            "[!] Profile mismatch: {} is missing [profile.wasm-release] (inherits = \"release\", opt-level = \"z\")",
            root_path.display()
        );
        false
    }
}

fn check_forbidden_member_profiles(
    path: &Path,
    content: &str,
    parsed: &Value,
    auto_fix: bool,
    manifest_cache: &mut ManifestCache,
) -> bool {
    let mut passed = true;
    let mut updated_content: Option<String> = None;

    for profile_name in FORBIDDEN_MEMBER_PROFILES {
        let has_profile = parsed
            .get("profile")
            .and_then(|p| p.get(*profile_name))
            .is_some();
        if !has_profile {
            continue;
        }
        if auto_fix {
            println!(
                "[+] Auto-fixing: Removing redundant [profile.{profile_name}] from {}",
                path.display()
            );
            let base = updated_content.as_deref().unwrap_or(content);
            updated_content = Some(remove_profile_section(base, profile_name));
        } else {
            eprintln!(
                "[!] Profile mismatch in {}: redundant [profile.{profile_name}] found. Configuration must be consolidated in workspace root.",
                path.display()
            );
            passed = false;
        }
    }

    if let Some(new_content) = updated_content {
        fs::write(path, new_content).unwrap();
        manifest_cache.invalidate(path);
    }

    passed
}

fn check_member_manifest(
    ws_root: &Path,
    member: &str,
    auto_fix: bool,
    ctx: &WorkspaceVersionContext,
    policy: &WorkspaceManifestPolicyContext,
    manifest_cache: &mut ManifestCache,
) -> bool {
    let path =
        crate::policy_audit::lint_policy::resolve_member_dir_in(ws_root, member).join("Cargo.toml");
    let (content, parsed) = match manifest_cache.get_or_load(&path) {
        Ok(cached) => (cached.content.clone(), cached.parsed.clone()),
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };

    let mut passed = manifest_cache.check_manifest_lints_once(member, &path, &parsed);
    if !check_member_version_and_packager(member, &path, &parsed, ctx) {
        passed = false;
    }
    if !check_member_license(&path, &parsed, policy) {
        passed = false;
    }
    if !check_member_discovery_metadata(&path, &parsed, policy) {
        passed = false;
    }
    if !check_member_external_deps_and_features(&path, &parsed, policy) {
        passed = false;
    }
    if !check_forbidden_member_profiles(&path, &content, &parsed, auto_fix, manifest_cache) {
        passed = false;
    }
    if !trunk_policy::check_member_trunk_config(ws_root, member) {
        passed = false;
    }

    passed
}

pub fn check_profiles_in_dir(ws_root: &Path, workspace_members: &[&str], auto_fix: bool) -> bool {
    let mut manifest_cache = ManifestCache::new();
    check_profiles_in_dir_with_cache(ws_root, workspace_members, auto_fix, &mut manifest_cache)
}

pub(crate) fn check_profiles_with_cache(
    workspace_members: &[&str],
    auto_fix: bool,
    manifest_cache: &mut ManifestCache,
) -> bool {
    let ws_root = crate::manifest_cache::workspace_root_dir();
    check_profiles_in_dir_with_cache(&ws_root, workspace_members, auto_fix, manifest_cache)
}

pub(crate) fn check_profiles_in_dir_with_cache(
    ws_root: &Path,
    workspace_members: &[&str],
    auto_fix: bool,
    manifest_cache: &mut ManifestCache,
) -> bool {
    let root_manifest = crate::manifest_cache::resolve_workspace_path_from(ws_root, "Cargo.toml");
    let (mut passed, ctx, policy) =
        check_root_profile_and_version(&root_manifest, workspace_members, auto_fix, manifest_cache);

    if let Some(ws_ver) = ctx.workspace_version.as_deref() {
        if !check_readme_version_sync(&root_manifest, workspace_members, ws_ver) {
            passed = false;
        }
        if !check_polyglot_version_sync(ws_root, ws_ver) {
            passed = false;
        }
        if !npm_package::check_wasm_npm_package_manifest(ws_root, ws_ver) {
            passed = false;
        }
    }

    for member in workspace_members {
        if !check_member_manifest(ws_root, member, auto_fix, &ctx, &policy, manifest_cache) {
            passed = false;
        }
    }

    if let Ok(model) = WorkspaceManifestModel::load(ws_root) {
        for violation in model.audit_tier_dependencies() {
            eprintln!("[!] {violation}");
            passed = false;
        }
    }

    passed
}

fn is_matching_profile_header(trimmed: &str, profile_name: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("[profile.") else {
        return false;
    };
    let Some(after_name) = rest.strip_prefix(profile_name) else {
        return false;
    };
    after_name.starts_with(']') || after_name.starts_with('.')
}

fn remove_profile_section(content: &str, profile_name: &str) -> String {
    let mut out = String::new();
    let mut in_target_profile = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if is_matching_profile_header(trimmed, profile_name) {
            in_target_profile = true;
            continue;
        }
        if in_target_profile && trimmed.starts_with('[') {
            in_target_profile = false;
        }
        if !in_target_profile {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.trim_end().to_string() + "\n"
}

#[cfg(test)]
mod dag_tests;
#[cfg(test)]
mod manifest_policy_tests;
#[cfg(test)]
mod tests;
