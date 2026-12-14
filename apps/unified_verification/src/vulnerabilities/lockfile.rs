use crate::whitelist::SecurityConfig;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use toml::Value;

fn is_valid_sha256_hex(checksum: &str) -> bool {
    checksum.len() == 64
        && checksum
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_external_package(
    pkg: &Value,
    allowed_sources: &BTreeSet<&str>,
    violations: &mut Vec<String>,
) -> Option<(String, String)> {
    let name = pkg.get("name").and_then(Value::as_str)?;
    let version = pkg.get("version").and_then(Value::as_str)?;
    let source = pkg.get("source").and_then(Value::as_str)?;

    if !allowed_sources.contains(source) {
        violations.push(format!(
            "[!] Disallowed Cargo.lock source for {name} {version}: `{source}`"
        ));
    }
    if source.contains("crates.io") {
        let checksum = pkg.get("checksum").and_then(Value::as_str).unwrap_or("");
        if !is_valid_sha256_hex(checksum) {
            violations.push(format!(
                "[!] Missing or invalid SHA-256 checksum for crates.io package {name} {version}"
            ));
        }
    }
    Some((name.to_string(), version.to_string()))
}

/// Verifies `Cargo.lock` external registry sources, crates.io SHA-256 checksums, and duplicate crate ceilings.
pub(crate) fn check_lockfile_sources_and_duplicates(
    lock_path: &Path,
    cfg: &SecurityConfig,
) -> Result<usize, Vec<String>> {
    if cfg.allowed_sources.is_empty() {
        return Err(vec![
            "[!] [security] allowed_sources in verification_whitelist.toml must not be empty"
                .to_string(),
        ]);
    }
    let Some(max_duplicates) = cfg.max_duplicate_crate_families else {
        return Err(vec![
            "[!] [security] max_duplicate_crate_families must be configured".to_string(),
        ]);
    };

    let content = fs::read_to_string(lock_path)
        .map_err(|e| vec![format!("[!] Failed to read {}: {e}", lock_path.display())])?;
    let parsed: Value = toml::from_str(&content)
        .map_err(|e| vec![format!("[!] Failed to parse {}: {e}", lock_path.display())])?;
    let Some(packages) = parsed.get("package").and_then(Value::as_array) else {
        return Err(vec![format!(
            "[!] {} contains no [[package]] entries",
            lock_path.display()
        )]);
    };

    let allowed: BTreeSet<&str> = cfg.allowed_sources.iter().map(String::as_str).collect();
    let mut violations = Vec::new();
    let mut versions_by_crate: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for pkg in packages {
        if let Some((name, version)) = validate_external_package(pkg, &allowed, &mut violations) {
            versions_by_crate.entry(name).or_default().insert(version);
        }
    }

    let duplicate_families = versions_by_crate
        .values()
        .filter(|versions| versions.len() > 1)
        .count();
    if duplicate_families > max_duplicates {
        violations.push(format!(
            "[!] Cargo.lock has {duplicate_families} duplicate crate families, exceeding ceiling {max_duplicates}"
        ));
    }

    if violations.is_empty() {
        Ok(duplicate_families)
    } else {
        Err(violations)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SpdxToken {
    LParen,
    RParen,
    And,
    Or,
    Atom(String),
}

fn lex_spdx_raw(expr: &str) -> Vec<String> {
    let mut raw = Vec::new();
    let mut cur = String::new();
    for ch in expr.chars() {
        if ch.is_whitespace() {
            if !cur.is_empty() {
                raw.push(std::mem::take(&mut cur));
            }
        } else if matches!(ch, '(' | ')' | '/') {
            if !cur.is_empty() {
                raw.push(std::mem::take(&mut cur));
            }
            raw.push(ch.to_string());
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        raw.push(cur);
    }
    raw
}

fn tokenize_spdx(expr: &str) -> Option<Vec<SpdxToken>> {
    let raw = lex_spdx_raw(expr);
    if raw.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(raw.len());
    let mut idx = 0usize;
    while idx < raw.len() {
        match raw[idx].as_str() {
            "(" => tokens.push(SpdxToken::LParen),
            ")" => tokens.push(SpdxToken::RParen),
            "/" | "OR" => tokens.push(SpdxToken::Or),
            "AND" => tokens.push(SpdxToken::And),
            "WITH" => {
                let Some(SpdxToken::Atom(prev)) = tokens.pop() else {
                    return None;
                };
                let exc = raw.get(idx + 1)?;
                if matches!(exc.as_str(), "(" | ")" | "/" | "OR" | "AND" | "WITH") {
                    return None;
                }
                tokens.push(SpdxToken::Atom(format!("{prev} WITH {exc}")));
                idx += 1;
            }
            atom => tokens.push(SpdxToken::Atom(atom.to_string())),
        }
        idx += 1;
    }
    Some(tokens)
}

fn parse_spdx_or(
    tokens: &[SpdxToken],
    pos: &mut usize,
    pred: &impl Fn(&str) -> bool,
) -> Option<bool> {
    let mut lhs = parse_spdx_and(tokens, pos, pred)?;
    while matches!(tokens.get(*pos), Some(SpdxToken::Or)) {
        *pos += 1;
        let rhs = parse_spdx_and(tokens, pos, pred)?;
        lhs = lhs || rhs;
    }
    Some(lhs)
}

fn parse_spdx_and(
    tokens: &[SpdxToken],
    pos: &mut usize,
    pred: &impl Fn(&str) -> bool,
) -> Option<bool> {
    let mut lhs = parse_spdx_primary(tokens, pos, pred)?;
    while matches!(tokens.get(*pos), Some(SpdxToken::And)) {
        *pos += 1;
        let rhs = parse_spdx_primary(tokens, pos, pred)?;
        lhs = lhs && rhs;
    }
    Some(lhs)
}

fn parse_spdx_primary(
    tokens: &[SpdxToken],
    pos: &mut usize,
    pred: &impl Fn(&str) -> bool,
) -> Option<bool> {
    match tokens.get(*pos)? {
        SpdxToken::LParen => {
            *pos += 1;
            let inner = parse_spdx_or(tokens, pos, pred)?;
            if !matches!(tokens.get(*pos), Some(SpdxToken::RParen)) {
                return None;
            }
            *pos += 1;
            Some(inner)
        }
        SpdxToken::Atom(id) => {
            *pos += 1;
            Some(pred(id.as_str()))
        }
        SpdxToken::RParen | SpdxToken::And | SpdxToken::Or => None,
    }
}

fn eval_spdx_with(expr: &str, pred: impl Fn(&str) -> bool) -> Option<bool> {
    let tokens = tokenize_spdx(expr)?;
    let mut pos = 0usize;
    match parse_spdx_or(&tokens, &mut pos, &pred) {
        Some(ok) if pos == tokens.len() => Some(ok),
        _ => None,
    }
}

/// Evaluates an SPDX license expression against an allowlist of approved license identifiers.
pub(crate) fn evaluate_spdx_expression(expr: &str, allowed: &BTreeSet<&str>) -> bool {
    eval_spdx_with(expr, |id| allowed.contains(id)).unwrap_or(false)
}

fn spdx_requires_copyleft(expr: &str) -> Option<bool> {
    eval_spdx_with(expr, |id| {
        !(id.starts_with("AGPL-") || id.starts_with("GPL-"))
    })
    .map(|can_be_non_copyleft| !can_be_non_copyleft)
}

fn is_non_dev_dep(dep: &serde_json::Value) -> bool {
    match dep.get("dep_kinds").and_then(serde_json::Value::as_array) {
        Some(kinds) if !kinds.is_empty() => kinds
            .iter()
            .any(|k| k.get("kind").and_then(serde_json::Value::as_str) != Some("dev")),
        _ => true,
    }
}

fn check_dependency_license_edges(
    meta: &serde_json::Value,
    pkg_info: &BTreeMap<&str, (&str, &str, &str)>,
    violations: &mut Vec<String>,
) {
    let Some(nodes) = meta
        .get("resolve")
        .and_then(|r| r.get("nodes"))
        .and_then(serde_json::Value::as_array)
    else {
        return;
    };
    for node in nodes {
        let Some(parent_id) = node.get("id").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(&(parent_name, parent_ver, parent_lic)) = pkg_info.get(parent_id) else {
            continue;
        };
        if spdx_requires_copyleft(parent_lic) != Some(false) {
            continue;
        }
        let Some(deps) = node.get("deps").and_then(serde_json::Value::as_array) else {
            continue;
        };
        for dep in deps.iter().filter(|d| is_non_dev_dep(d)) {
            let Some(dep_id) = dep.get("pkg").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let Some(&(dep_name, dep_ver, dep_lic)) = pkg_info.get(dep_id) else {
                continue;
            };
            if spdx_requires_copyleft(dep_lic) == Some(true) {
                violations.push(format!(
                    "[!] Incompatible license edge: permissive crate {parent_name} {parent_ver} (`{parent_lic}`) has a normal/build dependency on copyleft crate {dep_name} {dep_ver} (`{dep_lic}`)"
                ));
            }
        }
    }
}

/// Audits `cargo metadata --format-version 1` JSON so every workspace member and external crate satisfies `allowed_licenses` and dependency license compatibility.
pub(crate) fn check_metadata_licenses_json(
    meta: &serde_json::Value,
    allowed_licenses: &[String],
) -> Result<usize, Vec<String>> {
    if allowed_licenses.is_empty() {
        return Err(vec![
            "[!] [security] allowed_licenses in verification_whitelist.toml must not be empty"
                .to_string(),
        ]);
    }
    let Some(packages) = meta.get("packages").and_then(serde_json::Value::as_array) else {
        return Err(vec![
            "[!] cargo metadata JSON is missing `packages` array".to_string(),
        ]);
    };

    let allowed: BTreeSet<&str> = allowed_licenses.iter().map(String::as_str).collect();
    let mut checked = 0usize;
    let mut violations = Vec::new();
    let mut pkg_info: BTreeMap<&str, (&str, &str, &str)> = BTreeMap::new();

    for pkg in packages {
        checked += 1;
        let is_workspace_member = pkg.get("source").is_none_or(serde_json::Value::is_null);
        let kind = if is_workspace_member {
            "Workspace crate"
        } else {
            "External crate"
        };
        let name = pkg
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown");
        let version = pkg
            .get("version")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown");
        let license = pkg
            .get("license")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if let Some(id) = pkg.get("id").and_then(serde_json::Value::as_str) {
            pkg_info.insert(id, (name, version, license));
        }
        if license.trim().is_empty() {
            violations.push(format!(
                "[!] {kind} {name} {version} is missing an SPDX `license` field"
            ));
        } else if !evaluate_spdx_expression(license, &allowed) {
            violations.push(format!(
                "[!] Disallowed SPDX license `{license}` on {kind} {name} {version}"
            ));
        }
    }

    check_dependency_license_edges(meta, &pkg_info, &mut violations);

    if violations.is_empty() {
        Ok(checked)
    } else {
        Err(violations)
    }
}

/// Runs `cargo metadata --format-version 1 --locked` in `workspace_root` and validates workspace and external licenses.
pub(crate) fn check_metadata_licenses(
    workspace_root: &Path,
    allowed_licenses: &[String],
) -> Result<usize, Vec<String>> {
    let output = Command::new("cargo")
        .current_dir(workspace_root)
        .args(["metadata", "--format-version", "1", "--locked"])
        .output()
        .map_err(|e| vec![format!("[!] Failed to spawn `cargo metadata`: {e}")])?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(vec![format!(
            "[!] `cargo metadata --format-version 1 --locked` failed: {}",
            stderr.trim()
        )]);
    }
    let meta: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| vec![format!("[!] Failed to parse `cargo metadata` JSON: {e}")])?;
    check_metadata_licenses_json(&meta, allowed_licenses)
}

/// Parses external `(name, version)` pairs from `cargo tree --format "{p}" --prefix none` output.
pub(crate) fn parse_cargo_tree_external_packages(stdout: &str) -> BTreeSet<(String, String)> {
    let mut external = BTreeSet::new();
    for line in stdout.lines() {
        let mut parts = line.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        let Some(ver_token) = parts.next() else {
            continue;
        };
        let Some(version) = ver_token.strip_prefix('v') else {
            continue;
        };
        let is_local_path =
            parts.any(|tok| tok.starts_with("(/") || tok.starts_with('(') && tok.contains(":\\"));
        if !is_local_path {
            external.insert((name.to_string(), version.to_string()));
        }
    }
    external
}

fn run_cargo_tree_external(
    workspace_root: &Path,
    all_targets: bool,
) -> Result<BTreeSet<(String, String)>, String> {
    let mut args = vec![
        "tree",
        "--workspace",
        "--edges",
        "normal,build,dev",
        "--format",
        "{p}",
        "--prefix",
        "none",
        "--locked",
    ];
    if all_targets {
        args.push("--target");
        args.push("all");
    }
    let output = Command::new("cargo")
        .current_dir(workspace_root)
        .args(&args)
        .output()
        .map_err(|e| format!("[!] Failed to spawn `cargo tree`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("[!] `cargo tree` failed: {}", stderr.trim()));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(parse_cargo_tree_external_packages(&stdout))
}

/// Counts duplicate crate families in the compiled host graph and enforces `max_host_duplicates`.
pub(crate) fn check_host_duplicate_crate_families(
    workspace_root: &Path,
    max_host_duplicates: usize,
) -> Result<usize, Vec<String>> {
    let external = run_cargo_tree_external(workspace_root, false).map_err(|e| vec![e])?;
    let mut versions_by_crate: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (name, version) in external {
        versions_by_crate.entry(name).or_default().insert(version);
    }
    let duplicate_families = versions_by_crate
        .values()
        .filter(|versions| versions.len() > 1)
        .count();
    if duplicate_families > max_host_duplicates {
        return Err(vec![format!(
            "[!] Compiled host dependency graph has {duplicate_families} duplicate crate families, exceeding ceiling {max_host_duplicates}"
        )]);
    }
    Ok(duplicate_families)
}

/// Collects active crates.io `(name, version)` pairs across all workspace targets, excluding unactivated `Cargo.lock` entries.
#[cfg(all(not(target_arch = "wasm32"), feature = "advisories"))]
pub(crate) fn collect_active_crates_io_packages(
    workspace_root: &Path,
) -> Result<Vec<(String, String)>, String> {
    let active_external = run_cargo_tree_external(workspace_root, true)?;
    let lock_path = workspace_root.join("Cargo.lock");
    let content = fs::read_to_string(&lock_path)
        .map_err(|e| format!("[!] Failed to read {}: {e}", lock_path.display()))?;
    let parsed: Value = toml::from_str(&content)
        .map_err(|e| format!("[!] Failed to parse {}: {e}", lock_path.display()))?;
    let mut crates_io_set = BTreeSet::new();
    if let Some(packages) = parsed.get("package").and_then(Value::as_array) {
        for pkg in packages {
            let source = pkg.get("source").and_then(Value::as_str).unwrap_or("");
            if !source.contains("crates.io") {
                continue;
            }
            if let (Some(name), Some(version)) = (
                pkg.get("name").and_then(Value::as_str),
                pkg.get("version").and_then(Value::as_str),
            ) {
                let key = (name.to_string(), version.to_string());
                if active_external.contains(&key) {
                    crates_io_set.insert(key);
                }
            }
        }
    }
    Ok(crates_io_set.into_iter().collect())
}
