//! Pure-`std` TOML section, key, array, and Cargo workspace root discovery helpers.

use crate::error::WorkspaceError;
use std::fs;
use std::path::{Path, PathBuf};

/// Strips an unquoted `# ...` TOML line comment while respecting single/double quotes and escapes.
#[must_use]
pub fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_double {
            escaped = true;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '#' && !in_double && !in_single {
            return &line[..idx];
        }
    }
    line
}

/// Unquotes a single- or double-quoted TOML scalar string, returning the borrowed slice.
///
/// ```
/// use workspace_manifest::toml_lite::unquote_str_slice;
///
/// assert_eq!(unquote_str_slice(" \"Validated\" "), Some("Validated"));
/// assert_eq!(unquote_str_slice("unquoted"), None);
/// ```
#[must_use]
pub fn unquote_str_slice(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        Some(&trimmed[1..trimmed.len() - 1])
    } else {
        None
    }
}

/// Unquotes a single- or double-quoted TOML scalar string.
#[must_use]
pub fn unquote_str(raw: &str) -> Option<String> {
    unquote_str_slice(raw).map(str::to_string)
}

/// Parses a TOML boolean scalar (`true` or `false`).
#[must_use]
pub fn parse_bool_str(raw: &str) -> Option<bool> {
    match raw.trim() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

/// Returns `true` when `content` contains an exact `[<section>]` table header.
#[must_use]
pub fn has_toml_section(content: &str, section: &str) -> bool {
    let header = format!("[{section}]");
    content
        .lines()
        .map(|l| strip_toml_comment(l).trim())
        .any(|l| l == header)
}

/// Extracts the comment-stripped lines belonging to `[<section>]`.
#[must_use]
pub fn extract_section_body(content: &str, section: &str) -> Option<String> {
    let header = format!("[{section}]");
    let mut in_section = false;
    let mut collected = String::new();
    for raw_line in content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.starts_with('[') && line.ends_with(']') {
            if in_section {
                break;
            }
            if line == header {
                in_section = true;
            }
            continue;
        }
        if in_section {
            collected.push_str(line);
            collected.push('\n');
        }
    }
    in_section.then_some(collected)
}

/// Parses a quoted string value for `target_key` inside a TOML section body.
#[must_use]
pub fn parse_key_string(section_body: &str, target_key: &str) -> Option<String> {
    for line in section_body.lines() {
        if let Some((key, raw_val)) = line.split_once('=')
            && key.trim() == target_key
        {
            return unquote_str(raw_val);
        }
    }
    None
}

/// Parses all single- or double-quoted string items inside a TOML array body.
#[must_use]
pub fn parse_quoted_array_items(array_body: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut chars = array_body.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let mut val = String::new();
            for next in chars.by_ref() {
                if next == quote {
                    items.push(val);
                    break;
                }
                val.push(next);
            }
        }
    }
    items
}

/// Validates basic TOML bracket and quote balance without external crates.
pub fn validate_toml_bracket_balance(content: &str) -> Result<(), WorkspaceError> {
    let mut bracket_depth: i32 = 0;
    let mut in_double = false;
    let mut in_single = false;
    let mut in_comment = false;
    let mut escaped = false;

    for ch in content.chars() {
        if ch == '\n' {
            in_comment = false;
            escaped = false;
            continue;
        }
        if in_comment || escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_double {
            escaped = true;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if !in_double && !in_single {
            if ch == '#' {
                in_comment = true;
            } else if ch == '[' {
                bracket_depth += 1;
            } else if ch == ']' {
                bracket_depth -= 1;
                if bracket_depth < 0 {
                    return Err(WorkspaceError::InvalidManifestSyntax(
                        "unmatched ']'".to_string(),
                    ));
                }
            }
        }
    }
    if in_double || in_single || bracket_depth != 0 {
        return Err(WorkspaceError::InvalidManifestSyntax(
            "malformed TOML syntax".to_string(),
        ));
    }
    Ok(())
}

/// Walks `start` and its ancestors to find the directory whose `Cargo.toml` defines `[workspace]`.
#[must_use]
pub fn find_workspace_root(start: &Path) -> Option<PathBuf> {
    let base = if start.is_file() {
        start.parent()?
    } else {
        start
    };
    let resolved = fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf());
    for ancestor in resolved.ancestors() {
        let manifest = ancestor.join("Cargo.toml");
        if let Ok(content) = fs::read_to_string(&manifest)
            && has_toml_section(&content, "workspace")
        {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}

/// Parses `workspace.members` from a `Cargo.toml` string using only `std`.
pub fn parse_workspace_members_std(content: &str) -> Result<Vec<String>, WorkspaceError> {
    let ws_body = extract_section_body(content, "workspace")
        .ok_or(WorkspaceError::MissingWorkspaceSection)?;
    for (idx, line) in ws_body.lines().enumerate() {
        if let Some((key, rest)) = line.split_once('=')
            && key.trim() == "members"
        {
            let tail: String = std::iter::once(rest)
                .chain(ws_body.lines().skip(idx + 1))
                .collect::<Vec<_>>()
                .join("\n");
            let open = tail.find('[').ok_or_else(|| {
                WorkspaceError::InvalidManifestSyntax(
                    "Malformed workspace.members array".to_string(),
                )
            })?;
            let close = tail[open + 1..].find(']').ok_or_else(|| {
                WorkspaceError::InvalidManifestSyntax(
                    "Unterminated workspace.members array".to_string(),
                )
            })?;
            return Ok(parse_quoted_array_items(&tail[open + 1..open + 1 + close]));
        }
    }
    Err(WorkspaceError::MissingMembersArray)
}

/// Extracts `[package].name` from a `Cargo.toml` string using only `std`.
#[must_use]
pub fn parse_package_name_std(manifest_content: &str) -> Option<String> {
    let body = extract_section_body(manifest_content, "package")?;
    parse_key_string(&body, "name")
}

/// Extracts `[package].edition` from a `Cargo.toml` string using only `std`.
#[must_use]
pub fn parse_package_edition_std(manifest_content: &str) -> Option<String> {
    let body = extract_section_body(manifest_content, "package")?;
    parse_key_string(&body, "edition")
}

/// Extracts `[workspace.package].version` from a root `Cargo.toml` string using only `std`.
#[must_use]
pub fn parse_workspace_version_std(root_manifest_content: &str) -> Option<String> {
    let body = extract_section_body(root_manifest_content, "workspace.package")?;
    parse_key_string(&body, "version")
}

/// Extracts package names patched under `[patch.crates-io]` in a root `Cargo.toml`.
#[must_use]
pub fn parse_patched_crates_std(root_manifest_content: &str) -> Vec<String> {
    let Some(body) = extract_section_body(root_manifest_content, "patch.crates-io") else {
        return Vec::new();
    };
    body.lines()
        .filter_map(|line| {
            let (k, _) = line.split_once('=')?;
            let key = k.trim().trim_matches('"').trim_matches('\'');
            (!key.is_empty()).then(|| key.to_string())
        })
        .collect()
}

/// Returns `true` when `[lib]` sets `proc-macro = true` or `proc_macro = true`.
#[must_use]
pub fn is_proc_macro_manifest(content: &str) -> bool {
    extract_section_body(content, "lib").is_some_and(|lib_body| {
        lib_body.lines().any(|line| {
            line.split_once('=').is_some_and(|(k, v)| {
                matches!(k.trim(), "proc-macro" | "proc_macro") && v.trim() == "true"
            })
        })
    })
}

/// Extracts all declared feature keys from the `[features]` table of a `Cargo.toml` string using only `std`.
///
/// Tracks bracket nesting depth so multiline feature arrays are skipped accurately.
#[must_use]
pub fn parse_feature_keys_std(manifest_content: &str) -> Vec<String> {
    let Some(body) = extract_section_body(manifest_content, "features") else {
        return Vec::new();
    };
    let mut keys = Vec::new();
    let mut bracket_depth: i32 = 0;
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if bracket_depth == 0
            && let Some((raw_key, _)) = trimmed.split_once('=')
        {
            let key = raw_key.trim().trim_matches('"').trim_matches('\'');
            if !key.is_empty() && !keys.iter().any(|existing| existing == key) {
                keys.push(key.to_string());
            }
        }
        update_array_bracket_depth(trimmed, &mut bracket_depth);
    }
    keys
}

fn update_array_bracket_depth(line: &str, depth: &mut i32) {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_double {
            escaped = true;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if !in_double && !in_single {
            if ch == '[' {
                *depth += 1;
            } else if ch == ']' {
                *depth = (*depth - 1).max(0);
            }
        }
    }
}

/// Finds the workspace-relative member directory path for `package_name`, if present.
#[must_use]
pub fn find_package_member_path_std(workspace_root: &Path, package_name: &str) -> Option<String> {
    let root_toml = fs::read_to_string(workspace_root.join("Cargo.toml")).ok()?;
    for member in parse_workspace_members_std(&root_toml).ok()? {
        let norm = member
            .replace('\\', "/")
            .trim_start_matches("./")
            .trim_end_matches('/')
            .to_string();
        let manifest = fs::read_to_string(workspace_root.join(&norm).join("Cargo.toml")).ok()?;
        if parse_package_name_std(&manifest).as_deref() == Some(package_name) {
            return Some(norm);
        }
    }
    None
}
