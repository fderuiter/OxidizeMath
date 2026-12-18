use std::collections::BTreeSet;

const WIX_ALPHA_BASE: u64 = 1_000;
const WIX_BETA_BASE: u64 = 10_000;
const WIX_RC_BASE: u64 = 20_000;
const WIX_MAX_MAJOR_MINOR: u64 = 255;
const WIX_MAX_PATCH_REVISION: u64 = 65_535;

fn parse_semver_uint(seg: &str, label: &str) -> Result<u64, String> {
    if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "Invalid {label} '{seg}': expected non-empty ASCII digits"
        ));
    }
    if seg.len() > 1 && seg.starts_with('0') {
        return Err(format!(
            "Invalid {label} '{seg}': SemVer numeric identifiers must not have leading zeroes"
        ));
    }
    seg.parse::<u64>()
        .map_err(|e| format!("Invalid {label} '{seg}': {e}"))
}

fn validate_prerelease_wix(pre: &str) -> Result<(), String> {
    if pre.is_empty() {
        return Err("SemVer pre-release suffix must not be empty".to_string());
    }
    let mapped = if let Some(rest) = pre.strip_prefix("alpha.") {
        WIX_ALPHA_BASE.checked_add(parse_semver_uint(rest, "alpha pre-release number")?)
    } else if let Some(rest) = pre.strip_prefix("beta.") {
        WIX_BETA_BASE.checked_add(parse_semver_uint(rest, "beta pre-release number")?)
    } else if let Some(rest) = pre.strip_prefix("rc.") {
        WIX_RC_BASE.checked_add(parse_semver_uint(rest, "rc pre-release number")?)
    } else if !pre.contains('.') && pre.bytes().all(|b| b.is_ascii_digit()) {
        Some(parse_semver_uint(pre, "numeric pre-release revision")?)
    } else {
        return Err(format!(
            "Unsupported pre-release '{pre}' for WiX mapping: expected alpha.N, beta.N, rc.N, or numeric revision <= {WIX_MAX_PATCH_REVISION}"
        ));
    };
    match mapped {
        Some(rev) if rev <= WIX_MAX_PATCH_REVISION => Ok(()),
        _ => Err(format!(
            "Mapped WiX revision for pre-release '{pre}' exceeds {WIX_MAX_PATCH_REVISION}"
        )),
    }
}

pub(crate) fn validate_release_version(raw: &str) -> Result<(), String> {
    if raw.is_empty() || raw.trim() != raw {
        return Err(format!(
            "Version '{raw}' must not be empty or contain surrounding whitespace"
        ));
    }
    if raw.starts_with('v') {
        return Err(format!(
            "Version '{raw}' must not include a leading 'v' (pass e.g. '0.5.2')"
        ));
    }
    if raw.contains('+') {
        return Err(format!(
            "SemVer +build metadata is prohibited in release version '{raw}'"
        ));
    }
    let (core, pre_opt) = match raw.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (raw, None),
    };
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() != 3 {
        return Err(format!(
            "Invalid SemVer core '{core}': expected MAJOR.MINOR.PATCH"
        ));
    }
    let major = parse_semver_uint(parts[0], "major version")?;
    let minor = parse_semver_uint(parts[1], "minor version")?;
    let patch = parse_semver_uint(parts[2], "patch version")?;
    if major > WIX_MAX_MAJOR_MINOR || minor > WIX_MAX_MAJOR_MINOR || patch > WIX_MAX_PATCH_REVISION
    {
        return Err(format!(
            "Version '{core}' exceeds WiX ProductVersion bounds (<=255.255.65535)"
        ));
    }
    if let Some(pre) = pre_opt {
        validate_prerelease_wix(pre)?;
    }
    Ok(())
}

fn replace_quoted_value_after_key(line: &str, key: &str, new_val: &str) -> Option<String> {
    let key_idx = line.find(key)?;
    let after_key = &line[key_idx + key.len()..];
    let first_quote = after_key.find('"')?;
    let rest = &after_key[first_quote + 1..];
    let second_quote = rest.find('"')?;
    let mut out = String::with_capacity(line.len() + new_val.len());
    out.push_str(&line[..key_idx + key.len() + first_quote + 1]);
    out.push_str(new_val);
    out.push_str(&rest[second_quote..]);
    Some(out)
}

pub(crate) fn update_toml_section_version(
    content: &str,
    section_header: Option<&str>,
    new_version: &str,
    label: &str,
) -> Result<String, String> {
    let mut in_section = section_header.is_none();
    let mut updated = false;
    let mut out = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_section = section_header.is_some_and(|hdr| trimmed == hdr);
            out.push(line.to_string());
            continue;
        }
        if in_section && !updated && is_version_assignment(trimmed) {
            let replaced = replace_quoted_value_after_key(line, "version", new_version)
                .ok_or_else(|| format!("Malformed version line in {label}: {line}"))?;
            out.push(replaced);
            updated = true;
        } else {
            out.push(line.to_string());
        }
    }
    if !updated {
        return Err(format!("Missing version field in {label}"));
    }
    Ok(join_lines_preserving_newline(content, &out))
}

fn is_version_assignment(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("version") else {
        return false;
    };
    rest.trim_start().starts_with('=')
}

pub(crate) fn update_json_version(
    content: &str,
    new_version: &str,
    label: &str,
) -> Result<String, String> {
    let mut updated = false;
    let mut out = Vec::new();
    for line in content.lines() {
        if !updated && line.trim_start().starts_with("\"version\"") {
            let colon_idx = line
                .find(':')
                .ok_or_else(|| format!("Malformed JSON version line in {label}: {line}"))?;
            let replaced = replace_quoted_value_after_key(&line[colon_idx..], ":", new_version)
                .ok_or_else(|| format!("Malformed JSON version value in {label}: {line}"))?;
            out.push(format!("{}{}", &line[..colon_idx], replaced));
            updated = true;
        } else {
            out.push(line.to_string());
        }
    }
    if !updated {
        return Err(format!("Missing \"version\" field in {label}"));
    }
    Ok(join_lines_preserving_newline(content, &out))
}

pub(crate) fn update_r_description_version(
    content: &str,
    new_version: &str,
    label: &str,
) -> Result<String, String> {
    let mut updated = false;
    let mut out = Vec::new();
    for line in content.lines() {
        if !updated && line.starts_with("Version:") {
            out.push(format!("Version: {new_version}"));
            updated = true;
        } else {
            out.push(line.to_string());
        }
    }
    if !updated {
        return Err(format!("Missing Version: field in {label}"));
    }
    Ok(join_lines_preserving_newline(content, &out))
}

fn replace_shields_badge_version(line: &str, new_version: &str) -> Option<String> {
    const PREFIX: &str = "https://img.shields.io/badge/version-";
    const SUFFIX: &str = "-blue.svg";
    let start = line.find(PREFIX)?;
    let ver_start = start + PREFIX.len();
    let suffix_rel = line[ver_start..].find(SUFFIX)?;
    let escaped = new_version.replace('-', "--");
    let mut next = format!(
        "{}{}{}",
        &line[..ver_start],
        escaped,
        &line[ver_start + suffix_rel..]
    );
    if let Some(alt_start) = next.find("alt=\"Workspace version ") {
        let alt_ver_start = alt_start + "alt=\"Workspace version ".len();
        if let Some(alt_end_rel) = next[alt_ver_start..].find('"') {
            next = format!(
                "{}{}{}",
                &next[..alt_ver_start],
                new_version,
                &next[alt_ver_start + alt_end_rel..]
            );
        }
    }
    Some(next)
}

fn replace_git_tag_pin(line: &str, new_version: &str) -> Option<String> {
    let trimmed = line.trim_start();
    if !(trimmed.starts_with("oxidizemath") || trimmed.starts_with("math_explorer")) {
        return None;
    }
    if !line.contains("git") || !line.contains("tag") {
        return None;
    }
    let tag_idx = line.find("tag")?;
    let after_tag = &line[tag_idx + 3..];
    let eq_idx = after_tag.find('=')?;
    let replaced =
        replace_quoted_value_after_key(&after_tag[eq_idx..], "=", &format!("v{new_version}"))?;
    Some(format!("{}{}", &line[..tag_idx + 3 + eq_idx], replaced))
}

pub(crate) fn update_readme_pins(
    content: &str,
    new_version: &str,
    require_badge: bool,
    label: &str,
) -> Result<String, String> {
    let mut badge_count = 0usize;
    let mut tag_count = 0usize;
    let mut out = Vec::new();
    for line in content.lines() {
        let mut current = line.to_string();
        if let Some(replaced) = replace_shields_badge_version(&current, new_version) {
            current = replaced;
            badge_count += 1;
        }
        if let Some(replaced) = replace_git_tag_pin(&current, new_version) {
            current = replaced;
            tag_count += 1;
        }
        out.push(current);
    }
    if require_badge && badge_count == 0 {
        return Err(format!("Missing shields.io version badge in {label}"));
    }
    if tag_count == 0 {
        return Err(format!("Missing Git tag dependency snippet in {label}"));
    }
    Ok(join_lines_preserving_newline(content, &out))
}

pub(crate) fn update_member_release_path_deps(
    content: &str,
    release_crate_names: &BTreeSet<String>,
    new_version: &str,
) -> String {
    let mut out = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim_start();
        let dep_name = trimmed
            .split_once('=')
            .map(|(lhs, _)| lhs.trim())
            .unwrap_or("");
        if release_crate_names.contains(dep_name)
            && line.contains("path")
            && line.contains("version")
            && let Some(replaced) = replace_quoted_value_after_key(line, "version", new_version)
        {
            out.push(replaced);
            continue;
        }
        out.push(line.to_string());
    }
    join_lines_preserving_newline(content, &out)
}

fn join_lines_preserving_newline(original: &str, lines: &[String]) -> String {
    let mut joined = lines.join("\n");
    if original.ends_with('\n') {
        joined.push('\n');
    }
    joined
}
