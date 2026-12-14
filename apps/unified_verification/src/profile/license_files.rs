use std::fs;
use std::path::Path;
use toml::Value;

const GENERIC_LICENSE_FILES: &[&str] = &[
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "COPYING",
    "COPYING.txt",
];

fn is_license_include_path(entry: &str) -> bool {
    if entry.contains('*') || entry.contains('?') || entry.contains('[') {
        return false;
    }
    let lower = entry.to_ascii_lowercase();
    lower.contains("license") || lower.contains("copying")
}

fn extract_spdx_license_atoms(expr: &str) -> Vec<String> {
    let mut atoms = Vec::new();
    let mut skip_exception = false;
    for raw in expr.split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '/')) {
        if raw.is_empty() {
            continue;
        }
        if skip_exception {
            skip_exception = false;
            continue;
        }
        match raw {
            "OR" | "AND" => {}
            "WITH" => skip_exception = true,
            atom => atoms.push(atom.to_string()),
        }
    }
    atoms
}

fn specific_license_candidates(spdx_id: &str) -> Vec<String> {
    if spdx_id == "MIT" {
        vec![
            "LICENSE-MIT".to_string(),
            "LICENSE-MIT.txt".to_string(),
            "LICENSE-MIT.md".to_string(),
        ]
    } else if spdx_id == "Apache-2.0" {
        vec![
            "LICENSE-APACHE".to_string(),
            "LICENSE-APACHE.txt".to_string(),
            "LICENSE-APACHE.md".to_string(),
            "LICENSE-APACHE-2.0".to_string(),
        ]
    } else if spdx_id.starts_with("AGPL-") {
        vec![
            "LICENSE-AGPL".to_string(),
            "LICENSE-AGPL-3.0".to_string(),
            "LICENSE-AGPL.txt".to_string(),
        ]
    } else if spdx_id.starts_with("GPL-") {
        vec![
            "LICENSE-GPL".to_string(),
            "LICENSE-GPL-3.0".to_string(),
            "LICENSE-GPL.txt".to_string(),
        ]
    } else {
        vec![format!("LICENSE-{spdx_id}")]
    }
}

fn generic_license_text_matches(content: &str, spdx_id: &str) -> bool {
    let upper = content.to_ascii_uppercase();
    if spdx_id.starts_with("AGPL-") {
        upper.contains("GNU AFFERO GENERAL PUBLIC LICENSE")
    } else if spdx_id.starts_with("GPL-") {
        upper.contains("GNU GENERAL PUBLIC LICENSE")
    } else if spdx_id == "MIT" {
        upper.contains("MIT LICENSE")
            || upper.contains("PERMISSION IS HEREBY GRANTED, FREE OF CHARGE")
    } else if spdx_id == "Apache-2.0" {
        upper.contains("APACHE LICENSE")
    } else {
        !content.trim().is_empty()
    }
}

fn has_matching_license_file(crate_dir: &Path, ws_root: &Path, spdx_id: &str) -> bool {
    let specific = specific_license_candidates(spdx_id);
    for dir in [crate_dir, ws_root] {
        for name in &specific {
            let candidate = dir.join(name);
            if candidate.is_file()
                && fs::read_to_string(&candidate).is_ok_and(|c| !c.trim().is_empty())
            {
                return true;
            }
        }
        for name in GENERIC_LICENSE_FILES {
            let candidate = dir.join(name);
            if candidate.is_file()
                && fs::read_to_string(&candidate)
                    .is_ok_and(|c| generic_license_text_matches(&c, spdx_id))
            {
                return true;
            }
        }
    }
    false
}

/// Verifies `package.license-file`, license paths in `package.include`, and matching on-disk license text files for declared SPDX identifiers.
pub(super) fn verify_member_license_files(
    manifest_path: &Path,
    parsed: &Value,
    ws_root: &Path,
    effective_license: Option<&str>,
) -> bool {
    let crate_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut passed = true;

    if let Some(pkg) = parsed.get("package") {
        if let Some(lf) = pkg.get("license-file").and_then(Value::as_str)
            && !crate_dir.join(lf).is_file()
        {
            eprintln!(
                "[!] License policy violation in {}: package.license-file references missing file `{lf}`",
                manifest_path.display()
            );
            passed = false;
        }
        if let Some(includes) = pkg.get("include").and_then(Value::as_array) {
            for entry in includes.iter().filter_map(Value::as_str) {
                if is_license_include_path(entry) && !crate_dir.join(entry).is_file() {
                    eprintln!(
                        "[!] License policy violation in {}: package.include references missing license file `{entry}`",
                        manifest_path.display()
                    );
                    passed = false;
                }
            }
        }
    }

    if let Some(expr) = effective_license {
        for atom in extract_spdx_license_atoms(expr) {
            if !has_matching_license_file(crate_dir, ws_root, &atom) {
                eprintln!(
                    "[!] License policy violation in {}: no matching license text file found on disk for declared SPDX license `{atom}`",
                    manifest_path.display()
                );
                passed = false;
            }
        }
    }

    passed
}
