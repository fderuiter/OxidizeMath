//! Ratcheted per-crate `src/` executable doctest floor enforcement.

use super::rs_fences::{extract_rs_doc_fences, is_executable_rust_fence};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Default thin-wrapper, harness, and vendored crates exempt from `src/` doctest floors.
pub const DEFAULT_DOCTEST_FLOOR_EXEMPT_CRATES: &[&str] =
    &["egui_plot", "markdown_tests", "math_explorer"];

/// Loaded doctest floor configuration from `verification_whitelist.toml`.
#[derive(Debug, Clone, Default)]
pub struct DoctestFloorConfig {
    pub exempt_crates: HashSet<String>,
    pub min_src_doctests: BTreeMap<String, usize>,
}

/// Loads `doctest_floor_exempt_crates` and `min_src_doctests` from `verification_whitelist.toml`.
pub fn load_doctest_floor_config(whitelist_path: &Path) -> DoctestFloorConfig {
    let cfg = crate::whitelist::load_whitelist_or_default(None, &[whitelist_path]);
    let doc_cfg = cfg.doc_verification.unwrap_or_default();

    let exempt_crates: HashSet<String> = match doc_cfg.doctest_floor_exempt_crates {
        Some(list) => list.into_iter().collect(),
        None => DEFAULT_DOCTEST_FLOOR_EXEMPT_CRATES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    };
    let min_src_doctests = doc_cfg.min_src_doctests.unwrap_or_default();
    DoctestFloorConfig {
        exempt_crates,
        min_src_doctests,
    }
}

fn collect_src_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_src_rs_files(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

/// Counts executable Rust doctest blocks across all `.rs` files under `<crate_dir>/src`.
pub fn count_crate_src_executable_doctests(crate_dir: &Path) -> usize {
    let mut rs_files = Vec::new();
    collect_src_rs_files(&crate_dir.join("src"), &mut rs_files);
    let mut count = 0usize;
    for rs_path in rs_files {
        let Ok(content) = fs::read_to_string(&rs_path) else {
            continue;
        };
        count += extract_rs_doc_fences(&content)
            .into_iter()
            .filter(|f| is_executable_rust_fence(&f.info_tag))
            .count();
    }
    count
}

fn read_package_meta(crate_dir: &Path, fallback_member: &str) -> (String, bool) {
    let manifest_path = crate_dir.join("Cargo.toml");
    let manifest = fs::read_to_string(&manifest_path).unwrap_or_default();
    let has_lib =
        crate_dir.join("src/lib.rs").is_file() || manifest.lines().any(|l| l.trim() == "[lib]");
    let fallback = fallback_member
        .rsplit('/')
        .next()
        .unwrap_or(fallback_member)
        .to_string();
    let name = toml::from_str::<toml::Value>(&manifest)
        .ok()
        .and_then(|v| {
            v.get("package")?
                .get("name")?
                .as_str()
                .map(ToString::to_string)
        })
        .unwrap_or(fallback);
    (name, has_lib)
}

/// Audits ratcheted per-crate `src/` executable doctest floors across the supplied `members`.
pub fn audit_crate_src_doctest_floors(workspace_root: &Path, members: &[String]) -> Vec<String> {
    let whitelist_path = workspace_root.join(crate::whitelist::WHITELIST_FILE_NAME);
    let config = load_doctest_floor_config(&whitelist_path);
    audit_crate_src_doctest_floors_with_config(workspace_root, members, &config)
}

/// Audits ratcheted per-crate `src/` executable doctest floors using an explicit config.
pub fn audit_crate_src_doctest_floors_with_config(
    workspace_root: &Path,
    members: &[String],
    config: &DoctestFloorConfig,
) -> Vec<String> {
    let mut violations = Vec::new();
    for member in members {
        let crate_dir = crate::manifest_cache::resolve_workspace_path_from(workspace_root, member);
        let (pkg_name, has_lib) = read_package_meta(&crate_dir, member);
        if !has_lib
            || config.exempt_crates.contains(&pkg_name)
            || config.exempt_crates.contains(member)
        {
            continue;
        }
        let actual = count_crate_src_executable_doctests(&crate_dir);
        match config.min_src_doctests.get(&pkg_name).copied() {
            None => violations.push(format!(
                "{pkg_name}: Missing ratcheted `[doc_verification.min_src_doctests]` floor in {member}/verification_debt.toml (found {actual} executable `src/` doctest(s))"
            )),
            Some(0) => violations.push(format!(
                "{pkg_name}: Ratcheted `src/` doctest floor must be >= 1 (configured 0)"
            )),
            Some(floor) if actual < floor => violations.push(format!(
                "{pkg_name}: Executable `src/` doctest count regressed below ratcheted floor ({actual} < {floor})"
            )),
            Some(_) => {}
        }
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_lib_crate(root: &Path, member: &str, pkg_name: &str, lib_rs: &str) {
        let dir = root.join(member);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            format!("[package]\nname = \"{pkg_name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
        )
        .unwrap();
        fs::write(dir.join("src/lib.rs"), lib_rs).unwrap();
    }

    #[test]
    fn enforces_ratcheted_floors_skips_exempt_and_ignores_non_executable_fences() {
        let tmp = crate::utils::test_utils::create_temp_test_dir("doctest_floors");
        write_lib_crate(
            &tmp,
            "crates/alpha",
            "alpha",
            "/// ```rust\n/// assert_eq!(1 + 1, 2);\n/// ```\n/// ```rust,ignore\n/// ignored();\n/// ```\npub fn a() {}\n",
        );
        write_lib_crate(
            &tmp,
            "crates/math_explorer",
            "math_explorer",
            "pub fn b() {}\n",
        );
        write_lib_crate(&tmp, "crates/untracked", "untracked", "pub fn c() {}\n");

        let mut cfg = DoctestFloorConfig {
            exempt_crates: HashSet::from(["math_explorer".to_string()]),
            min_src_doctests: BTreeMap::from([("alpha".to_string(), 1)]),
        };
        let members = vec![
            "crates/alpha".to_string(),
            "crates/math_explorer".to_string(),
        ];
        assert!(audit_crate_src_doctest_floors_with_config(&tmp, &members, &cfg).is_empty());

        cfg.min_src_doctests.insert("alpha".to_string(), 2);
        let regressed = audit_crate_src_doctest_floors_with_config(&tmp, &members, &cfg);
        assert_eq!(regressed.len(), 1);
        assert!(regressed[0].contains("regressed below ratcheted floor (1 < 2)"));

        let missing = audit_crate_src_doctest_floors_with_config(
            &tmp,
            &["crates/untracked".to_string()],
            &cfg,
        );
        assert_eq!(missing.len(), 1);
        assert!(
            missing[0].contains("Missing ratcheted `[doc_verification.min_src_doctests]` floor")
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
