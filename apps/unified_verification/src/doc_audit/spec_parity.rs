//! Fail-closed specification parity audit across `math_contract = true` pure/engine/domain crates,
//! `docs/math_specs/<crate>.md`, and `docs/math_specs/README.md`.

use super::manifest_model::WorkspaceManifestModel;
use oxidize_traceability::workspace::TierKind;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

fn is_math_spec_tier(tier: Option<TierKind>) -> bool {
    matches!(
        tier,
        Some(TierKind::Pure01 | TierKind::Engines02 | TierKind::Domains03)
    )
}

fn readme_indexes_spec(readme_content: &str, filename: &str) -> bool {
    let link_pattern = format!("({filename})");
    readme_content.contains(&link_pattern)
}

fn collect_disk_spec_files(specs_dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(specs_dir) else {
        return Vec::new();
    };
    let mut disk_specs: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if !p.is_file() || p.extension().and_then(|s| s.to_str()) != Some("md") {
                return None;
            }
            let name = p.file_name()?.to_str()?.to_string();
            (name != "README.md").then_some(name)
        })
        .collect();
    disk_specs.sort();
    disk_specs
}

/// Audits full parity between `math_contract = true` pure/engine/domain crates,
/// `docs/math_specs/<crate>.md` files, and index links in `docs/math_specs/README.md`.
#[must_use]
pub fn audit_math_spec_parity(
    workspace_root: &Path,
    model: &WorkspaceManifestModel,
) -> Vec<String> {
    let specs_dir = workspace_root.join("docs/math_specs");
    let required_pkgs: Vec<&str> = model
        .math_contract_pkgs()
        .into_iter()
        .filter(|pkg| is_math_spec_tier(pkg.effective_tier))
        .map(|pkg| pkg.name.as_str())
        .collect();
    if required_pkgs.is_empty() && !specs_dir.exists() {
        return Vec::new();
    }

    let readme_path = specs_dir.join("README.md");
    let readme_content = match fs::read_to_string(&readme_path) {
        Ok(c) => c,
        Err(err) => {
            return vec![format!(
                "[SPEC_PARITY] Missing or unreadable {}: {err}\n  Remediation: Create `docs/math_specs/README.md` indexing all mathematical specifications.",
                readme_path.display()
            )];
        }
    };

    let mut violations = Vec::new();
    let mut required_files = BTreeSet::new();
    for pkg_name in required_pkgs {
        let filename = format!("{pkg_name}.md");
        required_files.insert(filename.clone());
        if !specs_dir.join(&filename).is_file() {
            violations.push(format!(
                "[SPEC_PARITY] Missing mathematical specification `docs/math_specs/{filename}` for `math_contract = true` crate `{pkg_name}`.\n  Remediation: Author `docs/math_specs/{filename}` with the 4-part mathematical contract and link it from `docs/math_specs/README.md`."
            ));
        }
        if !readme_indexes_spec(&readme_content, &filename) {
            violations.push(format!(
                "[SPEC_PARITY] `docs/math_specs/README.md` omits index link `({filename})` for `math_contract = true` crate `{pkg_name}`.\n  Remediation: Add a specification index entry linking to `{filename}` in `docs/math_specs/README.md`."
            ));
        }
    }

    for filename in collect_disk_spec_files(&specs_dir) {
        if !required_files.contains(&filename) && !readme_indexes_spec(&readme_content, &filename) {
            violations.push(format!(
                "[SPEC_PARITY] `docs/math_specs/README.md` omits index link `({filename})` for specification file `docs/math_specs/{filename}`.\n  Remediation: Add an index entry linking to `{filename}` in `docs/math_specs/README.md`."
            ));
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::test_utils::TempTestDir;

    fn write_math_crate(root: &Path, dir: &str, name: &str, tier: &str, math_contract: bool) {
        let crate_dir = root.join(dir);
        fs::create_dir_all(crate_dir.join("src")).unwrap();
        let manifest = format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.oxidize]\ntier = \"{tier}\"\nmath_contract = {math_contract}\n"
        );
        fs::write(crate_dir.join("Cargo.toml"), manifest).unwrap();
        fs::write(crate_dir.join("src/lib.rs"), "").unwrap();
    }

    fn write_ws(root: &Path, members: &[&str]) {
        let list: Vec<String> = members.iter().map(|m| format!("    \"{m}\",")).collect();
        fs::write(
            root.join("Cargo.toml"),
            format!("[workspace]\nmembers = [\n{}\n]\n", list.join("\n")),
        )
        .unwrap();
    }

    #[test]
    fn test_fails_when_math_contract_engine_or_domain_lacks_spec_or_readme_link() {
        let tmp = TempTestDir::new("spec_parity_missing");
        write_ws(
            &tmp,
            &[
                "crates/02_engines/engine_opt",
                "crates/03_domains/domain_actuarial",
            ],
        );
        write_math_crate(
            &tmp,
            "crates/02_engines/engine_opt",
            "engine_opt",
            "02_engines",
            true,
        );
        write_math_crate(
            &tmp,
            "crates/03_domains/domain_actuarial",
            "domain_actuarial",
            "03_domains",
            true,
        );

        let specs_dir = tmp.join("docs/math_specs");
        fs::create_dir_all(&specs_dir).unwrap();
        fs::write(specs_dir.join("domain_actuarial.md"), "# Spec\n").unwrap();
        fs::write(specs_dir.join("extra_spec.md"), "# Extra\n").unwrap();
        fs::write(specs_dir.join("README.md"), "# Specs\n").unwrap();

        let model = WorkspaceManifestModel::load(&tmp).unwrap();
        let violations = audit_math_spec_parity(&tmp, &model);
        assert_eq!(violations.len(), 4, "Got: {violations:?}");
        assert!(violations.iter().any(|v| {
            v.contains("Missing mathematical specification `docs/math_specs/engine_opt.md`")
        }));
        assert!(
            violations
                .iter()
                .any(|v| v.contains("omits index link `(engine_opt.md)`"))
        );
        assert!(
            violations
                .iter()
                .any(|v| v.contains("omits index link `(domain_actuarial.md)`"))
        );
        assert!(
            violations
                .iter()
                .any(|v| v.contains("omits index link `(extra_spec.md)`"))
        );
    }

    #[test]
    fn test_fails_when_pure01_math_contract_crate_lacks_spec_or_readme_link() {
        let tmp = TempTestDir::new("spec_parity_pure01_missing");
        write_ws(
            &tmp,
            &["crates/01_pure/pure_math", "crates/01_pure/math_commons"],
        );
        write_math_crate(
            &tmp,
            "crates/01_pure/pure_math",
            "pure_math",
            "01_pure",
            true,
        );
        write_math_crate(
            &tmp,
            "crates/01_pure/math_commons",
            "math_commons",
            "01_pure",
            true,
        );

        let specs_dir = tmp.join("docs/math_specs");
        fs::create_dir_all(&specs_dir).unwrap();
        fs::write(specs_dir.join("math_commons.md"), "# Math Commons\n").unwrap();
        fs::write(specs_dir.join("README.md"), "# Specs\n").unwrap();

        let model = WorkspaceManifestModel::load(&tmp).unwrap();
        let violations = audit_math_spec_parity(&tmp, &model);
        assert_eq!(violations.len(), 3, "Got: {violations:?}");
        assert!(violations.iter().any(|v| {
            v.contains("[SPEC_PARITY]")
                && v.contains("Missing mathematical specification `docs/math_specs/pure_math.md`")
        }));
        assert!(
            violations
                .iter()
                .any(|v| v.contains("omits index link `(pure_math.md)`"))
        );
        assert!(
            violations
                .iter()
                .any(|v| v.contains("omits index link `(math_commons.md)`"))
        );
    }

    #[test]
    fn test_live_workspace_math_spec_parity_passes() {
        let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model = WorkspaceManifestModel::load(&ws_root).unwrap();
        let violations = audit_math_spec_parity(&ws_root, &model);
        assert!(
            violations.is_empty(),
            "Live workspace must satisfy math spec parity, got:\n{}",
            violations.join("\n")
        );
    }
}
