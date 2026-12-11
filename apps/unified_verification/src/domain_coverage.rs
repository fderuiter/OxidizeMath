//! Fail-closed metadata-driven Tier 3 domain coverage gate for `scientific_verification`.
//!
//! Compares `WorkspaceManifestModel::domain_pkgs()` against `scientific_verification`
//! `[dependencies]` and emitted Tier 1 `SolverCertificate` crate names so no Tier 3 domain
//! crate can escape automated certification.

#[cfg(any(not(target_arch = "wasm32"), test))]
use crate::doc_audit::manifest_model::WorkspaceManifestModel;
#[cfg(any(all(not(target_arch = "wasm32"), feature = "scientific"), test))]
use std::collections::BTreeSet;
use std::path::Path;

/// Audits that every Tier 3 domain crate (`WorkspaceManifestModel::domain_pkgs()`) is linked
/// in `scientific_verification/Cargo.toml` without requiring live solver execution.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[must_use]
pub fn audit_domain_manifest_coverage(model: &WorkspaceManifestModel) -> Vec<String> {
    let domain_pkgs = model.domain_pkgs();
    if domain_pkgs.is_empty() {
        return vec![
            "[DOMAIN_COVERAGE] Fail-closed empty domain roster: zero `facade_role = \"domain\"` crates discovered.\n  Remediation: Declare `[package.metadata.oxidize]` with `facade_role = \"domain\"` on all Tier 3 domain crates."
                .to_string(),
        ];
    }
    let Some(sv_pkg) = model.packages_by_name.get("scientific_verification") else {
        return vec![
            "[DOMAIN_COVERAGE] Fail-closed manifest error: `scientific_verification` package not found in workspace.\n  Remediation: Ensure `crates/04_bindings/scientific_verification` is a workspace member."
                .to_string(),
        ];
    };

    let mut violations = Vec::new();
    for dom in domain_pkgs {
        if !sv_pkg.normal_deps.contains(&dom.name) {
            violations.push(format!(
                "[DOMAIN_COVERAGE] {}/Cargo.toml: Tier 3 domain crate `{}` is not linked under `[dependencies]`.\n  Remediation: Add `{} = {{ path = \"../../03_domains/{}\" }}` to `{}/Cargo.toml`.",
                sv_pkg.member_dir, dom.name, dom.name, dom.name, sv_pkg.member_dir
            ));
        }
    }
    violations
}

/// Audits that every Tier 3 domain crate (`WorkspaceManifestModel::domain_pkgs()`) is linked
/// in `scientific_verification/Cargo.toml` and emits at least one Tier 1 solver certificate.
#[cfg(any(all(not(target_arch = "wasm32"), feature = "scientific"), test))]
#[must_use]
pub fn audit_domain_coverage(
    model: &WorkspaceManifestModel,
    certified_crates: &BTreeSet<String>,
) -> Vec<String> {
    let mut violations = audit_domain_manifest_coverage(model);
    let domain_pkgs = model.domain_pkgs();
    if domain_pkgs.is_empty()
        || !model
            .packages_by_name
            .contains_key("scientific_verification")
    {
        return violations;
    }
    for dom in domain_pkgs {
        if !certified_crates.contains(&dom.name) {
            violations.push(format!(
                "[DOMAIN_COVERAGE] Tier 3 domain crate `{}` has zero Tier 1 solver certificates emitted by `scientific_verification::solvers::verify_all_solvers()`.\n  Remediation: Add at least one passing `SolverCertificate` with `crate_name == \"{}\"` under `crates/04_bindings/scientific_verification/src/solvers/`.",
                dom.name, dom.name
            ));
        }
    }
    violations
}

/// Evaluates static metadata-driven domain manifest coverage in `workspace_root`.
#[cfg(any(all(not(target_arch = "wasm32"), not(feature = "scientific")), test))]
#[must_use]
pub fn collect_domain_manifest_coverage_violations(workspace_root: &Path) -> Vec<String> {
    let model = match WorkspaceManifestModel::load(workspace_root) {
        Ok(m) => m,
        Err(err) => {
            return vec![format!(
                "[DOMAIN_COVERAGE] Fail-closed manifest load error in {}: {err}",
                workspace_root.display()
            )];
        }
    };
    audit_domain_manifest_coverage(&model)
}

/// Evaluates metadata-driven domain coverage in `workspace_root` using `certified_crates`.
#[cfg(any(all(not(target_arch = "wasm32"), feature = "scientific"), test))]
#[must_use]
pub fn collect_domain_coverage_violations(
    workspace_root: &Path,
    certified_crates: &BTreeSet<String>,
) -> Vec<String> {
    let model = match WorkspaceManifestModel::load(workspace_root) {
        Ok(m) => m,
        Err(err) => {
            return vec![format!(
                "[DOMAIN_COVERAGE] Fail-closed manifest load error in {}: {err}",
                workspace_root.display()
            )];
        }
    };
    audit_domain_coverage(&model, certified_crates)
}

#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
fn live_certified_crate_names() -> Result<BTreeSet<String>, String> {
    let certs = scientific_verification::solvers::verify_all_solvers()?;
    Ok(certs
        .into_iter()
        .map(|c| c.crate_name.to_string())
        .collect())
}

/// Runs the fail-closed domain coverage gate against `workspace_root`.
///
/// With `--features scientific`, verifies both manifest linkage and live Tier 1 solver
/// certificates. In static-only builds, runs the static manifest linkage check.
pub fn check_domain_coverage_in_dir(workspace_root: &Path) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = workspace_root;
        true
    }
    #[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
    {
        let certified = match live_certified_crate_names() {
            Ok(set) => set,
            Err(err) => {
                eprintln!("[!] [DOMAIN_COVERAGE] Tier 1 solver certification failed: {err}");
                return false;
            }
        };
        let violations = collect_domain_coverage_violations(workspace_root, &certified);
        if violations.is_empty() {
            println!(
                "[+] Verified all Tier 3 domain crates are linked in `scientific_verification` and covered by Tier 1 solver certificates."
            );
            return true;
        }
        for v in &violations {
            eprintln!("[!] {v}");
        }
        false
    }
    #[cfg(all(not(target_arch = "wasm32"), not(feature = "scientific")))]
    {
        let violations = collect_domain_manifest_coverage_violations(workspace_root);
        if violations.is_empty() {
            println!(
                "[+] Verified all Tier 3 domain crates are linked in `scientific_verification/Cargo.toml` (static manifest check)."
            );
            return true;
        }
        for v in &violations {
            eprintln!("[!] {v}");
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::test_utils::TempTestDir;
    use std::fs;

    fn write_pkg(root: &Path, dir: &str, name: &str, tier: &str, role: &str, deps: &str) {
        let crate_dir = root.join(dir);
        fs::create_dir_all(crate_dir.join("src")).unwrap();
        let manifest = format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.oxidize]\ntier = \"{tier}\"\nfacade_role = \"{role}\"\n\n[dependencies]\n{deps}\n"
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
    fn test_fails_when_domain_crate_omitted_from_scientific_verification_or_uncertified() {
        let tmp = TempTestDir::new("domain_coverage_missing");
        write_ws(
            &tmp,
            &[
                "crates/03_domains/domain_alpha",
                "crates/03_domains/domain_beta",
                "crates/04_bindings/scientific_verification",
            ],
        );
        write_pkg(
            &tmp,
            "crates/03_domains/domain_alpha",
            "domain_alpha",
            "03_domains",
            "domain",
            "",
        );
        write_pkg(
            &tmp,
            "crates/03_domains/domain_beta",
            "domain_beta",
            "03_domains",
            "domain",
            "",
        );
        write_pkg(
            &tmp,
            "crates/04_bindings/scientific_verification",
            "scientific_verification",
            "04_bindings",
            "none",
            "domain_alpha = { path = \"../../03_domains/domain_alpha\" }",
        );

        let certified = BTreeSet::from(["domain_alpha".to_string()]);
        let violations = collect_domain_coverage_violations(&tmp, &certified);
        assert_eq!(violations.len(), 2, "Got: {violations:?}");
        assert!(
            violations
                .iter()
                .any(|v| v.contains("domain_beta") && v.contains("not linked"))
        );
        assert!(
            violations
                .iter()
                .any(|v| v.contains("domain_beta") && v.contains("zero Tier 1 solver certificates"))
        );
    }

    #[test]
    fn test_fails_when_domain_crate_linked_but_has_zero_certificates() {
        let tmp = TempTestDir::new("domain_coverage_zero_certs");
        write_ws(
            &tmp,
            &[
                "crates/03_domains/domain_alpha",
                "crates/04_bindings/scientific_verification",
            ],
        );
        write_pkg(
            &tmp,
            "crates/03_domains/domain_alpha",
            "domain_alpha",
            "03_domains",
            "domain",
            "",
        );
        write_pkg(
            &tmp,
            "crates/04_bindings/scientific_verification",
            "scientific_verification",
            "04_bindings",
            "none",
            "domain_alpha = { path = \"../../03_domains/domain_alpha\" }",
        );

        let certified = BTreeSet::new();
        let violations = collect_domain_coverage_violations(&tmp, &certified);
        assert_eq!(violations.len(), 1, "Got: {violations:?}");
        assert!(violations[0].contains("domain_alpha"));
        assert!(violations[0].contains("zero Tier 1 solver certificates"));
    }

    #[test]
    fn test_static_workspace_domain_manifest_coverage_passes() {
        let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let violations = collect_domain_manifest_coverage_violations(&ws_root);
        assert!(
            violations.is_empty(),
            "Live workspace must link all Tier 3 domain crates in scientific_verification/Cargo.toml, got:\n{}",
            violations.join("\n")
        );
    }

    #[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
    #[test]
    fn test_live_workspace_domain_coverage_passes() {
        let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let certified = live_certified_crate_names().expect("verify_all_solvers must pass");
        let violations = collect_domain_coverage_violations(&ws_root, &certified);
        assert!(
            violations.is_empty(),
            "Live workspace must have 100% Tier 3 domain coverage, got:\n{}",
            violations.join("\n")
        );
    }
}
