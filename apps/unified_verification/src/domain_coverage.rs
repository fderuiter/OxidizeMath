//! Fail-closed metadata-driven Tier 3 domain coverage gate for `scientific_verification`.
//!
//! Compares `WorkspaceManifestModel::tier3_domain_pkgs()` against `facade_role = "domain"`,
//! `scientific_verification` `[dependencies]`, and emitted Tier 1 `SolverCertificate` crate names
//! so no Tier 3 domain crate can escape automated certification.

#[cfg(any(all(not(target_arch = "wasm32"), feature = "scientific"), test))]
mod pyramid_ratchet;
#[cfg(test)]
mod pyramid_ratchet_tests;

#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
pub use pyramid_ratchet::check_pyramid_coverage_in_dir;

#[cfg(any(not(target_arch = "wasm32"), test))]
use crate::doc_audit::manifest_model::WorkspaceManifestModel;
#[cfg(any(not(target_arch = "wasm32"), test))]
use oxidize_traceability::workspace::FacadeRole;
#[cfg(any(all(not(target_arch = "wasm32"), feature = "scientific"), test))]
use std::collections::BTreeSet;
use std::path::Path;

/// Audits that every Tier 3 domain crate (`WorkspaceManifestModel::tier3_domain_pkgs()`)
/// declares `facade_role = "domain"` and is linked in `scientific_verification/Cargo.toml`
/// without requiring live solver execution.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[must_use]
pub fn audit_domain_manifest_coverage(model: &WorkspaceManifestModel) -> Vec<String> {
    let domain_pkgs = model.tier3_domain_pkgs();
    if domain_pkgs.is_empty() {
        return vec![
            "[DOMAIN_COVERAGE] Fail-closed empty domain roster: zero Tier 3 domain crates discovered under `crates/03_domains/` or with `tier = \"03_domains\"` / `facade_role = \"domain\"`.\n  Remediation: Place Tier 3 domain crates under `crates/03_domains/` and declare `[package.metadata.oxidize]` with `tier = \"03_domains\"` and `facade_role = \"domain\"`."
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
        if dom.metadata.facade_role != FacadeRole::Domain {
            violations.push(format!(
                "[DOMAIN_COVERAGE] {}/Cargo.toml: Tier 3 domain crate `{}` omits `facade_role = \"domain\"` under `[package.metadata.oxidize]`.\n  Remediation: Declare `facade_role = \"domain\"` under `[package.metadata.oxidize]` in `{}/Cargo.toml`.",
                dom.member_dir, dom.name, dom.member_dir
            ));
        }
        if !sv_pkg.normal_deps.contains(&dom.name) {
            violations.push(format!(
                "[DOMAIN_COVERAGE] {}/Cargo.toml: Tier 3 domain crate `{}` is not linked under `[dependencies]`.\n  Remediation: Add `{} = {{ path = \"../../03_domains/{}\" }}` to `{}/Cargo.toml`.",
                sv_pkg.member_dir, dom.name, dom.name, dom.name, sv_pkg.member_dir
            ));
        }
    }
    violations
}

/// Audits that every Tier 3 domain crate (`WorkspaceManifestModel::tier3_domain_pkgs()`)
/// declares `facade_role = "domain"`, is linked in `scientific_verification/Cargo.toml`, and
/// emits at least one Tier 1 solver certificate.
#[cfg(any(all(not(target_arch = "wasm32"), feature = "scientific"), test))]
#[must_use]
pub fn audit_domain_coverage(
    model: &WorkspaceManifestModel,
    certified_crates: &BTreeSet<String>,
) -> Vec<String> {
    let mut violations = audit_domain_manifest_coverage(model);
    let domain_pkgs = model.tier3_domain_pkgs();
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
    fn test_fails_when_tier3_domain_crate_omits_facade_role_domain() {
        let tmp = TempTestDir::new("domain_coverage_untagged_tier3");
        write_ws(
            &tmp,
            &[
                "crates/03_domains/domain_alpha",
                "crates/03_domains/domain_untagged",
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
        let untagged_dir = tmp.join("crates/03_domains/domain_untagged");
        fs::create_dir_all(untagged_dir.join("src")).unwrap();
        fs::write(
            untagged_dir.join("Cargo.toml"),
            "[package]\nname = \"domain_untagged\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[package.metadata.oxidize]\ntier = \"03_domains\"\n",
        )
        .unwrap();
        fs::write(untagged_dir.join("src/lib.rs"), "").unwrap();
        write_pkg(
            &tmp,
            "crates/04_bindings/scientific_verification",
            "scientific_verification",
            "04_bindings",
            "none",
            "domain_alpha = { path = \"../../03_domains/domain_alpha\" }",
        );

        let static_violations = collect_domain_manifest_coverage_violations(&tmp);
        assert_eq!(static_violations.len(), 2, "Got: {static_violations:?}");
        assert!(
            static_violations
                .iter()
                .any(|v| v.contains("[DOMAIN_COVERAGE]")
                    && v.contains("domain_untagged")
                    && v.contains("omits `facade_role = \"domain\"`"))
        );
        assert!(
            static_violations
                .iter()
                .any(|v| v.contains("domain_untagged") && v.contains("not linked"))
        );

        let certified = BTreeSet::from(["domain_alpha".to_string()]);
        let live_violations = collect_domain_coverage_violations(&tmp, &certified);
        assert_eq!(live_violations.len(), 3, "Got: {live_violations:?}");
        assert!(live_violations.iter().any(
            |v| v.contains("domain_untagged") && v.contains("zero Tier 1 solver certificates")
        ));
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
