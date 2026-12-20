//! External dependency and transitive feature policy checks for the five-tier DAG gate.

use crate::doc_audit::manifest_model::{PackageManifest, WorkspaceManifestModel};
use oxidize_traceability::workspace::TierKind;

const DESIGNATED_NALGEBRA_WRAPPERS: &[&str] = &["engine_linalg"];

const LEGACY_NALGEBRA_ALLOWLIST: &[&str] = &[
    "pure_math",
    "engine_diffeq",
    "oxidizemath",
    "markdown_tests",
];

const FORBIDDEN_EXTERNAL_DEPS: &[(&str, &str)] = &[
    (
        "nalgebra",
        "Use Tier 0/2 `engine_linalg` native types (`DenseMatrix`, `DenseVector`, `Vec2`/`Vec3`/`Vec4`, `Point2`/`Point3`, `Mat2`/`Mat3`/`Mat4`, `Quat`) or `engine_linalg::nalgebra` instead of depending directly on `nalgebra`.",
    ),
    (
        "rustfft",
        "Route FFT operations through `engine_spectral` instead of depending directly on `rustfft`.",
    ),
    (
        "statrs",
        "Use `pure_math` (`special_functions::gamma_beta`, `statistics::distributions`) or Tier 2 `engine_prob` instead of depending directly on `statrs`.",
    ),
    (
        "rand_distr",
        "Use `math_commons::math_kernel::types` (`sample_standard_normal`, `sample_categorical_index`) or Tier 2 `engine_prob` instead of depending directly on `rand_distr`.",
    ),
    (
        "petgraph",
        "Use Tier 2 `engine_graph` (`CsrStructureView`, `CsrView`, `CsrGraph`, and zero-allocation CSR solvers) or `pure_math::graph_theory` instead of depending directly on `petgraph`.",
    ),
];

const FORBIDDEN_DOMAIN_AND_APP_DEPS: &[(&str, &str)] = &[
    (
        "rand",
        "Use `math_rng` (`OxidizeRng`, `RngCore`, `sample_closed_open`, `sample_symmetric_open`, `sample_bounded_usize`) or `oxidize_core::rng` instead of depending directly on `rand`.",
    ),
    (
        "num-complex",
        "Use `math_scalars::Complex`/`Complex32`/`Complex64` (or `math_commons` re-exports) instead of depending directly on `num-complex`.",
    ),
];

fn audit_domain_and_app_transitive_nalgebra_features(
    pkg: &PackageManifest,
    tier_label: &str,
    violations: &mut Vec<String>,
) {
    for (section, dep_features) in [
        ("dependencies", &pkg.normal_dep_features),
        ("build-dependencies", &pkg.build_dep_features),
        ("dev-dependencies", &pkg.dev_dep_features),
    ] {
        for (dep_name, feats) in dep_features {
            if feats.contains("nalgebra") {
                violations.push(format!(
                    "[DAG] {}/Cargo.toml ([{section}]): `{}` (tier `{tier_label}`) must not enable transitive `nalgebra` feature on dependency `{dep_name}`.\n  Remediation: Remove `\"nalgebra\"` from `{dep_name}` features and use native `math_scalars`/`engine_linalg` types instead.",
                    pkg.member_dir, pkg.name
                ));
            }
        }
    }
    for (feat_name, entries) in &pkg.features {
        for entry in entries {
            if let Some((dep_part, feat_part)) = entry.split_once('/')
                && feat_part == "nalgebra"
            {
                violations.push(format!(
                    "[DAG] {}/Cargo.toml ([features].{feat_name}): `{}` (tier `{tier_label}`) must not enable transitive `nalgebra` feature via `{dep_part}/nalgebra`.\n  Remediation: Remove `{entry}` from `[features].{feat_name}` and use native `math_scalars`/`engine_linalg` types instead.",
                    pkg.member_dir, pkg.name
                ));
            }
        }
    }
}

pub(crate) fn audit_external_dependency_policy(
    model: &WorkspaceManifestModel,
    violations: &mut Vec<String>,
) {
    for pkg in model.packages_by_name.values() {
        let Some(tier) = pkg.metadata.tier else {
            continue;
        };
        let tier_label = match tier {
            TierKind::Foundation00 => "00_foundation",
            TierKind::Pure01 => "01_pure",
            TierKind::Engines02 => "02_engines",
            TierKind::Domains03 => "03_domains",
            TierKind::Bindings04 => "04_bindings",
            TierKind::Apps => "apps",
            TierKind::Vendored => continue,
        };
        let is_domain_or_app = matches!(tier, TierKind::Domains03 | TierKind::Apps);
        for (section, deps) in [
            ("dependencies", &pkg.normal_deps),
            ("build-dependencies", &pkg.build_deps),
            ("dev-dependencies", &pkg.dev_deps),
        ] {
            for &(banned, remediation) in FORBIDDEN_EXTERNAL_DEPS {
                let is_nalgebra_allowed = banned == "nalgebra"
                    && (DESIGNATED_NALGEBRA_WRAPPERS.contains(&pkg.name.as_str())
                        || LEGACY_NALGEBRA_ALLOWLIST.contains(&pkg.name.as_str()));
                if is_nalgebra_allowed {
                    continue;
                }
                if deps.iter().any(|d| d == banned) {
                    violations.push(format!(
                        "[DAG] {}/Cargo.toml ([{section}]): `{}` (tier `{tier_label}`) must not depend directly on `{banned}`.\n  Remediation: {remediation}",
                        pkg.member_dir, pkg.name
                    ));
                }
            }
            if is_domain_or_app {
                for &(banned, remediation) in FORBIDDEN_DOMAIN_AND_APP_DEPS {
                    if deps.iter().any(|d| d == banned) {
                        violations.push(format!(
                            "[DAG] {}/Cargo.toml ([{section}]): `{}` (tier `{tier_label}`) must not depend directly on `{banned}`.\n  Remediation: {remediation}",
                            pkg.member_dir, pkg.name
                        ));
                    }
                }
            }
        }
        if is_domain_or_app {
            audit_domain_and_app_transitive_nalgebra_features(pkg, tier_label, violations);
        }
    }
}
