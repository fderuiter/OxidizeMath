use serde::Deserialize;

fn default_min_native_execution_coverage_pct() -> f64 {
    50.0
}

fn default_min_verified_density() -> f64 {
    0.40
}

/// Configuration for `verify-suite` and `check-certificate` loaded from `[verify_suite]`.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct VerifySuiteConfig {
    /// Ratcheted minimum native execution line coverage percentage (default `50.0`).
    #[serde(default = "default_min_native_execution_coverage_pct")]
    pub min_native_execution_coverage_pct: f64,
    /// Ratcheted minimum `wasm32` path coverage percentage (default `0.0`).
    #[serde(default)]
    pub min_wasm_path_coverage_pct: f64,
    /// Ratcheted minimum workspace-wide total assertion density (default `0.0`).
    #[serde(default)]
    pub min_total_assertion_density: f64,
    /// Minimum required combined assertion density across verified functions (default `0.40`).
    #[serde(default = "default_min_verified_density")]
    pub min_verified_assertion_density: f64,
    /// Ratcheted minimum production assertion density across all non-test functions.
    #[serde(default)]
    pub min_total_production_density: f64,
    /// Ratcheted minimum production assertion density across `#[verified]` non-test functions.
    #[serde(default)]
    pub min_verified_production_density: f64,
    /// Ratcheted minimum assertion density across dedicated test functions (default `0.0`).
    #[serde(default)]
    pub min_test_assertion_density: f64,
    /// Non-domain workspace crates permitted to omit `theory_verification!` / `stochastic_signature_verification!`.
    #[serde(default)]
    pub unverified_modules: Vec<String>,
    /// Authorized opt-out attributes (`path` + `reason`) permitted without failing `verify-suite`.
    #[serde(default)]
    pub opt_outs: Vec<OptOutAllowEntry>,
}

impl Default for VerifySuiteConfig {
    fn default() -> Self {
        Self {
            min_native_execution_coverage_pct: default_min_native_execution_coverage_pct(),
            min_wasm_path_coverage_pct: 0.0,
            min_total_assertion_density: 0.0,
            min_verified_assertion_density: default_min_verified_density(),
            min_total_production_density: 0.0,
            min_verified_production_density: 0.0,
            min_test_assertion_density: 0.0,
            unverified_modules: Vec::new(),
            opt_outs: Vec::new(),
        }
    }
}

impl VerifySuiteConfig {
    /// Returns `true` when `member` is exempt from requiring `theory_verification!`
    /// (via explicit test override in `unverified_modules`, or `[package.metadata.oxidize].theory_verified = false`).
    pub fn is_unverified_module_allowed(&self, member: &str) -> bool {
        let norm_member = member.replace('\\', "/");
        let clean_member = norm_member.trim_start_matches("./").trim_end_matches('/');
        if self.unverified_modules.iter().any(|allowed| {
            let norm_allowed = allowed.replace('\\', "/");
            let clean_allowed = norm_allowed.trim_start_matches("./").trim_end_matches('/');
            if clean_allowed == clean_member
                || (!clean_allowed.contains('/')
                    && clean_member.ends_with(&format!("/{clean_allowed}")))
            {
                return true;
            }
            super::expand_package_pattern(clean_allowed)
                .is_some_and(|exp| exp.trim_end_matches('/') == clean_member)
        }) {
            return true;
        }
        if !self.unverified_modules.is_empty() {
            return false;
        }
        let ws_root = crate::manifest_cache::workspace_root_dir();
        if let Ok(packages) = workspace_manifest::discover_workspace_packages_std(&ws_root)
            && let Some(pkg) = packages.iter().find(|p| {
                p.member_path == clean_member
                    || p.package_name == clean_member
                    || clean_member.ends_with(&format!("/{}", p.package_name))
            })
        {
            return !pkg.is_theory_verified();
        }
        false
    }

    /// Returns `true` when `(file, reason)` matches an authorized `[[verify_suite.opt_outs]]` rule.
    pub fn is_opt_out_allowed(&self, file: &str, reason: &str) -> bool {
        let norm_file = file.replace('\\', "/");
        let clean_file = norm_file.trim_start_matches("./");
        self.opt_outs.iter().any(|entry| {
            if entry.reason != reason {
                return false;
            }
            let norm_pat = entry.path.replace('\\', "/");
            let clean_pat = norm_pat.trim_start_matches("./");
            if clean_pat.is_empty() {
                return false;
            }
            let is_dir_prefix = clean_pat.ends_with('/') || clean_pat.ends_with(':');
            if let Some(exp) = super::expand_package_pattern(clean_pat) {
                if is_dir_prefix {
                    let prefix = format!("{}/", exp.trim_end_matches('/'));
                    if clean_file.starts_with(&prefix) {
                        return true;
                    }
                } else if clean_file == exp {
                    return true;
                }
            }
            if let Some((pkg, rel)) = clean_pat.split_once(':') {
                let suffix = format!("{}/{}", pkg.trim(), rel.trim_start_matches('/'));
                return if is_dir_prefix {
                    clean_file.contains(&format!("/{suffix}")) || clean_file.starts_with(&suffix)
                } else {
                    clean_file == suffix || clean_file.ends_with(&format!("/{suffix}"))
                };
            }
            if is_dir_prefix {
                clean_file.starts_with(clean_pat)
            } else {
                clean_file == clean_pat
            }
        })
    }
}

/// Authorized opt-out rule matching an exact file path or directory prefix and opt-out reason.
#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OptOutAllowEntry {
    /// Exact workspace-relative file path or directory prefix ending in `/`.
    pub path: String,
    /// Exact `opt_out` reason string permitted at `path`.
    pub reason: String,
}
