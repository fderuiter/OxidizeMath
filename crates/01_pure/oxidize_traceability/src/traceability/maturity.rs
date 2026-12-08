//! Explicit maturity tier registry parsed from `traceability.toml` for host and WebAssembly builds.

use scientific_metadata::theory::MaturityTier;
use std::collections::BTreeMap;
use std::path::Path;

#[cfg(target_arch = "wasm32")]
const EMBEDDED_TRACEABILITY_TOML: &str =
    include_str!(concat!(env!("OUT_DIR"), "/traceability.toml"));
#[cfg(target_arch = "wasm32")]
const EMBEDDED_CRATE_MATURITIES_TOML: &str =
    include_str!(concat!(env!("OUT_DIR"), "/crate_maturities.toml"));
const SKIP_PATH_SEGMENTS: &[&str] = &[
    "crates",
    "apps",
    "00_foundation",
    "01_pure",
    "02_engines",
    "03_domains",
    "04_bindings",
    "src",
    "tests",
    "tabs",
    "applied",
    "physics",
];

/// Parsed representation of `[semver_lock]`, `[links]`, `[modules]`, and crate maturity tiers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaturityRegistry {
    /// Workspace SemVer version recorded when `[modules]` / `[crates]` `Certified` signatures were locked.
    pub certified_baseline_version: Option<String>,
    /// Explicit crate-level maturity tiers from `[crates]`.
    pub crates: BTreeMap<String, MaturityTier>,
    /// Explicit module-level maturity tiers from `[modules]`.
    pub modules: BTreeMap<String, MaturityTier>,
    /// Registered module-to-paper links from `[links]`.
    pub links: BTreeMap<String, String>,
    /// Diagnostic messages for malformed tier strings in `[crates]` or `[modules]`.
    pub invalid_entries: Vec<String>,
    /// Mapping from Cargo package name to `[package.metadata.oxidize].facade_module`.
    crate_facade_modules: BTreeMap<String, String>,
}

fn clean_key(raw: &str) -> &str {
    workspace_manifest::unquote_str_slice(raw).unwrap_or_else(|| raw.trim())
}

#[cfg(not(target_arch = "wasm32"))]
fn maturity_level_to_tier(level: workspace_manifest::MaturityLevel) -> MaturityTier {
    match level {
        workspace_manifest::MaturityLevel::Experimental => MaturityTier::Experimental,
        workspace_manifest::MaturityLevel::Validated => MaturityTier::Validated,
        workspace_manifest::MaturityLevel::Certified => MaturityTier::Certified,
    }
}

impl MaturityRegistry {
    fn insert_toml_entry(&mut self, section: &str, line_num: usize, key: String, val: &str) {
        match section {
            "links" => {
                self.links.insert(key, val.to_string());
            }
            "semver_lock" if key == "certified_baseline_version" => {
                self.certified_baseline_version = Some(val.to_string());
            }
            "crates" | "modules" => match MaturityTier::parse_label(val) {
                Some(tier) => {
                    let target = if section == "crates" {
                        &mut self.crates
                    } else {
                        &mut self.modules
                    };
                    target.insert(key, tier);
                }
                None => self.invalid_entries.push(format!(
                    "line {line_num}: invalid `[{section}].{key} = \"{val}\"` (expected Experimental, Validated, or Certified)",
                )),
            },
            "facade_modules" => {
                self.crate_facade_modules.insert(key, val.to_string());
            }
            _ => {}
        }
    }

    /// Parses `traceability.toml` text into a [`MaturityRegistry`] without requiring `toml` on `wasm32`.
    pub fn parse_toml_str(content: &str) -> Self {
        let mut reg = Self::default();
        let mut section = "";
        for (idx, raw_line) in content.lines().enumerate() {
            let line = workspace_manifest::strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = &line[1..line.len() - 1];
                continue;
            }
            let Some((raw_k, raw_v)) = line.split_once('=') else {
                continue;
            };
            let key = clean_key(raw_k).to_string();
            let Some(val) = workspace_manifest::unquote_str_slice(raw_v) else {
                if matches!(section, "crates" | "modules") {
                    reg.invalid_entries.push(format!(
                        "line {}: `[{}].{}` must be a quoted tier string",
                        idx + 1,
                        section,
                        key
                    ));
                }
                continue;
            };
            reg.insert_toml_entry(section, idx + 1, key, val);
        }
        reg
    }

    /// Populates crate-level maturity tiers from `[package.metadata.oxidize].maturity` across `workspace_root`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn populate_crates_from_workspace(&mut self, workspace_root: &Path) {
        if let Ok(packages) = workspace_manifest::discover_workspace_packages_std(workspace_root) {
            for pkg in packages {
                if let Some(level) = pkg.metadata.maturity {
                    self.crates
                        .entry(pkg.package_name.clone())
                        .or_insert_with(|| maturity_level_to_tier(level));
                }
                if let Some(facade_module) = pkg.metadata.facade_module {
                    self.crate_facade_modules
                        .entry(pkg.package_name)
                        .or_insert(facade_module);
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_from_disk(workspace_root: Option<&Path>) -> Self {
        if let Some(root) = workspace_root {
            let candidate = root.join("traceability.toml");
            if let Ok(text) = std::fs::read_to_string(candidate) {
                let mut reg = Self::parse_toml_str(&text);
                reg.populate_crates_from_workspace(root);
                return reg;
            }
        }
        if let Ok(text) = std::fs::read_to_string("traceability.toml") {
            let mut reg = Self::parse_toml_str(&text);
            reg.populate_crates_from_workspace(Path::new("."));
            return reg;
        }
        if let Some(root) = crate::workspace::find_workspace_root()
            && let Ok(text) = std::fs::read_to_string(root.join("traceability.toml"))
        {
            let mut reg = Self::parse_toml_str(&text);
            reg.populate_crates_from_workspace(&root);
            return reg;
        }
        Self::default()
    }

    /// Returns the workspace [`MaturityRegistry`], embedded at compile time on `wasm32`
    /// and cached from disk on native targets (falling back to an empty registry outside the workspace).
    pub fn embedded() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            let mut reg = Self::parse_toml_str(EMBEDDED_TRACEABILITY_TOML);
            let staged_crates = Self::parse_toml_str(EMBEDDED_CRATE_MATURITIES_TOML);
            for (crate_name, tier) in staged_crates.crates {
                reg.crates.entry(crate_name).or_insert(tier);
            }
            for (crate_name, facade_mod) in staged_crates.crate_facade_modules {
                reg.crate_facade_modules
                    .entry(crate_name)
                    .or_insert(facade_mod);
            }
            reg
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            static CACHED_HOST_REGISTRY: std::sync::OnceLock<MaturityRegistry> =
                std::sync::OnceLock::new();
            CACHED_HOST_REGISTRY
                .get_or_init(|| Self::load_from_disk(None))
                .clone()
        }
    }

    /// Loads `traceability.toml` and crate metadata from `workspace_root` on native targets, or falls back to embedded TOML on `wasm32`.
    pub fn load_or_embedded(workspace_root: Option<&Path>) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::load_from_disk(workspace_root)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = workspace_root;
            Self::embedded()
        }
    }

    /// Looks up the explicit [`MaturityTier`] for `crate_name`.
    pub fn crate_tier(&self, crate_name: &str) -> Option<MaturityTier> {
        self.crates.get(crate_name).copied()
    }

    /// Looks up the explicit [`MaturityTier`] for `module_name`.
    pub fn module_tier(&self, module_name: &str) -> Option<MaturityTier> {
        self.modules.get(module_name).copied()
    }

    /// Returns the crate name owning a normalized repository-relative or package-keyed path, if any.
    pub fn crate_for_repo_path(rel_path: &str) -> Option<&str> {
        let norm = rel_path.trim_start_matches("./");
        if let Some((pkg, _)) = norm.split_once(':')
            && !pkg.is_empty()
            && !pkg.contains('/')
        {
            return Some(pkg);
        }
        if let Some(rest) = norm.strip_prefix("crates/") {
            let mut parts = rest.split('/').filter(|s| !s.is_empty());
            let first = parts.next()?;
            if matches!(
                first,
                "00_foundation" | "01_pure" | "02_engines" | "03_domains" | "04_bindings"
            ) {
                return parts.next();
            }
            return Some(first);
        }
        if let Some(rest) = norm.strip_prefix("apps/") {
            return rest.split('/').find(|s| !s.is_empty());
        }
        if let Some((first, _)) = norm.split_once('/')
            && matches!(first, "math_explorer" | "oxidizemath" | "math_explorer_gui")
        {
            return Some(first);
        }
        None
    }

    /// Resolves path-owned module keys in `[modules]` for `rel_path`, ordered from most specific to broadest.
    pub fn path_owned_modules(&self, rel_path: &str) -> Vec<String> {
        let norm = crate::path_utils::normalize_path(rel_path);
        let trimmed = norm.trim_start_matches("./");
        let (_, body_after_pkg) = trimmed
            .split_once(':')
            .filter(|(p, _)| !p.contains('/'))
            .unwrap_or(("", trimmed));
        let mut out = Vec::new();
        let segments: Vec<&str> = body_after_pkg.split('/').collect();
        let stem = segments
            .last()
            .and_then(|f| f.strip_suffix(".rs"))
            .unwrap_or_default();

        if stem == "cera" && self.modules.contains_key("cera_framework") {
            out.push("cera_framework".to_string());
        }
        for seg in segments.iter().rev().skip(1) {
            if SKIP_PATH_SEGMENTS.contains(seg) {
                continue;
            }
            if self.modules.contains_key(*seg) && !out.iter().any(|m| m == seg) {
                out.push((*seg).to_string());
            }
        }
        if body_after_pkg.contains("/tests/") || body_after_pkg.starts_with("tests/") {
            self.append_test_stem_modules(trimmed, stem, &mut out);
        }
        if let Some(crate_name) = Self::crate_for_repo_path(trimmed)
            && let Some(m) = self.crate_owned_module(crate_name)
            && !out.iter().any(|x| x == m)
        {
            out.push(m.to_string());
        }
        if out.is_empty() {
            self.append_gui_tab_module(trimmed, &mut out);
        }
        out
    }

    fn crate_owned_module<'a>(&'a self, crate_name: &'a str) -> Option<&'a str> {
        if let Some(facade_mod) = self.crate_facade_modules.get(crate_name)
            && self.modules.contains_key(facade_mod.as_str())
        {
            return Some(facade_mod.as_str());
        }
        if let Some(stripped) = crate_name.strip_prefix("domain_")
            && self.modules.contains_key(stripped)
        {
            return Some(stripped);
        }
        if self.modules.contains_key(crate_name) {
            return Some(crate_name);
        }
        None
    }

    fn append_gui_tab_module(&self, trimmed: &str, out: &mut Vec<String>) {
        let gui_tabs_rest = trimmed
            .strip_prefix("math_explorer_gui/src/tabs/")
            .or_else(|| trimmed.strip_prefix("apps/math_explorer_gui/src/tabs/"))
            .or_else(|| trimmed.strip_prefix("math_explorer_gui:src/tabs/"));
        if let Some(rest) = gui_tabs_rest
            && let Some(tab_domain) = rest.split('/').next()
        {
            let gui_mod = match tab_domain {
                "analysis" | "geometry_topology" | "number_theory" => Some("pure_math"),
                "morphogenesis" | "neuroscience" => Some("biology"),
                "optics" | "optics_waves" => Some("optics"),
                "algorithmic_information" => Some("algorithmic_information_rust"),
                _ => None,
            };
            if let Some(m) = gui_mod
                && self.modules.contains_key(m)
            {
                out.push(m.to_string());
            }
        }
    }

    fn append_test_stem_modules(&self, norm_path: &str, stem: &str, out: &mut Vec<String>) {
        let alias = match stem {
            "verified_clinical_alloc" => Some("clinical_trials"),
            "bench_lbm_custom" => Some("fluid_dynamics"),
            "test_sandpile" => Some("stat_mech"),
            "test_optical_motion" | "test_radar_gating" => Some("medical"),
            "test_music_safety" => Some("radar"),
            "test_hydrogenic_3d" => Some("quantum"),
            _ => None,
        };
        if let Some(mapped) = alias
            && self.modules.contains_key(mapped)
            && !out.iter().any(|m| m == mapped)
        {
            out.push(mapped.to_string());
        }
        for mod_key in self.modules.keys() {
            if mod_key.ends_with("_mod") {
                continue;
            }
            let exact_or_affix = stem == mod_key
                || stem.starts_with(&format!("{mod_key}_"))
                || stem.ends_with(&format!("_{mod_key}"))
                || stem.contains(&format!("_{mod_key}_"));
            if exact_or_affix && !out.iter().any(|m| m == mod_key) {
                out.push(mod_key.clone());
            }
        }
        let _ = norm_path;
    }

    /// Resolves the governing [`MaturityTier`] for a repository-relative Rust file path.
    pub fn tier_for_repo_path(&self, rel_path: &str) -> MaturityTier {
        if let Some(first_mod) = self.path_owned_modules(rel_path).first()
            && let Some(tier) = self.module_tier(first_mod)
        {
            return tier;
        }
        if let Some(crate_name) = Self::crate_for_repo_path(rel_path)
            && let Some(tier) = self.crate_tier(crate_name)
        {
            return tier;
        }
        MaturityTier::Experimental
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_synthetic_domain_crate_owned_module_from_metadata_without_hardcoding() {
        let reg = MaturityRegistry::parse_toml_str(
            "[modules]\ngeology = \"Validated\"\n\n[facade_modules]\ndomain_geology = \"geology\"\n",
        );
        assert_eq!(reg.crate_owned_module("domain_geology"), Some("geology"));
        assert_eq!(
            reg.path_owned_modules("crates/03_domains/domain_geology/src/lib.rs"),
            vec!["geology".to_string()]
        );

        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut reg = reg;
            let dir = std::env::temp_dir().join(format!(
                "oxidize_traceability_maturity_meta_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let crate_dir = dir.join("crates/03_domains/domain_acoustics");
            std::fs::create_dir_all(crate_dir.join("src")).unwrap();
            std::fs::write(
                dir.join("Cargo.toml"),
                "[workspace]\nmembers = [\"crates/03_domains/domain_acoustics\"]\n",
            )
            .unwrap();
            std::fs::write(
                crate_dir.join("Cargo.toml"),
                "[package]\nname = \"domain_acoustics\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\nmaturity = \"Validated\"\nfacade_role = \"domain\"\nfacade_module = \"acoustics\"\n",
            )
            .unwrap();
            std::fs::write(crate_dir.join("src/lib.rs"), "").unwrap();

            reg.modules
                .insert("acoustics".to_string(), MaturityTier::Validated);
            reg.populate_crates_from_workspace(&dir);
            let _ = std::fs::remove_dir_all(&dir);

            assert_eq!(
                reg.crate_tier("domain_acoustics"),
                Some(MaturityTier::Validated)
            );
            assert_eq!(
                reg.crate_owned_module("domain_acoustics"),
                Some("acoustics")
            );
        }
    }
}
