mod analysis;
#[cfg(feature = "ast-analysis")]
mod cache;
pub mod certificate_crypto;
#[cfg(feature = "ast-analysis")]
mod debt_floors;
#[cfg(all(feature = "ast-analysis", not(target_arch = "wasm32")))]
mod disk_cache;
pub mod ed25519;
mod manifest;
pub mod maturity;
#[cfg(feature = "ast-analysis")]
mod module_tree;
pub mod proof_digest;
#[cfg(feature = "ast-analysis")]
pub mod qualification;
#[cfg(feature = "ast-analysis")]
mod runner;
mod sha512;
#[cfg(feature = "ast-analysis")]
mod summary;

#[cfg(not(target_arch = "wasm32"))]
pub use certificate_crypto::verify_certificate_artifact_digests;
pub use certificate_crypto::{
    CERTIFICATE_SCHEMA_VERSION, CertificateVerificationError, PINNED_RELEASE_PUBLIC_KEY_HEX,
    canonical_signing_payload, derive_deterministic_signing_seed, is_lowercase_hex_len,
    sign_certificate_with_seed, verify_certificate_signature,
};
pub use ed25519::{
    decode_hex_fixed, ed25519_public_key, ed25519_sign, ed25519_verify, encode_hex_lower,
};

#[cfg(feature = "ast-analysis")]
pub use cache::{AstCache, CachedRustFile};
#[cfg(feature = "ast-analysis")]
pub use debt_floors::{
    DensityFloors, DensityFloorsError, load_workspace_density_floors, parse_density_floors_toml,
};
pub use manifest::{
    LeanProofBinding, TraceabilityManifestPayload, TraceabilityReport, VerificationCertificate,
};
pub use maturity::MaturityRegistry;
pub use proof_digest::{
    CANONICAL_PYRAMID_TIERS, CERTIFIED_SOLVER_COUNT, ProofDigestError, collect_lean4_proof_digests,
    collect_lean4_proof_theorems, extract_lean_theorem_names, sha256_hex, strip_lean_comments,
    validate_lean_proof_source,
};
#[cfg(feature = "ast-analysis")]
pub use qualification::{
    MaturityEvidence, MaturityGateReport, VALIDATED_MIN_ASSERTION_DENSITY,
    discover_maturity_scan_files, evaluate_maturity_with_registry_and_cache,
    evaluate_workspace_maturity, evaluate_workspace_maturity_with_cache,
};
#[cfg(feature = "ast-analysis")]
pub use runner::{
    WorkspaceAstMetrics, check_and_print_traceability_errors,
    collect_workspace_ast_metrics_with_cache, discover_workspace_code_dirs,
    format_traceability_errors, format_traceability_errors_with_floors,
    print_traceability_dashboard, run_workspace_traceability,
    run_workspace_traceability_with_cache,
};
pub use scientific_metadata::theory::MaturityTier;
#[cfg(feature = "ast-analysis")]
pub use summary::FileAstSummary;

use crate::vfs::VirtualFileSystem;
#[cfg(feature = "ast-analysis")]
use std::collections::{HashMap, HashSet};

/// Traceability scanner parameterized over a [`VirtualFileSystem`] backend.
pub struct TraceabilityEngine<V: VirtualFileSystem> {
    /// Underlying virtual file system used to read manifests, papers, and Rust sources.
    pub vfs: V,
}

impl<V: VirtualFileSystem> TraceabilityEngine<V> {
    /// Creates a new [`TraceabilityEngine`] backed by `vfs`.
    pub fn new(vfs: V) -> Self {
        Self { vfs }
    }

    /// Returns `true` when `module_name` is registered in the workspace `traceability.toml`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn verify_module_registered(module_name: &str) -> bool {
        let mut registry_content = std::fs::read_to_string("traceability.toml").unwrap_or_default();
        if registry_content.is_empty()
            && let Some(root) = crate::workspace::find_workspace_root()
        {
            registry_content =
                std::fs::read_to_string(root.join("traceability.toml")).unwrap_or_default();
        }
        analysis::is_module_in_registry_toml(&registry_content, module_name)
    }

    /// Returns `true` when `module_name` is registered in the embedded `traceability.toml`.
    #[cfg(target_arch = "wasm32")]
    pub fn verify_module_registered(module_name: &str) -> bool {
        const EMBEDDED_REGISTRY: &str =
            include_str!(concat!(env!("OUT_DIR"), "/traceability.toml"));
        analysis::is_module_in_registry_toml(EMBEDDED_REGISTRY, module_name)
    }

    /// Extract citations matching the regex `\[cite:([a-zA-Z0-9_.-]+)\]` manually to avoid heavy regex compilation.
    pub fn extract_citations(content: &str) -> Vec<String> {
        analysis::extract_citations_with_lines(content)
            .into_iter()
            .map(|(cite, _)| cite)
            .collect()
    }
}

#[cfg(feature = "ast-analysis")]
impl<V: VirtualFileSystem> TraceabilityEngine<V> {
    async fn scan_papers_dir(
        &self,
        papers_dir: &str,
        valid_papers: &mut HashSet<String>,
        report: &mut TraceabilityReport,
    ) -> Result<(), std::io::Error> {
        let normalized_papers_dir = crate::path_utils::normalize_path(papers_dir);
        let entries = self.vfs.list_dir(&normalized_papers_dir).await?;
        for name in entries {
            if name.ends_with(".tex") {
                valid_papers.insert(name.clone());
                report.paper_coverage.insert(name, Vec::new());
            }
        }
        Ok(())
    }

    async fn read_registry_table(&self, papers_dir: &str) -> Result<toml::Table, std::io::Error> {
        let norm_papers = crate::path_utils::normalize_path(papers_dir);
        let mut candidates = Vec::new();
        if let Some((parent, _)) = norm_papers.trim_end_matches('/').rsplit_once('/')
            && !parent.is_empty()
        {
            candidates.push(format!("{parent}/traceability.toml"));
        }
        candidates.push("traceability.toml".to_string());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(root) = crate::workspace::find_workspace_root() {
            candidates.push(crate::path_utils::normalize_path(
                root.join("traceability.toml"),
            ));
        }
        candidates.dedup();

        let mut last_err = None;
        for candidate in candidates {
            match self.vfs.read_to_string(&candidate).await {
                Ok(content) => {
                    return content.parse::<toml::Table>().map_err(|err| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("Invalid TOML in {candidate}: {err}"),
                        )
                    });
                }
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::NotFound, "traceability.toml not found")
        }))
    }

    pub(super) async fn read_optional_file(
        &self,
        path: &str,
    ) -> Result<Option<String>, std::io::Error> {
        match self.vfs.read_to_string(path).await {
            Ok(content) => Ok(Some(content)),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                ) =>
            {
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    /// Discovers workspace code directories declared with `traceability = true` in
    /// `[package.metadata.oxidize]` (falling back to VFS directory probing when `Cargo.toml`
    /// is absent in synthetic test filesystems) and the `papers` directory relative to `base_dir`.
    pub async fn discover_workspace_dirs(&self, base_dir: &str) -> (Vec<String>, String) {
        let prefix = if base_dir.is_empty() || base_dir.ends_with('/') {
            base_dir.to_string()
        } else {
            format!("{base_dir}/")
        };
        if let Ok(root_toml) = self
            .vfs
            .read_to_string(&format!("{prefix}Cargo.toml"))
            .await
            && let Ok(members) = crate::workspace::parse_workspace_members(&root_toml)
        {
            let patched = crate::workspace::parse_patched_crates_std(&root_toml);
            let mut code_dirs = Vec::new();
            for member in members {
                let norm_member = member.trim_start_matches("./").trim_end_matches('/');
                let manifest_path = format!("{prefix}{norm_member}/Cargo.toml");
                if let Ok(manifest) = self.vfs.read_to_string(&manifest_path).await {
                    let pkg_name =
                        crate::workspace::parse_package_name_std(&manifest).unwrap_or_default();
                    let meta = crate::workspace::parse_oxidize_metadata_std(&manifest);
                    let is_vendored = patched.iter().any(|p| p == &pkg_name);
                    let pkg = crate::workspace::WorkspacePackageMeta {
                        member_path: norm_member.to_string(),
                        package_name: pkg_name,
                        metadata: meta,
                        is_vendored_patch: is_vendored,
                    };
                    if pkg.participates_in_traceability() {
                        code_dirs.push(format!(
                            "{prefix}{norm_member}/{}",
                            pkg.traceability_subdir()
                        ));
                    }
                }
            }
            return (code_dirs, format!("{prefix}papers"));
        }
        (
            self.discover_vfs_fallback_dirs(&prefix).await,
            format!("{prefix}papers"),
        )
    }

    async fn discover_vfs_fallback_dirs(&self, prefix: &str) -> Vec<String> {
        let mut code_dirs = Vec::new();
        let crate_base = format!("{prefix}crates");
        if let Ok(mut crates) = self.vfs.list_dir(&crate_base).await {
            crates.sort();
            for crate_name in crates.into_iter().filter(|n| !n.starts_with('.')) {
                let crate_dir = format!("{crate_base}/{crate_name}");
                if let Ok(mut sub) = self.vfs.list_dir(&crate_dir).await
                    && !sub.iter().any(|e| e == "src" || e == "Cargo.toml")
                {
                    sub.sort();
                    code_dirs.extend(
                        sub.into_iter()
                            .filter(|s| !s.starts_with('.'))
                            .map(|s| format!("{crate_dir}/{s}/src")),
                    );
                } else {
                    code_dirs.push(format!("{crate_dir}/src"));
                }
            }
        }
        code_dirs
    }

    /// Scans all discovered workspace code directories and `papers` under `base_dir`.
    pub async fn scan_workspace(
        &self,
        base_dir: &str,
        auto_fix: bool,
    ) -> Result<TraceabilityReport, std::io::Error> {
        let (code_dirs, papers_dir) = self.discover_workspace_dirs(base_dir).await;
        let all_dirs: Vec<&str> = code_dirs.iter().map(String::as_str).collect();
        self.scan_repository(&all_dirs, &papers_dir, auto_fix).await
    }

    /// Scans `code_dirs` and `papers_dir` using a fresh single-pass [`AstCache`].
    pub async fn scan_repository(
        &self,
        code_dirs: &[&str],
        papers_dir: &str,
        auto_fix: bool,
    ) -> Result<TraceabilityReport, std::io::Error> {
        let mut cache = AstCache::new();
        self.scan_repository_with_cache(code_dirs, papers_dir, auto_fix, &mut cache)
            .await
    }

    /// Scans `code_dirs` and `papers_dir` while reusing and populating pre-parsed ASTs in `cache`.
    pub async fn scan_repository_with_cache(
        &self,
        code_dirs: &[&str],
        papers_dir: &str,
        auto_fix: bool,
        cache: &mut AstCache,
    ) -> Result<TraceabilityReport, std::io::Error> {
        let mut valid_papers = HashSet::new();
        let mut report = TraceabilityReport::default();

        self.scan_papers_dir(papers_dir, &mut valid_papers, &mut report)
            .await?;

        let registry_table = self.read_registry_table(papers_dir).await?;
        let mut registered_modules = HashSet::new();
        let mut registry_links = HashMap::new();
        analysis::apply_registry_table(
            &registry_table,
            &valid_papers,
            &mut registered_modules,
            &mut registry_links,
            &mut report,
        );

        let opt_out_rules = self.read_opt_out_rules(papers_dir).await;
        let mut active_files = HashSet::new();
        let mut inherited_opt_outs = HashMap::new();
        self.gather_active_files(
            code_dirs,
            &mut active_files,
            &mut inherited_opt_outs,
            &opt_out_rules,
            cache,
        )
        .await?;

        let mut code_files: Vec<String> = active_files.into_iter().collect();
        code_files.sort();

        self.process_code_files(
            code_files,
            &registered_modules,
            &registry_links,
            &inherited_opt_outs,
            &mut report,
            auto_fix,
            cache,
        )
        .await?;

        analysis::populate_paper_semantic_status(&valid_papers, &registry_links, &mut report);
        analysis::finalize_report_orphans(&mut report);

        Ok(report)
    }

    async fn read_opt_out_rules(&self, papers_dir: &str) -> Vec<debt_floors::OptOutAllowRule> {
        let norm_papers = crate::path_utils::normalize_path(papers_dir);
        let parent = norm_papers.rsplit_once('/').map_or("", |(dir, _)| dir);
        let candidate = if parent.is_empty() {
            "verification_whitelist.toml".to_string()
        } else {
            format!("{parent}/verification_whitelist.toml")
        };
        if let Ok(Some(content)) = self.read_optional_file(&candidate).await {
            return debt_floors::parse_verify_suite_opt_outs_toml(&content);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            debt_floors::load_workspace_opt_out_rules()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Vec::new()
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn process_code_files(
        &self,
        code_files: Vec<String>,
        registered_modules: &HashSet<String>,
        registry_links: &HashMap<String, String>,
        inherited_opt_outs: &HashMap<String, String>,
        report: &mut TraceabilityReport,
        auto_fix: bool,
        cache: &mut AstCache,
    ) -> Result<(), std::io::Error> {
        for file in code_files {
            self.process_single_file(
                file,
                registered_modules,
                registry_links,
                inherited_opt_outs,
                report,
                auto_fix,
                cache,
            )
            .await?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn process_single_file(
        &self,
        file: String,
        registered_modules: &HashSet<String>,
        registry_links: &HashMap<String, String>,
        inherited_opt_outs: &HashMap<String, String>,
        report: &mut TraceabilityReport,
        auto_fix: bool,
        cache: &mut AstCache,
    ) -> Result<(), std::io::Error> {
        let norm_file = crate::path_utils::normalize_path(&file);
        let key = AstCache::normalize_key(&norm_file);
        if !cache.has_entry_or_summary(&key) {
            let content = self.vfs.read_to_string(&norm_file).await?;
            cache.summarize_sources_batch(vec![(key.clone(), content)]);
        }
        if cache
            .get_or_compute_summary(&key)
            .is_some_and(|summary| summary.requires_cfg_test)
        {
            return Ok(());
        }

        report.scanned_files += 1;
        let is_module = norm_file.ends_with("mod.rs")
            || norm_file.contains("/tabs/")
            || norm_file.ends_with("lib.rs");

        let citations = cache
            .get_summary(&key)
            .map(|summary| summary.citations.clone())
            .unwrap_or_default();

        let final_citations = if auto_fix {
            let mut updated = match cache.get_source_text(&key) {
                Some(text) => text.to_string(),
                None => self.vfs.read_to_string(&norm_file).await?,
            };
            let (file_modified, resolved) = analysis::fix_and_collect_citations(
                &norm_file,
                &mut updated,
                citations,
                registered_modules,
                registry_links,
                report,
                true,
            );
            if file_modified {
                self.vfs
                    .write_to_file(&norm_file, updated.as_bytes())
                    .await?;
                cache.insert_source(key.clone(), updated);
                let _ = cache.get_or_compute_summary(&key);
            }
            resolved
        } else {
            analysis::collect_valid_citations(&norm_file, citations, registered_modules, report)
        };

        let inherited = inherited_opt_outs.get(&norm_file).map(String::as_str);
        if let Some(summary) = cache.get_or_compute_summary(&key) {
            analysis::analyze_file_summary(
                &norm_file,
                summary,
                is_module,
                &final_citations,
                registered_modules,
                inherited,
                report,
            );
        }
        Ok(())
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::{MaturityRegistry, MaturityTier, TraceabilityEngine};
    use crate::vfs::DefaultVfs;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_traceability_verifies_embedded_registry_modules() {
        assert!(TraceabilityEngine::<DefaultVfs>::verify_module_registered(
            "quantum"
        ));
        assert!(TraceabilityEngine::<DefaultVfs>::verify_module_registered(
            "pure_math"
        ));
        assert!(!TraceabilityEngine::<DefaultVfs>::verify_module_registered(
            "unregistered_module_xyz"
        ));
    }

    #[wasm_bindgen_test]
    fn wasm_maturity_registry_resolves_embedded_tiers() {
        let registry = MaturityRegistry::embedded();
        assert_eq!(
            registry.module_tier("pure_math"),
            Some(MaturityTier::Certified)
        );
        assert_eq!(
            registry.crate_tier("oxidize_traceability"),
            Some(MaturityTier::Validated)
        );
        assert_eq!(
            registry.crate_tier("oxidize_core"),
            Some(MaturityTier::Validated)
        );
    }
}
