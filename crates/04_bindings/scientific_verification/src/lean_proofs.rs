pub use oxidize_traceability::lean_proofs::LeanVerificationSummary;
use oxidize_traceability::traceability::LeanProofBinding;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Runs mandatory `lake build`, Lean 4 kernel axiom/attribute inspection, and Rust theorem-binding
/// cross-checks against `workspace_root` using `lake_bin` (`"lake"` in production).
pub fn verify_lean_proofs_in_workspace(
    workspace_root: &Path,
    lake_bin: &str,
    min_proof_files: usize,
) -> Result<LeanVerificationSummary, String> {
    oxidize_traceability::lean_proofs::verify_lean_proofs_in_workspace(
        workspace_root,
        lake_bin,
        min_proof_files,
    )
    .map_err(|err| err.to_string())
}

/// Verifies all committed workspace Lean 4 proofs via mandatory `lake build` and kernel axiom inspection.
pub fn verify_lean_proofs() -> Result<LeanVerificationSummary, String> {
    oxidize_traceability::lean_proofs::verify_lean_proofs().map_err(|err| err.to_string())
}

/// Verifies all committed Lean 4 proofs via `lake build` and kernel axiom inspection, returning SHA-256 digests.
pub fn verify_and_digest_lean_proofs() -> Result<BTreeMap<String, String>, String> {
    oxidize_traceability::lean_proofs::verify_and_digest_lean_proofs()
        .map_err(|err| err.to_string())
}

pub(crate) fn resolve_workspace_root() -> PathBuf {
    if let Some(root) = oxidize_traceability::workspace::find_workspace_root()
        && root.join("proofs").join("lakefile.lean").is_file()
    {
        return root;
    }
    if let Some(manifest_root) = oxidize_traceability::workspace::find_workspace_root_from(
        Path::new(env!("CARGO_MANIFEST_DIR")),
    ) && manifest_root.join("proofs").join("lakefile.lean").is_file()
    {
        return manifest_root;
    }
    PathBuf::from(".")
}

#[cfg(not(target_arch = "wasm32"))]
fn crate_name_for_rel_path(rel: &str, dir_to_pkg: &BTreeMap<String, String>) -> Option<String> {
    for (dir, pkg) in dir_to_pkg {
        if rel == dir || rel.starts_with(&format!("{dir}/")) {
            return Some(pkg.clone());
        }
    }
    let mut parts = rel.split('/');
    if parts.next() == Some("crates") {
        let _tier = parts.next()?;
        return parts.next().map(ToString::to_string);
    }
    None
}

/// Attributes kernel-verified Tier 6 Lean 4 proof bindings to their owning workspace Cargo crates
/// by inspecting `formal_proof_verification!` invocations under `workspace_root`.
pub(crate) fn attribute_lean_proof_crates(
    workspace_root: &Path,
    bindings: &BTreeMap<String, LeanProofBinding>,
) -> BTreeMap<String, usize> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (workspace_root, bindings);
        BTreeMap::new()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use oxidize_traceability::traceability::{AstCache, discover_maturity_scan_files};
        use std::collections::BTreeSet;

        let dir_to_pkg: BTreeMap<String, String> =
            oxidize_traceability::workspace::discover_workspace_packages_std(workspace_root)
                .unwrap_or_default()
                .into_iter()
                .map(|p| (p.member_path.replace('\\', "/"), p.package_name))
                .collect();

        let mut cache = AstCache::new();
        let mut crate_proofs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for path in discover_maturity_scan_files(workspace_root) {
            let rel = path
                .strip_prefix(workspace_root)
                .unwrap_or(path.as_path())
                .to_string_lossy()
                .replace('\\', "/");
            if rel.contains("/tests/") {
                continue;
            }
            let Ok(src) = std::fs::read_to_string(&path) else {
                continue;
            };
            if !src.contains("formal_proof_verification") {
                continue;
            }
            let Some(crate_name) = crate_name_for_rel_path(&rel, &dir_to_pkg) else {
                continue;
            };
            if let Some(summary) = cache.get_or_load_summary_fs(&path).filter(|s| s.parsed_ok) {
                for fb in &summary.formal_proof_bindings {
                    if bindings.get(&fb.proof).is_some_and(|b| b.kernel_verified) {
                        crate_proofs
                            .entry(crate_name.clone())
                            .or_default()
                            .insert(fb.proof.clone());
                    }
                }
            }
        }
        crate_proofs
            .into_iter()
            .map(|(krate, proofs)| (krate, proofs.len()))
            .collect()
    }
}
