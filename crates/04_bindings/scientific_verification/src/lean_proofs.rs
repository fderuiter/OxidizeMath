pub use oxidize_traceability::lean_proofs::LeanVerificationSummary;
use std::collections::BTreeMap;
use std::path::Path;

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
