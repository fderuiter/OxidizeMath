use crate::pyramid_cli::PyramidTelemetry;
#[cfg(not(target_arch = "wasm32"))]
use oxidize_traceability::ast_visitor::FormalProofMacroBinding;
use oxidize_traceability::traceability::{AstCache, LeanProofBinding};
#[cfg(not(target_arch = "wasm32"))]
use oxidize_traceability::traceability::{
    collect_lean4_proof_digests, collect_lean4_proof_theorems, discover_maturity_scan_files,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const TRUST_FILE_NAME: &str = "verification_trust.json";
pub const DEFAULT_OUTPUT_CERT_REL: &str = "target/verification/Verification_Certificate.json";
pub const INTERVAL_PARITY_REL_EPSILON: f64 = 2e-15;
const MAX_INTERVAL_WIDTH_BUDGET: f64 = 1e-11;

/// Tracked low-churn declarative trust inputs (`interval_bounds`, `lean4_proof_bindings`,
/// `lean4_proof_digests`, and `release_public_key`). Volatile workspace telemetry is excluded by `deny_unknown_fields`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationTrustManifest {
    pub interval_bounds: BTreeMap<String, [f64; 2]>,
    pub lean4_proof_bindings: BTreeMap<String, LeanProofBinding>,
    pub lean4_proof_digests: BTreeMap<String, String>,
    pub release_public_key: String,
}

impl VerificationTrustManifest {
    pub fn from_pyramid(pyramid: &PyramidTelemetry) -> Self {
        Self {
            interval_bounds: pyramid.interval_bounds.clone(),
            lean4_proof_bindings: pyramid.lean4_proof_bindings.clone(),
            lean4_proof_digests: pyramid.lean4_proof_digests.clone(),
            release_public_key: oxidize_traceability::traceability::PINNED_RELEASE_PUBLIC_KEY_HEX
                .to_string(),
        }
    }
}

fn is_valid_sha256_hex(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn validate_trust_manifest_bounds(
    trust: &VerificationTrustManifest,
    trust_path: &Path,
) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    if trust.interval_bounds.is_empty() {
        errors.push(format!(
            "{}: interval_bounds must be non-empty",
            trust_path.display()
        ));
    }
    for (kernel, &[lo, hi]) in &trust.interval_bounds {
        if !lo.is_finite() || !hi.is_finite() || lo > hi || (hi - lo) > MAX_INTERVAL_WIDTH_BUDGET {
            errors.push(format!(
                "{}: invalid interval_bounds for `{kernel}`: [{lo}, {hi}]",
                trust_path.display()
            ));
        }
    }
    if trust.lean4_proof_digests.len() < 6 {
        errors.push(format!(
            "{}: lean4_proof_digests must record at least 6 proofs (found {})",
            trust_path.display(),
            trust.lean4_proof_digests.len()
        ));
    }
    for (proof, digest) in &trust.lean4_proof_digests {
        if !proof.ends_with(".lean") || !is_valid_sha256_hex(digest) {
            errors.push(format!(
                "{}: invalid SHA-256 digest entry for `{proof}`",
                trust_path.display()
            ));
        }
    }
    let digest_keys: BTreeSet<&String> = trust.lean4_proof_digests.keys().collect();
    let binding_keys: BTreeSet<&String> = trust.lean4_proof_bindings.keys().collect();
    if digest_keys != binding_keys {
        errors.push(format!(
            "{}: lean4_proof_bindings keys must match lean4_proof_digests keys 1-to-1",
            trust_path.display()
        ));
    }
    for (proof, binding) in &trust.lean4_proof_bindings {
        if !binding.kernel_verified
            || binding.rust_modules.is_empty()
            || binding.theorems.is_empty()
        {
            errors.push(format!(
                "{}: lean4_proof_bindings[`{proof}`] requires kernel_verified=true and non-empty rust_modules/theorems",
                trust_path.display()
            ));
        }
    }
    if !is_valid_sha256_hex(&trust.release_public_key) {
        errors.push(format!(
            "{}: release_public_key must be a 64-character lowercase hex Ed25519 public key",
            trust_path.display()
        ));
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

pub fn load_trust_manifest(trust_path: &Path) -> Result<VerificationTrustManifest, Vec<String>> {
    let raw = fs::read_to_string(trust_path).map_err(|err| {
        vec![format!(
            "Missing or unreadable {}: {err} (run `cargo run -p unified_verification --features scientific -- verify-pyramid --update-trust` after intentional Lean/interval changes)",
            trust_path.display()
        )]
    })?;
    let parsed: VerificationTrustManifest = serde_json::from_str(&raw).map_err(|err| {
        vec![format!(
            "Invalid JSON or forbidden volatile field in {}: {err}",
            trust_path.display()
        )]
    })?;
    validate_trust_manifest_bounds(&parsed, trust_path)?;
    Ok(parsed)
}

pub fn write_trust_manifest(
    trust: &VerificationTrustManifest,
    trust_path: &Path,
) -> Result<(), String> {
    if let Some(parent) = trust_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("Failed creating {}: {err}", parent.display()))?;
    }
    let mut json = serde_json::to_string_pretty(trust)
        .map_err(|err| format!("Failed serializing {}: {err}", trust_path.display()))?;
    json.push('\n');
    fs::write(trust_path, json)
        .map_err(|err| format!("Failed writing {}: {err}", trust_path.display()))?;
    println!(
        "Updated declarative trust manifest {}",
        trust_path.display()
    );
    Ok(())
}

pub fn check_interval_bounds_parity(
    actual: &BTreeMap<String, [f64; 2]>,
    expected: &BTreeMap<String, [f64; 2]>,
    diffs: &mut Vec<String>,
) {
    if actual.len() != expected.len() {
        diffs.push(format!(
            "interval_bounds key count drift: live={}, {TRUST_FILE_NAME}={}",
            actual.len(),
            expected.len()
        ));
        return;
    }
    for (kernel, &[alo, ahi]) in actual {
        let Some(&[elo, ehi]) = expected.get(kernel) else {
            diffs.push(format!(
                "interval_bounds missing kernel `{kernel}` in {TRUST_FILE_NAME}"
            ));
            continue;
        };
        let tol = INTERVAL_PARITY_REL_EPSILON * elo.abs().max(ehi.abs()).max(5.0);
        if !alo.is_finite()
            || !ahi.is_finite()
            || (alo - elo).abs() > tol
            || (ahi - ehi).abs() > tol
        {
            diffs.push(format!(
                "interval_bounds drift for `{kernel}`: live=[{alo}, {ahi}], {TRUST_FILE_NAME}=[{elo}, {ehi}]"
            ));
        }
    }
}

pub fn verify_pyramid_against_trust(
    pyramid: &PyramidTelemetry,
    trust: &VerificationTrustManifest,
) -> Result<(), Vec<String>> {
    let mut diffs = Vec::new();
    check_interval_bounds_parity(&pyramid.interval_bounds, &trust.interval_bounds, &mut diffs);
    if pyramid.lean4_proof_digests != trust.lean4_proof_digests {
        diffs.push(format!(
            "lean4_proof_digests drift between live Lean 4 proofs and {TRUST_FILE_NAME}"
        ));
    }
    if pyramid.lean4_proof_bindings != trust.lean4_proof_bindings {
        diffs.push(format!(
            "lean4_proof_bindings drift between live theorem bindings and {TRUST_FILE_NAME}"
        ));
    }
    if diffs.is_empty() { Ok(()) } else { Err(diffs) }
}

#[cfg(not(target_arch = "wasm32"))]
fn record_file_proof_bindings(
    rel: &str,
    bindings: &[FormalProofMacroBinding],
    proof_theorems: &BTreeMap<String, Vec<String>>,
    modules_by_proof: &mut BTreeMap<String, BTreeSet<String>>,
    theorems_by_proof: &mut BTreeMap<String, BTreeSet<String>>,
) -> Result<(), String> {
    for fb in bindings {
        let Some(declared_thms) = proof_theorems.get(&fb.proof) else {
            return Err(format!(
                "{rel}:{}: `formal_proof_verification!` for `{}` references unknown Lean proof `{}`",
                fb.line, fb.module, fb.proof
            ));
        };
        if fb.theorems.is_empty() {
            return Err(format!(
                "{rel}:{}: `formal_proof_verification!` for `{}` (`{}`) must declare non-empty `theorems = [...]`",
                fb.line, fb.module, fb.proof
            ));
        }
        for thm in &fb.theorems {
            if !declared_thms.contains(thm) {
                return Err(format!(
                    "{rel}:{}: theorem `{thm}` bound by `{}` was not found in `proofs/OxidizeMath/{}`",
                    fb.line, fb.module, fb.proof
                ));
            }
            theorems_by_proof
                .entry(fb.proof.clone())
                .or_default()
                .insert(thm.clone());
        }
        modules_by_proof
            .entry(fb.proof.clone())
            .or_default()
            .insert(fb.module.clone());
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_static_rust_proof_bindings(
    workspace_root: &Path,
    digests: &BTreeMap<String, String>,
    proof_theorems: &BTreeMap<String, Vec<String>>,
    cache: &mut AstCache,
) -> Result<BTreeMap<String, LeanProofBinding>, String> {
    let mut modules_by_proof: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut theorems_by_proof: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    let scan_files = discover_maturity_scan_files(workspace_root);
    cache.summarize_files_fs(&scan_files);
    for path in scan_files {
        let rel = path
            .strip_prefix(workspace_root)
            .unwrap_or(path.as_path())
            .to_string_lossy()
            .replace('\\', "/");
        if rel.contains("/tests/") {
            continue;
        }
        if let Some(summary) = cache.get_or_load_summary_fs(&path).filter(|s| s.parsed_ok) {
            record_file_proof_bindings(
                &rel,
                &summary.formal_proof_bindings,
                proof_theorems,
                &mut modules_by_proof,
                &mut theorems_by_proof,
            )?;
        }
    }

    let mut bindings = BTreeMap::new();
    for proof_file in digests.keys() {
        let rust_modules: Vec<String> = modules_by_proof
            .remove(proof_file)
            .unwrap_or_default()
            .into_iter()
            .collect();
        if rust_modules.is_empty() {
            return Err(format!(
                "Lean 4 proof `{proof_file}` has no Rust `formal_proof_verification!` module binding"
            ));
        }
        let theorems: Vec<String> = theorems_by_proof
            .remove(proof_file)
            .unwrap_or_default()
            .into_iter()
            .collect();
        bindings.insert(
            proof_file.clone(),
            LeanProofBinding {
                kernel_verified: true,
                rust_modules,
                theorems,
            },
        );
    }
    Ok(bindings)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn verify_static_workspace_against_trust(
    workspace_root: &Path,
    trust: &VerificationTrustManifest,
    cache: &mut AstCache,
) -> Result<(), Vec<String>> {
    let mut diffs = Vec::new();
    #[cfg(feature = "scientific")]
    match scientific_verification::intervals::compute_certified_interval_enclosures() {
        Ok(intervals) => {
            check_interval_bounds_parity(&intervals.bounds, &trust.interval_bounds, &mut diffs);
        }
        Err(err) => diffs.push(format!("Tier 5 interval certification failed: {err}")),
    }

    if workspace_root.join("proofs").join("OxidizeMath").is_dir() {
        let digests = collect_lean4_proof_digests(workspace_root)
            .map_err(|err| vec![format!("Lean 4 proof source validation failed: {err}")])?;
        let theorems = collect_lean4_proof_theorems(workspace_root)
            .map_err(|err| vec![format!("Lean 4 theorem scan failed: {err}")])?;
        if digests != trust.lean4_proof_digests {
            diffs.push(format!(
                "lean4_proof_digests drift between proofs/OxidizeMath/*.lean and {TRUST_FILE_NAME}"
            ));
        }
        match collect_static_rust_proof_bindings(workspace_root, &digests, &theorems, cache) {
            Ok(live_bindings) => {
                if live_bindings != trust.lean4_proof_bindings {
                    diffs.push(format!(
                        "lean4_proof_bindings drift between Rust `formal_proof_verification!` macros and {TRUST_FILE_NAME}"
                    ));
                }
            }
            Err(err) => diffs.push(err),
        }
    }

    if diffs.is_empty() { Ok(()) } else { Err(diffs) }
}

#[cfg(target_arch = "wasm32")]
pub fn verify_static_workspace_against_trust(
    _workspace_root: &Path,
    _trust: &VerificationTrustManifest,
    _cache: &mut AstCache,
) -> Result<(), Vec<String>> {
    Ok(())
}

#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
pub fn compute_static_pyramid_telemetry(
    workspace_root: &Path,
    trust: &VerificationTrustManifest,
    cache: &mut AstCache,
) -> Result<PyramidTelemetry, Vec<String>> {
    verify_static_workspace_against_trust(workspace_root, trust, cache)?;
    let t1 = scientific_verification::pyramid::run_tier1().map_err(|e| vec![e])?;
    let t2 = scientific_verification::pyramid::run_tier2().map_err(|e| vec![e])?;
    let t3 = scientific_verification::pyramid::run_tier3().map_err(|e| vec![e])?;
    let t4 = scientific_verification::pyramid::run_tier4().map_err(|e| vec![e])?;
    let intervals = scientific_verification::intervals::compute_certified_interval_enclosures()
        .map_err(|e| vec![e])?;

    let mut tier_counts = BTreeMap::new();
    tier_counts.insert(t1.tier_name.to_string(), t1.passed_checks);
    tier_counts.insert(t2.tier_name.to_string(), t2.passed_checks);
    tier_counts.insert(t3.tier_name.to_string(), t3.passed_checks);
    tier_counts.insert(t4.tier_name.to_string(), t4.passed_checks);
    tier_counts.insert("Tier5_Interval".to_string(), intervals.bounds.len());
    tier_counts.insert("Tier6_Formal".to_string(), trust.lean4_proof_digests.len());

    Ok(PyramidTelemetry {
        certified_solvers: t1.passed_checks,
        max_interval_width: intervals.max_width,
        tier_counts,
        interval_bounds: intervals.bounds,
        lean4_proof_digests: trust.lean4_proof_digests.clone(),
        lean4_proof_bindings: trust.lean4_proof_bindings.clone(),
    })
}

#[cfg(all(not(target_arch = "wasm32"), not(feature = "scientific")))]
pub fn compute_static_pyramid_telemetry(
    _workspace_root: &Path,
    _trust: &VerificationTrustManifest,
    _cache: &mut AstCache,
) -> Result<PyramidTelemetry, Vec<String>> {
    Err(vec![crate::pyramid_cli::scientific_feature_required_msg(
        "check-certificate --output-cert",
    )])
}

#[cfg(target_arch = "wasm32")]
pub fn compute_static_pyramid_telemetry(
    _workspace_root: &Path,
    trust: &VerificationTrustManifest,
    _cache: &mut AstCache,
) -> Result<PyramidTelemetry, Vec<String>> {
    let mut tier_counts = BTreeMap::new();
    for key in oxidize_traceability::traceability::CANONICAL_PYRAMID_TIERS {
        tier_counts.insert(key.to_string(), 1);
    }
    Ok(PyramidTelemetry {
        certified_solvers: oxidize_traceability::traceability::CERTIFIED_SOLVER_COUNT,
        max_interval_width: 0.0,
        tier_counts,
        interval_bounds: trust.interval_bounds.clone(),
        lean4_proof_digests: trust.lean4_proof_digests.clone(),
        lean4_proof_bindings: trust.lean4_proof_bindings.clone(),
    })
}

pub(crate) fn verify_or_update_declarative_trust_in_dir(
    ws_root: &Path,
    report: &super::IntegrityReport,
    update_trust: bool,
) -> bool {
    let trust_path_buf =
        crate::manifest_cache::resolve_workspace_path_from(ws_root, TRUST_FILE_NAME);
    let trust_path = trust_path_buf.as_path();
    let live = PyramidTelemetry {
        certified_solvers: report.certified_solvers,
        max_interval_width: report.max_interval_width,
        tier_counts: report.tier_counts.clone(),
        interval_bounds: report.interval_bounds.clone(),
        lean4_proof_digests: report.lean4_proof_digests.clone(),
        lean4_proof_bindings: report.lean4_proof_bindings.clone(),
    };
    if update_trust {
        let manifest = VerificationTrustManifest::from_pyramid(&live);
        if let Err(errs) = validate_trust_manifest_bounds(&manifest, trust_path) {
            errs.iter().for_each(|e| eprintln!("  - {e}"));
            return false;
        }
        return write_trust_manifest(&manifest, trust_path)
            .map_err(|e| eprintln!("[!] {e}"))
            .is_ok();
    }
    let res = load_trust_manifest(trust_path)
        .and_then(|manifest| verify_pyramid_against_trust(&live, &manifest));
    if let Err(errs) = res {
        eprintln!("\n[!] Declarative trust check failed:");
        errs.iter().for_each(|e| eprintln!("  - {e}"));
        return false;
    }
    true
}
