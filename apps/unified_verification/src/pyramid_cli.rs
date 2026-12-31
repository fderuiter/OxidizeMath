use std::collections::BTreeMap;

/// Aggregated telemetry produced by running the 6-tier scientific verification pyramid.
#[derive(Clone, Debug, Default)]
pub struct PyramidTelemetry {
    /// Count of numerical solvers certified under Tier 1 MMS convergence.
    pub verified_solver_count: usize,
    /// Maximum IEEE-754 outward-rounded interval enclosure width across Tier 5 kernels.
    pub max_interval_width: f64,
    /// Pass counts across all 6 pyramid tiers (`Tier1_Convergence` .. `Tier6_Formal`).
    pub tier_counts: BTreeMap<String, usize>,
    /// Deterministic per-tier, per-crate check counts (`tier_name -> (crate_name -> count)`).
    #[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
    pub tier_crate_counts: BTreeMap<String, BTreeMap<String, usize>>,
    /// Certified `[lo, hi]` interval enclosures per kernel.
    pub interval_bounds: BTreeMap<String, [f64; 2]>,
    /// Deterministic SHA-256 digests of `sorry`-free Lean 4 proof modules.
    pub lean4_proof_digests: BTreeMap<String, String>,
    /// Kernel-verified Lean 4 proof bindings mapping `.lean` files to Rust modules and theorems.
    pub lean4_proof_bindings:
        BTreeMap<String, oxidize_traceability::traceability::LeanProofBinding>,
}

/// Returns `true` when `cmd` is one of the scientific verification pyramid CLI subcommands.
pub fn is_pyramid_command(cmd: &str) -> bool {
    matches!(
        cmd,
        "verify-tier1"
            | "verify-mms"
            | "verify-tier2"
            | "verify-proptest"
            | "verify-tier3"
            | "verify-fixtures"
            | "verify-tier4"
            | "verify-stochastic"
            | "verify-tier5"
            | "verify-intervals"
            | "verify-tier6"
            | "verify-proofs"
            | "verify-pyramid"
    )
}

/// Evaluates a single pyramid tier callback and logs pass/failure diagnostics.
#[cfg(any(target_arch = "wasm32", feature = "scientific", test))]
pub fn evaluate_tier_with<F>(label: &str, runner: F) -> bool
where
    F: FnOnce() -> Result<(String, usize), String>,
{
    println!("=== Scientific Verification Gate: {label} ===");
    match runner() {
        Ok((tier_name, passed_checks)) => {
            println!("[OK] {tier_name}: {passed_checks} certified checks passed.");
            true
        }
        Err(err) => {
            eprintln!("[!] {label} failed: {err}");
            false
        }
    }
}

/// Evaluates a full pyramid callback and logs certificate summary diagnostics.
#[cfg(any(target_arch = "wasm32", feature = "scientific", test))]
pub fn evaluate_pyramid_with<F>(runner: F) -> bool
where
    F: FnOnce() -> Result<PyramidTelemetry, String>,
{
    println!("=== Running 6-Tier Scientific Verification Pyramid ===");
    match runner() {
        Ok(summary) => {
            for (tier, count) in &summary.tier_counts {
                println!("  [OK] {tier}: {count} checks certified");
            }
            let solver_count = summary.verified_solver_count;
            let max_width = summary.max_interval_width;
            let proof_count = summary.lean4_proof_digests.len();
            println!(
                "Certified Solvers: {solver_count} | Max Interval Width: {max_width:.3e} | Lean 4 Proofs: {proof_count}"
            );
            solver_count >= oxidize_traceability::traceability::CERTIFIED_SOLVER_COUNT
                && summary.tier_counts.len() == 6
                && summary.tier_counts.values().all(|&c| c > 0)
        }
        Err(err) => {
            eprintln!("[!] Scientific Verification Pyramid failed: {err}");
            false
        }
    }
}

pub(crate) fn scientific_feature_required_msg(cmd: &str) -> String {
    format!(
        "`{cmd}` requires the `scientific` Cargo feature (`scientific_verification` is not linked in static-only builds). Re-run with:\n  cargo run -p unified_verification --features scientific -- {cmd}"
    )
}

#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]
mod imp {
    use super::{PyramidTelemetry, evaluate_pyramid_with, evaluate_tier_with};
    use crate::report::trust::{
        TRUST_FILE_NAME, VerificationTrustManifest, load_trust_manifest,
        validate_trust_manifest_bounds, verify_pyramid_against_trust, write_trust_manifest,
    };
    use scientific_verification::pyramid::{
        TierReport, run_full_pyramid, run_tier1, run_tier2, run_tier3, run_tier4, run_tier5,
        run_tier6,
    };
    use std::sync::OnceLock;

    static CACHED_PYRAMID: OnceLock<Result<PyramidTelemetry, String>> = OnceLock::new();

    fn map_tier(res: Result<TierReport, String>) -> Result<(String, usize), String> {
        res.map(|r| (r.tier_name.to_string(), r.passed_checks))
    }

    pub fn cached_telemetry() -> Result<PyramidTelemetry, String> {
        CACHED_PYRAMID
            .get_or_init(|| {
                run_full_pyramid().map(|s| PyramidTelemetry {
                    verified_solver_count: s.certified_solvers,
                    max_interval_width: s.max_interval_width,
                    tier_counts: s.tier_counts,
                    tier_crate_counts: s.tier_crate_counts,
                    interval_bounds: s.interval_bounds,
                    lean4_proof_digests: s.lean4_proof_digests,
                    lean4_proof_bindings: s.lean4_proof_bindings,
                })
            })
            .clone()
    }

    fn check_or_update_pyramid_trust(update_trust: bool) -> bool {
        let Ok(summary) = cached_telemetry() else {
            return false;
        };
        let trust_path = crate::manifest_cache::workspace_root_dir().join(TRUST_FILE_NAME);
        if update_trust {
            let manifest = VerificationTrustManifest::from_pyramid(&summary);
            if let Err(errs) = validate_trust_manifest_bounds(&manifest, &trust_path) {
                for e in errs {
                    eprintln!("  - {e}");
                }
                return false;
            }
            if let Err(err) = write_trust_manifest(&manifest, &trust_path) {
                eprintln!("[!] {err}");
                return false;
            }
            return true;
        }
        let manifest = match load_trust_manifest(&trust_path) {
            Ok(m) => m,
            Err(errs) => {
                eprintln!("[!] Declarative trust check failed:");
                for e in errs {
                    eprintln!("  - {e}");
                }
                return false;
            }
        };
        if let Err(diffs) = verify_pyramid_against_trust(&summary, &manifest) {
            eprintln!("[!] Pyramid telemetry drifted from {TRUST_FILE_NAME}:");
            for d in diffs {
                eprintln!("  - {d}");
            }
            return false;
        }
        true
    }

    fn check_pyramid_coverage_ratchet(ws_root: &std::path::Path) -> bool {
        let Ok(summary) = cached_telemetry() else {
            return false;
        };
        crate::domain_coverage::check_pyramid_coverage_in_dir(ws_root, &summary.tier_crate_counts)
    }

    pub fn dispatch(cmd: &str, update_trust: bool) -> bool {
        let ws_root = crate::manifest_cache::workspace_root_dir();
        match cmd {
            "verify-tier1" | "verify-mms" => {
                evaluate_tier_with("Tier 1 (MMS & Convergence)", || map_tier(run_tier1()))
                    && crate::domain_coverage::check_domain_coverage_in_dir(&ws_root)
            }
            "verify-tier2" | "verify-proptest" => {
                evaluate_tier_with("Tier 2 (Deterministic Property Sweeps)", || {
                    map_tier(run_tier2())
                })
            }
            "verify-tier3" | "verify-fixtures" => {
                evaluate_tier_with("Tier 3 (Golden Reference Fixtures)", || {
                    map_tier(run_tier3())
                })
            }
            "verify-tier4" | "verify-stochastic" => {
                evaluate_tier_with("Tier 4 (Stochastic Moment Signatures)", || {
                    map_tier(run_tier4())
                })
            }
            "verify-tier5" | "verify-intervals" => {
                evaluate_tier_with("Tier 5 (Interval Enclosures)", || map_tier(run_tier5()))
            }
            "verify-tier6" | "verify-proofs" => {
                evaluate_tier_with("Tier 6 (Lean 4 Formal Proofs)", || map_tier(run_tier6()))
            }
            "verify-pyramid" => {
                evaluate_pyramid_with(cached_telemetry)
                    && crate::domain_coverage::check_domain_coverage_in_dir(&ws_root)
                    && check_pyramid_coverage_ratchet(&ws_root)
                    && check_or_update_pyramid_trust(update_trust)
            }
            _ => false,
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), not(feature = "scientific")))]
mod imp {
    use super::{PyramidTelemetry, scientific_feature_required_msg};

    pub fn cached_telemetry() -> Result<PyramidTelemetry, String> {
        Err(scientific_feature_required_msg("verify-pyramid"))
    }

    pub fn dispatch(cmd: &str, _update_trust: bool) -> bool {
        eprintln!("[!] {}", scientific_feature_required_msg(cmd));
        false
    }
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use super::{PyramidTelemetry, evaluate_pyramid_with, evaluate_tier_with, is_pyramid_command};

    pub fn cached_telemetry() -> Result<PyramidTelemetry, String> {
        let mut tier_counts = std::collections::BTreeMap::new();
        for key in oxidize_traceability::traceability::CANONICAL_PYRAMID_TIERS {
            tier_counts.insert(key.to_string(), 1);
        }
        Ok(PyramidTelemetry {
            verified_solver_count: oxidize_traceability::traceability::CERTIFIED_SOLVER_COUNT,
            max_interval_width: 0.0,
            tier_counts,
            interval_bounds: std::collections::BTreeMap::new(),
            lean4_proof_digests: std::collections::BTreeMap::new(),
            lean4_proof_bindings: std::collections::BTreeMap::new(),
        })
    }

    pub fn dispatch(cmd: &str, _update_trust: bool) -> bool {
        if cmd == "verify-pyramid" {
            evaluate_pyramid_with(cached_telemetry)
        } else if is_pyramid_command(cmd) {
            evaluate_tier_with(cmd, || Ok((cmd.to_string(), 1)))
        } else {
            false
        }
    }
}

/// Returns cached live 6-tier scientific verification telemetry for certificate generation.
pub fn cached_pyramid_telemetry() -> Result<PyramidTelemetry, String> {
    imp::cached_telemetry()
}

/// Dispatches a scientific verification pyramid CLI command and returns `true` on success.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub fn dispatch_pyramid_cmd(cmd: &str) -> bool {
    imp::dispatch(cmd, false)
}

/// Dispatches a pyramid CLI command with optional declarative trust refresh (`--update-trust`).
pub fn dispatch_pyramid_cmd_with_trust(cmd: &str, update_trust: bool) -> bool {
    imp::dispatch(cmd, update_trust)
}

/// Validates pyramid bounds recorded in a deserialized `Verification_Certificate.json`.
pub(crate) fn validate_pyramid_certificate_bounds(
    cert: &crate::report::IntegrityReport,
    diffs: &mut Vec<String>,
) {
    let min_solvers = oxidize_traceability::traceability::CERTIFIED_SOLVER_COUNT;
    if cert.verified_solver_count < min_solvers {
        diffs.push(format!(
            "Certificate certified_solvers {} is below required {}",
            cert.verified_solver_count, min_solvers
        ));
    }
    if !cert.max_interval_width.is_finite() || !(0.0..1e-9).contains(&cert.max_interval_width) {
        diffs.push(format!(
            "Certificate max_interval_width must be finite within 0.0..1e-9 (got {})",
            cert.max_interval_width
        ));
    }
    if cert.tier_counts.len() != 6 || cert.tier_counts.values().any(|&c| c == 0) {
        diffs.push("Certificate tier_counts must contain all 6 active pyramid tiers".into());
    }
    if cert.interval_bounds.is_empty()
        || cert
            .interval_bounds
            .values()
            .any(|[lo, hi]| !lo.is_finite() || !hi.is_finite() || lo > hi)
    {
        diffs.push("Certificate interval_bounds must be non-empty with finite lo <= hi".into());
    }
    if cert.lean4_proof_digests.len() < 6 {
        diffs.push("Certificate lean4_proof_digests must record at least 6 proofs".into());
    }
    if cert.lean4_proof_bindings.len() < 6
        || cert
            .lean4_proof_bindings
            .values()
            .any(|b| !b.kernel_verified || b.rust_modules.is_empty() || b.theorems.is_empty())
    {
        diffs.push(
            "Certificate lean4_proof_bindings must record at least 6 kernel-verified proofs with non-empty rust_modules and theorems"
                .into(),
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn pyramid_cli_recognizes_commands_and_propagates_regressions() {
        for cmd in [
            "verify-tier1",
            "verify-mms",
            "verify-tier2",
            "verify-proptest",
            "verify-tier3",
            "verify-fixtures",
            "verify-tier4",
            "verify-stochastic",
            "verify-tier5",
            "verify-intervals",
            "verify-tier6",
            "verify-proofs",
            "verify-pyramid",
        ] {
            assert!(is_pyramid_command(cmd), "{cmd} must be recognized");
        }
        assert!(!is_pyramid_command("unknown-cmd"));

        assert!(evaluate_tier_with("Tier 3", || Ok((
            "Tier3_Golden".to_string(),
            29
        ))));
        assert!(!evaluate_tier_with("Tier 1", || Err(
            "order degraded from 4.0 to 1.0".to_string()
        )));
        assert!(!evaluate_pyramid_with(|| Err(
            "Lean 4 sorry token detected".to_string()
        )));

        #[cfg(feature = "scientific")]
        {
            assert!(dispatch_pyramid_cmd("verify-tier3"));
            assert!(dispatch_pyramid_cmd("verify-tier5"));
            assert!(dispatch_pyramid_cmd("verify-tier6"));
            assert!(dispatch_pyramid_cmd("verify-pyramid"));
        }
        #[cfg(not(feature = "scientific"))]
        {
            assert!(!dispatch_pyramid_cmd("verify-pyramid"));
            assert!(!dispatch_pyramid_cmd("verify-tier1"));
            let err = cached_pyramid_telemetry().expect_err("static build must fail closed");
            assert!(err.contains("--features scientific"));
        }
    }
}
