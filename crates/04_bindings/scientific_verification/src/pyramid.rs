use crate::golden::verify_golden_fixtures_by_crate;
use crate::intervals::compute_certified_interval_enclosures;
use crate::lean_proofs::{attribute_lean_proof_crates, resolve_workspace_root, verify_lean_proofs};
use crate::proptest_sweeps::verify_property_sweeps_by_crate;
use crate::solvers::verify_all_solvers;
use crate::stochastic::verify_stochastic_moments_by_crate;
use oxidize_traceability::traceability::{CERTIFIED_SOLVER_COUNT, LeanProofBinding};
use std::collections::BTreeMap;

/// Outcome of executing a single tier of the 6-tier scientific verification pyramid.
#[derive(Clone, Debug)]
pub struct TierReport {
    /// Canonical tier name (`Tier1_Convergence` .. `Tier6_Formal`).
    pub tier_name: &'static str,
    /// Count of certified checks/solvers/proofs in this tier.
    pub passed_checks: usize,
    /// Deterministic per-crate certified check counts (`crate_name -> count`).
    pub crate_checks: BTreeMap<String, usize>,
}

/// Complete live certification output across all 6 tiers of the scientific verification pyramid.
#[derive(Clone, Debug)]
pub struct PyramidSummary {
    /// Per-tier certified check counts keyed by canonical tier name.
    pub tier_counts: BTreeMap<String, usize>,
    /// Deterministic per-tier, per-crate check counts (`tier_name -> (crate_name -> count)`).
    pub tier_crate_counts: BTreeMap<String, BTreeMap<String, usize>>,
    /// Number of certified numerical solvers (`62`).
    pub certified_solvers: usize,
    /// Maximum IEEE-754 outward-rounded interval enclosure width across certified kernels.
    pub max_interval_width: f64,
    /// Representative `[lo, hi]` interval enclosures for certified kernels.
    pub interval_bounds: BTreeMap<String, [f64; 2]>,
    /// Deterministic SHA-256 digests of all committed `sorry`-free Lean 4 proof modules.
    pub lean4_proof_digests: BTreeMap<String, String>,
    /// Kernel verification status, bound Rust modules, and theorem names per Lean 4 proof module.
    pub lean4_proof_bindings: BTreeMap<String, LeanProofBinding>,
}

/// Executes Tier 1: Manufactured-Solution & Grid-Refinement Convergence across all 62 solvers.
pub fn run_tier1() -> Result<TierReport, String> {
    let certs = verify_all_solvers()?;
    if certs.len() != CERTIFIED_SOLVER_COUNT {
        return Err(format!(
            "Expected {CERTIFIED_SOLVER_COUNT} solver certificates, got {}",
            certs.len()
        ));
    }
    let mut crate_checks = BTreeMap::new();
    for cert in &certs {
        *crate_checks.entry(cert.crate_name.to_string()).or_insert(0) += 1;
    }
    Ok(TierReport {
        tier_name: "Tier1_Convergence",
        passed_checks: certs.len(),
        crate_checks,
    })
}

/// Executes Tier 2: ChaCha-seeded deterministic property & conservation sweeps.
pub fn run_tier2() -> Result<TierReport, String> {
    let crate_checks = verify_property_sweeps_by_crate()?;
    let passed_checks = crate_checks.values().sum();
    Ok(TierReport {
        tier_name: "Tier2_Property",
        passed_checks,
        crate_checks,
    })
}

/// Executes Tier 3: Offline high-precision golden fixture verification (`< 1e-12`).
pub fn run_tier3() -> Result<TierReport, String> {
    let crate_checks = verify_golden_fixtures_by_crate()?;
    let passed_checks = crate_checks.values().sum();
    Ok(TierReport {
        tier_name: "Tier3_Golden",
        passed_checks,
        crate_checks,
    })
}

/// Executes Tier 4: Deterministic seeded stochastic moment & confidence-bound checks.
pub fn run_tier4() -> Result<TierReport, String> {
    let crate_checks = verify_stochastic_moments_by_crate()?;
    let passed_checks = crate_checks.values().sum();
    Ok(TierReport {
        tier_name: "Tier4_Stochastic",
        passed_checks,
        crate_checks,
    })
}

/// Executes Tier 5: IEEE-754 outward-rounded interval enclosure certification.
pub fn run_tier5() -> Result<TierReport, String> {
    let cert = compute_certified_interval_enclosures()?;
    Ok(TierReport {
        tier_name: "Tier5_Interval",
        passed_checks: cert.bounds.len(),
        crate_checks: cert.crate_checks,
    })
}

/// Executes Tier 6: Lean 4 mechanized proof certificate, `lake build`, and kernel axiom verification.
pub fn run_tier6() -> Result<TierReport, String> {
    let summary = verify_lean_proofs()?;
    let crate_checks = attribute_lean_proof_crates(&resolve_workspace_root(), &summary.bindings);
    Ok(TierReport {
        tier_name: "Tier6_Formal",
        passed_checks: summary.digests.len(),
        crate_checks,
    })
}

/// Executes all 6 tiers of the scientific verification pyramid and returns certificate telemetry.
pub fn run_full_pyramid() -> Result<PyramidSummary, String> {
    let t1 = run_tier1()?;
    let t2 = run_tier2()?;
    let t3 = run_tier3()?;
    let t4 = run_tier4()?;
    let intervals = compute_certified_interval_enclosures()?;
    let lean = verify_lean_proofs()?;
    let t6_crates = attribute_lean_proof_crates(&resolve_workspace_root(), &lean.bindings);

    let mut tier_counts = BTreeMap::new();
    let mut tier_crate_counts = BTreeMap::new();
    for report in [&t1, &t2, &t3, &t4] {
        tier_counts.insert(report.tier_name.to_string(), report.passed_checks);
        tier_crate_counts.insert(report.tier_name.to_string(), report.crate_checks.clone());
    }
    tier_counts.insert("Tier5_Interval".to_string(), intervals.bounds.len());
    tier_crate_counts.insert("Tier5_Interval".to_string(), intervals.crate_checks);
    tier_counts.insert("Tier6_Formal".to_string(), lean.digests.len());
    tier_crate_counts.insert("Tier6_Formal".to_string(), t6_crates);

    Ok(PyramidSummary {
        tier_counts,
        tier_crate_counts,
        certified_solvers: t1.passed_checks,
        max_interval_width: intervals.max_width,
        interval_bounds: intervals.bounds,
        lean4_proof_digests: lean.digests,
        lean4_proof_bindings: lean.bindings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn tier1_through_tier5_emit_deterministic_per_crate_attribution() {
        let t1 = run_tier1().expect("Tier 1 must pass");
        assert_eq!(t1.crate_checks.values().sum::<usize>(), t1.passed_checks);
        assert!(t1.crate_checks.contains_key("pure_math"));
        assert!(t1.crate_checks.contains_key("math_commons"));
        assert!(t1.crate_checks.contains_key("domain_physics"));

        let t2 = run_tier2().expect("Tier 2 must pass");
        assert_eq!(t2.crate_checks.values().sum::<usize>(), t2.passed_checks);
        let t2_crates: BTreeSet<&str> = t2.crate_checks.keys().map(String::as_str).collect();
        assert_eq!(
            t2_crates,
            BTreeSet::from([
                "domain_engineering",
                "domain_finance",
                "domain_medicine",
                "domain_physics",
                "domain_quantum",
                "pure_math",
            ])
        );

        let t3 = run_tier3().expect("Tier 3 must pass");
        assert_eq!(t3.crate_checks.values().sum::<usize>(), t3.passed_checks);
        assert_eq!(
            t3.crate_checks
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["domain_finance", "pure_math"]
        );

        let t4 = run_tier4().expect("Tier 4 must pass");
        assert_eq!(t4.crate_checks.values().sum::<usize>(), t4.passed_checks);
        assert_eq!(t4.crate_checks.get("domain_finance"), Some(&1));
        assert_eq!(t4.crate_checks.get("pure_math"), Some(&3));

        let t5 = run_tier5().expect("Tier 5 must pass");
        assert_eq!(t5.crate_checks.values().sum::<usize>(), t5.passed_checks);
        assert_eq!(t5.crate_checks.get("math_commons"), Some(&4));
        assert_eq!(t5.crate_checks.get("pure_math"), Some(&1));
    }

    #[test]
    fn tier6_lean_proof_attribution_maps_all_six_workspace_proofs_to_crates() {
        let ws_root = resolve_workspace_root();
        let mut bindings = BTreeMap::new();
        for proof in [
            "CompartmentalConservation.lean",
            "CopulaFrechet.lean",
            "IntervalSoundness.lean",
            "QuantumUnitarity.lean",
            "SurvivalBounds.lean",
            "SymplecticComposition.lean",
        ] {
            bindings.insert(
                proof.to_string(),
                LeanProofBinding {
                    kernel_verified: true,
                    rust_modules: vec!["mod".to_string()],
                    theorems: vec!["thm".to_string()],
                },
            );
        }
        let counts = attribute_lean_proof_crates(&ws_root, &bindings);
        assert_eq!(counts.values().sum::<usize>(), 6);
        assert_eq!(
            counts.keys().map(String::as_str).collect::<Vec<_>>(),
            vec![
                "domain_epidemiology",
                "domain_finance",
                "domain_medicine",
                "domain_quantum",
                "math_commons",
                "pure_math",
            ]
        );
    }

    #[test]
    fn full_six_tier_pyramid_certifies_all_solvers_intervals_and_lean_proofs() {
        let summary = run_full_pyramid().expect("full 6-tier pyramid must pass");
        assert_eq!(summary.certified_solvers, super::CERTIFIED_SOLVER_COUNT);
        assert_eq!(summary.tier_counts.len(), 6);
        assert_eq!(summary.tier_crate_counts.len(), 6);
        assert!(summary.tier_counts.values().all(|&c| c > 0));
        assert!(summary.tier_crate_counts.values().all(|m| !m.is_empty()));
        assert!(summary.max_interval_width > 0.0 && summary.max_interval_width < 1e-11);
        assert_eq!(summary.lean4_proof_digests.len(), 6);
    }
}
